"""Safe video-level scale, rotation, and translation augmentation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def detect_feature_schema(dataframe: pd.DataFrame) -> dict[str, list[str]]:
    """Find complete pixel and/or normalized x-y pairs."""
    columns = set(dataframe.columns)
    normalized = [c[:-7] for c in dataframe.columns
                  if c.endswith("_x_norm") and f"{c[:-7]}_y_norm" in columns]
    pixel = [c[:-2] for c in dataframe.columns
             if c.endswith("_x") and f"{c[:-2]}_y" in columns]
    keypoints = normalized or pixel
    if not keypoints:
        raise ValueError("No *_x/*_y or *_x_norm/*_y_norm keypoint pairs found.")
    if normalized and pixel and set(normalized) != set(pixel):
        raise ValueError("Pixel and normalized coordinate columns must describe the same keypoints.")

    def paired(x_suffix: str, y_suffix: str) -> tuple[list[str], list[str]]:
        xs, ys = ([f"{k}{x_suffix}" for k in keypoints], [f"{k}{y_suffix}" for k in keypoints])
        return (xs, ys) if all(c in columns for c in xs + ys) else ([], [])

    x_cols, y_cols = paired("_x", "_y")
    xn_cols, yn_cols = paired("_x_norm", "_y_norm")
    return {"keypoints": keypoints, "x_cols": x_cols, "y_cols": y_cols,
            "xn_cols": xn_cols, "yn_cols": yn_cols,
            "all_coord_cols": x_cols + y_cols + xn_cols + yn_cols}


def _repair_video(video_name: str, video_df: pd.DataFrame, schema: dict, *, zero_as_missing: bool):
    """Repair invalid points using temporal interpolation and frame pose centres."""
    widths, heights = video_df["frame_width"].to_numpy(float), video_df["frame_height"].to_numpy(float)
    if (not np.isfinite(widths).all() or not np.isfinite(heights).all()
            or len(np.unique(widths)) != 1 or len(np.unique(heights)) != 1):
        raise ValueError(f"Frame size changes inside video: {video_name}")
    width, height = float(widths[0]), float(heights[0])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame size in video: {video_name}")
    if schema["x_cols"]:
        x, y = (video_df[schema["x_cols"]].to_numpy(float, copy=True),
                video_df[schema["y_cols"]].to_numpy(float, copy=True))
    else:
        x, y = (video_df[schema["xn_cols"]].to_numpy(float, copy=True) * width,
                video_df[schema["yn_cols"]].to_numpy(float, copy=True) * height)
    invalid = ~np.isfinite(x) | ~np.isfinite(y) | (x < 0) | (x > width) | (y < 0) | (y > height)
    if zero_as_missing:
        invalid |= (x == 0) & (y == 0)
    x[invalid], y[invalid] = np.nan, np.nan
    x = pd.DataFrame(x).interpolate(limit_direction="both").to_numpy()
    y = pd.DataFrame(y).interpolate(limit_direction="both").to_numpy()
    cx, cy = np.nanmean(x, axis=1), np.nanmean(y, axis=1)
    if np.isnan(cx).any() or np.isnan(cy).any():
        raise ValueError(f"Video has no valid keypoints at all: {video_name}")
    x, y = np.where(np.isnan(x), cx[:, None], x), np.where(np.isnan(y), cy[:, None], y)
    return np.clip(x, 0, width), np.clip(y, 0, height), width, height, invalid.sum(axis=1)


def _apply_affine(x, y, pivot_x, pivot_y, scale, angle_degrees):
    angle = np.deg2rad(angle_degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    px, py = x - pivot_x, y - pivot_y
    return (pivot_x + scale * (cosine * px - sine * py),
            pivot_y + scale * (sine * px + cosine * py))


def _translation_bounds(x, y, width, height, margin_ratio, max_translation_ratio):
    """Return safe shift bounds intersected with the requested translation cap."""
    margin_x, margin_y = margin_ratio * width, margin_ratio * height
    cap_x, cap_y = max_translation_ratio * width, max_translation_ratio * height
    return (max(margin_x - x.min(), -cap_x), min(width - margin_x - x.max(), cap_x),
            max(margin_y - y.min(), -cap_y), min(height - margin_y - y.max(), cap_y))


def _scale_kinds(count, scale_min, scale_max, rng):
    available = ([] if scale_min == 1 else ["contracted"]) + ([] if scale_max == 1 else ["expanded"])
    if len(available) < 2:
        return (available or ["unchanged"]) * count
    kinds = ["contracted"] * (count // 2) + ["expanded"] * (count // 2)
    if count % 2:
        kinds.append(str(rng.choice(available)))
    rng.shuffle(kinds)
    return kinds


def _sample_scale(kind, scale_min, scale_max, rng):
    if kind == "contracted":
        return float(rng.uniform(scale_min, np.nextafter(1.0, scale_min)))
    if kind == "expanded":
        return float(rng.uniform(np.nextafter(1.0, scale_max), scale_max))
    return 1.0


def _distinct(candidate, accepted):
    # Prevent almost-identical variants within a source video.
    return all(not (abs(candidate[0] - old[0]) <= .005 and abs(candidate[1] - old[1]) <= .25
                    and abs(candidate[2] - old[2]) <= 1 and abs(candidate[3] - old[3]) <= 1)
               for old in accepted)


def _safe_transform(x, y, width, height, pivot_x, pivot_y, requested_scale, requested_angle,
                    margin_ratio, max_translation_ratio, rng, accepted, max_attempts, *,
                    minimum_scale=1.0, soften=False):
    """Try sampled values, then soften toward identity and contraction if needed."""
    candidates = [(requested_scale, requested_angle, False)]
    if soften:
        candidates += [(1 + (requested_scale - 1) * f, requested_angle * f, True)
                       for f in np.linspace(.95, 0, max_attempts - 1)]
        if minimum_scale < 1:
            candidates += [(scale, 0., True)
                           for scale in np.linspace(1., minimum_scale, max_attempts + 1)[1:]]
    for scale, angle, adjusted in candidates:
        tx, ty = _apply_affine(x, y, pivot_x, pivot_y, scale, angle)
        dx_lo, dx_hi, dy_lo, dy_hi = _translation_bounds(
            tx, ty, width, height, margin_ratio, max_translation_ratio)
        if dx_lo > dx_hi or dy_lo > dy_hi:
            continue
        for _ in range(max_attempts):
            dx, dy = float(rng.uniform(dx_lo, dx_hi)), float(rng.uniform(dy_lo, dy_hi))
            actual = (scale, angle, dx, dy)
            if _distinct(actual, accepted):
                return tx + dx, ty + dy, actual, adjusted, (dx_lo, dx_hi, dy_lo, dy_hi)
    raise RuntimeError("No distinct safe transform exists for the requested settings.")


def _one_video(video_name, video_df, schema, seed, count, scale_min, scale_max, rotation_min_deg,
               rotation_max_deg, max_translation_ratio, margin_ratio, zero_as_missing, max_attempts):
    rng = np.random.default_rng(seed)
    x, y, width, height, imputed = _repair_video(video_name, video_df, schema, zero_as_missing=zero_as_missing)
    pivot_x, pivot_y = float(x.mean()), float(y.mean())
    outputs, audit_rows, accepted = [], [], []
    for augmentation_id, kind in enumerate(_scale_kinds(count, scale_min, scale_max, rng), 1):
        selected = None
        for _ in range(max_attempts):
            requested_scale = _sample_scale(kind, scale_min, scale_max, rng)
            requested_angle = float(rng.uniform(rotation_min_deg, rotation_max_deg))
            try:
                selected = _safe_transform(
                    x, y, width, height, pivot_x, pivot_y, requested_scale, requested_angle,
                    margin_ratio, max_translation_ratio, rng, accepted, max_attempts)
                break
            except RuntimeError:
                continue
        if selected is None:
            try:
                selected = _safe_transform(
                    x, y, width, height, pivot_x, pivot_y, requested_scale, requested_angle,
                    margin_ratio, max_translation_ratio, rng, accepted, max_attempts,
                    minimum_scale=scale_min, soften=True)
            except RuntimeError as error:
                raise RuntimeError(f"Could not create augmentation {augmentation_id} for {video_name}") from error
        xa, ya, actual, adjusted, bounds = selected
        scale, angle, dx, dy = actual
        accepted.append(actual)
        generated_name = f"{video_name}__affine_{augmentation_id:02d}"
        out = video_df.copy().reset_index(drop=True)
        if schema["x_cols"]:
            out[schema["x_cols"]], out[schema["y_cols"]] = xa, ya
        if schema["xn_cols"]:
            out[schema["xn_cols"]], out[schema["yn_cols"]] = xa / width, ya / height
        metadata = pd.DataFrame({
            "source_video_name": video_name,
            "augmentation_id": augmentation_id,
            "augmentation_type": "scale_rotation_translation",
            "video_name": generated_name,
            "scale_factor": scale,
            "rotation_angle": angle,
            "rotation_degrees": angle,
            "translation_x": dx,
            "translation_y": dy,
            "rotation_pivot_x": pivot_x,
            "rotation_pivot_y": pivot_y,
            "feasibility_adjusted": adjusted,
            "imputed_keypoints": list(imputed),
        }, index=out.index)
        out = pd.concat([out.drop(columns=metadata.columns, errors="ignore"), metadata], axis=1)
        outputs.append(out)
        audit_rows.append({"source_video_name": video_name, "video_name": generated_name,
            "augmentation_id": augmentation_id, "augmentation_type": "scale_rotation_translation",
            "scale_kind": "contracted" if scale < 1 else "expanded" if scale > 1 else "unchanged",
            "requested_scale_factor": requested_scale, "scale_factor": scale,
            "requested_rotation_angle": requested_angle, "rotation_angle": angle,
            "translation_x": dx, "translation_y": dy, "dx_range": bounds[:2], "dy_range": bounds[2:],
            "rotation_pivot_x": pivot_x, "rotation_pivot_y": pivot_y,
            "feasibility_adjusted": adjusted, "imputed_coordinates_in_source": int(imputed.sum())})
    return pd.concat(outputs, ignore_index=True), pd.DataFrame(audit_rows)


def augment_pose_affine(dataframe: pd.DataFrame, augmentations_per_video: int = 20, *,
                        scale_min: float = .90, scale_max: float = 1.10,
                        rotation_min_deg: float = -5., rotation_max_deg: float = 5.,
                        max_translation_ratio: float = .05, seed: int = 42,
                        margin_ratio: float = 0., zero_as_missing: bool = True,
                        max_fit_attempts: int = 100, n_jobs: int = -1):
    """Return exactly ``augmentations_per_video`` combined affine variants per source video."""
    if dataframe.empty:
        raise ValueError("Input DataFrame is empty.")
    if (isinstance(augmentations_per_video, (bool, np.bool_))
            or not isinstance(augmentations_per_video, (int, np.integer))
            or augmentations_per_video < 1):
        raise ValueError("augmentations_per_video must be a positive integer.")
    if (isinstance(max_fit_attempts, (bool, np.bool_))
            or not isinstance(max_fit_attempts, (int, np.integer))
            or max_fit_attempts < 1):
        raise ValueError("max_fit_attempts must be a positive integer.")
    numeric_parameters = {
        "scale_min": scale_min, "scale_max": scale_max,
        "rotation_min_deg": rotation_min_deg, "rotation_max_deg": rotation_max_deg,
        "max_translation_ratio": max_translation_ratio, "margin_ratio": margin_ratio,
    }
    try:
        finite_parameters = all(np.isscalar(value) and np.isfinite(value)
                                for value in numeric_parameters.values())
    except TypeError:
        finite_parameters = False
    if not finite_parameters:
        raise ValueError("All augmentation range parameters must be finite numbers.")
    if not 0 < scale_min <= 1 <= scale_max:
        raise ValueError("Require 0 < scale_min <= 1 <= scale_max.")
    if rotation_min_deg > rotation_max_deg:
        raise ValueError("rotation_min_deg must be <= rotation_max_deg.")
    if not 0 <= max_translation_ratio < .5 or not 0 <= margin_ratio < .5:
        raise ValueError("max_translation_ratio and margin_ratio must be in [0, .5).")
    missing = {"video_name", "frame_width", "frame_height"} - set(dataframe.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if dataframe["video_name"].isna().any():
        raise ValueError("video_name values must not be missing.")
    schema = detect_feature_schema(dataframe)
    sort_columns = ["video_name"] + (["frame_idx"] if "frame_idx" in dataframe else [])
    groups = list(dataframe.sort_values(sort_columns, kind="stable").groupby("video_name", sort=False, observed=True))
    seeds = np.random.SeedSequence(seed).spawn(len(groups))
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_one_video)(name, group, schema, child_seed, augmentations_per_video, scale_min, scale_max,
            rotation_min_deg, rotation_max_deg, max_translation_ratio, margin_ratio, zero_as_missing, max_fit_attempts)
        for (name, group), child_seed in zip(groups, seeds))
    augmented, audit = (pd.concat([r[i] for r in results], ignore_index=True) for i in (0, 1))
    coordinates = augmented[schema["all_coord_cols"]].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        raise RuntimeError("Non-finite coordinate found in augmented output.")
    normalized = schema["xn_cols"] + schema["yn_cols"]
    if normalized and (augmented[normalized].to_numpy(float).min() < 0 or augmented[normalized].to_numpy(float).max() > 1):
        raise RuntimeError("Normalized coordinates outside [0, 1].")
    if schema["x_cols"]:
        widths = augmented["frame_width"].to_numpy(float)[:, None]
        heights = augmented["frame_height"].to_numpy(float)[:, None]
        x = augmented[schema["x_cols"]].to_numpy(float)
        y = augmented[schema["y_cols"]].to_numpy(float)
        if (np.any(x < 0) or np.any(x > widths)
                or np.any(y < 0) or np.any(y > heights)):
            raise RuntimeError("Pixel coordinates outside their frame boundaries.")
    return augmented, audit


def augment_pose_rotation_translation(dataframe: pd.DataFrame, augmentations_per_video: int = 20, *,
                                      seed: int = 42, max_rotation_degrees: float = 12., margin_ratio: float = 0.,
                                      zero_as_missing: bool = True, max_fit_attempts: int = 100, n_jobs: int = -1):
    """Backward-compatible wrapper with scale fixed at 1.0."""
    return augment_pose_affine(dataframe, augmentations_per_video, scale_min=1., scale_max=1.,
        rotation_min_deg=-max_rotation_degrees, rotation_max_deg=max_rotation_degrees,
        max_translation_ratio=.499, seed=seed, margin_ratio=margin_ratio,
        zero_as_missing=zero_as_missing, max_fit_attempts=max_fit_attempts, n_jobs=n_jobs)
