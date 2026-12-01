"""Synthetic regression tests for video-level affine pose augmentation."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

MODULE = Path(__file__).parents[1] / "Data collection & Investigation" / "pose_affine_augmentation.py"
SPEC = spec_from_file_location("pose_affine_augmentation", MODULE)
pose_affine = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(pose_affine)


def _source():
    rows = []
    for video in ("first.mp4", "second.mp4"):
        for frame in range(4):
            nose_x, nose_y = 45 + frame, 35 + frame
            wrist_x, wrist_y = 65 + frame, 60 + frame
            rows.append({"video_name": video, "class_name": "sign", "frame_idx": frame,
                         "frame_width": 160, "frame_height": 120, "nose_x": nose_x, "nose_y": nose_y,
                         "left_wrist_x": wrist_x, "left_wrist_y": wrist_y,
                         "nose_x_norm": nose_x / 160, "nose_y_norm": nose_y / 120,
                         "left_wrist_x_norm": wrist_x / 160, "left_wrist_y_norm": wrist_y / 120,
                         "nose_conf": .9, "left_wrist_conf": .8})
    return pd.DataFrame(rows)


def test_affine_count_metadata_and_coordinate_safety():
    source = _source()
    original = source.copy(deep=True)
    augmented, audit = pose_affine.augment_pose_affine(source, augmentations_per_video=4, seed=91, n_jobs=1)

    assert len(augmented) == len(source) * 4
    assert augmented.groupby("source_video_name")["video_name"].nunique().eq(4).all()
    assert augmented.groupby("video_name").size().eq(4).all()
    assert audit.groupby("source_video_name").size().eq(4).all()
    assert set(audit["scale_kind"]) == {"contracted", "expanded"}
    assert augmented.groupby("video_name")["scale_factor"].nunique().eq(1).all()
    assert augmented.groupby("video_name")["rotation_angle"].nunique().eq(1).all()
    assert augmented.groupby("video_name")[["translation_x", "translation_y"]].nunique().eq(1).all().all()
    assert augmented.filter(regex=r"_(x|y)_norm$").ge(0).all().all()
    assert augmented.filter(regex=r"_(x|y)_norm$").le(1).all().all()
    assert augmented[["nose_x", "left_wrist_x"]].ge(0).all().all()
    assert augmented[["nose_y", "left_wrist_y"]].ge(0).all().all()
    assert augmented[["nose_x", "left_wrist_x"]].le(160).all().all()
    assert augmented[["nose_y", "left_wrist_y"]].le(120).all().all()
    pd.testing.assert_frame_equal(source, original)
    assert augmented.groupby("video_name")["frame_idx"].apply(list).map(
        lambda indices: indices == [0, 1, 2, 3]).all()
    expected_metadata = source.set_index(["video_name", "frame_idx"])
    for column in ("class_name", "frame_width", "frame_height", "nose_conf", "left_wrist_conf"):
        expected = augmented.set_index(["source_video_name", "frame_idx"]).index.map(
            expected_metadata[column])
        assert np.array_equal(augmented[column].to_numpy(), expected)


def test_distances_scale_and_seed_are_reproducible():
    source = _source()
    first, first_audit = pose_affine.augment_pose_affine(source, augmentations_per_video=2, seed=8, n_jobs=1)
    second, second_audit = pose_affine.augment_pose_affine(source, augmentations_per_video=2, seed=8, n_jobs=1)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first_audit, second_audit)

    generated = first[first["video_name"].eq("first.mp4__affine_01")]
    original = source[source["video_name"].eq("first.mp4")]
    before = np.hypot(original.nose_x.to_numpy() - original.left_wrist_x.to_numpy(),
                      original.nose_y.to_numpy() - original.left_wrist_y.to_numpy())
    after = np.hypot(generated.nose_x.to_numpy() - generated.left_wrist_x.to_numpy(),
                     generated.nose_y.to_numpy() - generated.left_wrist_y.to_numpy())
    assert np.allclose(after, before * generated.scale_factor.iloc[0])
    assert np.allclose(generated.nose_x_norm * 160, generated.nose_x)
    assert np.allclose(generated.nose_y_norm * 120, generated.nose_y)


def test_normalized_only_inputs_and_parallel_execution_are_consistent():
    source = _source().drop(columns=[
        "nose_x", "nose_y", "left_wrist_x", "left_wrist_y",
    ])
    serial, serial_audit = pose_affine.augment_pose_affine(
        source, augmentations_per_video=3, seed=17, n_jobs=1)
    parallel, parallel_audit = pose_affine.augment_pose_affine(
        source, augmentations_per_video=3, seed=17, n_jobs=2)

    pd.testing.assert_frame_equal(serial, parallel)
    pd.testing.assert_frame_equal(serial_audit, parallel_audit)
    assert np.isfinite(serial[["nose_x_norm", "nose_y_norm",
                               "left_wrist_x_norm", "left_wrist_y_norm"]]).all().all()
    assert serial.filter(regex=r"_(x|y)_norm$").ge(0).all().all()
    assert serial.filter(regex=r"_(x|y)_norm$").le(1).all().all()


def test_boundary_keypoints_fall_back_to_safe_contraction():
    source = _source()
    source["nose_y"] = 0.
    source["left_wrist_y"] = 120.
    source["nose_y_norm"] = 0.
    source["left_wrist_y_norm"] = 1.

    augmented, audit = pose_affine.augment_pose_affine(
        source, augmentations_per_video=2, seed=2, scale_min=.9, scale_max=1.1,
        rotation_min_deg=-5, rotation_max_deg=5, margin_ratio=.01, n_jobs=1)

    assert len(augmented) == len(source) * 2
    assert audit["feasibility_adjusted"].any()
    assert audit["scale_factor"].between(.9, 1.1).all()
    assert augmented.filter(regex=r"_(x|y)_norm$").ge(0).all().all()
    assert augmented.filter(regex=r"_(x|y)_norm$").le(1).all().all()
    assert augmented[["nose_y", "left_wrist_y"]].ge(1.2).all().all()
    assert augmented[["nose_y", "left_wrist_y"]].le(118.8).all().all()


def test_invalid_coordinate_schema_and_nonfinite_parameters_are_rejected():
    mismatch = _source().drop(columns=["left_wrist_x_norm", "left_wrist_y_norm"])
    try:
        pose_affine.augment_pose_affine(mismatch, augmentations_per_video=1, n_jobs=1)
    except ValueError as error:
        assert "same keypoints" in str(error)
    else:
        raise AssertionError("Mismatched pixel/normalized keypoints should be rejected.")

    try:
        pose_affine.augment_pose_affine(_source(), rotation_min_deg=np.nan, n_jobs=1)
    except ValueError as error:
        assert "finite numbers" in str(error)
    else:
        raise AssertionError("Non-finite augmentation ranges should be rejected.")
