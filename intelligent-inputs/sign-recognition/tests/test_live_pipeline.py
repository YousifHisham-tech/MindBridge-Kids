from collections import deque
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

MODULE = Path(__file__).parents[1] / "Production enviroment" / "main.py"
SPEC = spec_from_file_location("live_sign_pipeline", MODULE)
live_pipeline = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(live_pipeline)


def _result(confidence=0.9):
    keypoints = np.zeros((1, 17, 3), dtype=np.float32)
    for index in range(17):
        keypoints[0, index] = (index * 10 + 5, index * 8 + 4, confidence)
    return SimpleNamespace(
        keypoints=SimpleNamespace(data=torch.from_numpy(keypoints)),
        boxes=None,
    )


def test_extract_features_matches_training_order_and_normalizes_coordinates():
    features, valid = live_pipeline.extract_features(_result(), 640, 480)

    assert features.shape == (26,)
    assert valid.shape == (13,)
    assert valid.all()
    assert np.isclose(features[0], 55 / 640)  # left shoulder is first in training.
    assert np.isclose(features[2], 5 / 640)  # nose is second in training.


def test_motion_threshold_checks_any_coordinate_of_a_reliable_keypoint():
    reference = np.zeros(26, dtype=np.float32)
    current_valid = np.ones(13, dtype=bool)
    reference_valid = np.ones(13, dtype=bool)

    current = reference.copy()
    current[0] = live_pipeline.MOTION_THRESHOLD
    assert live_pipeline.has_significant_change(
        current, current_valid, reference, reference_valid
    )

    current[0] = live_pipeline.MOTION_THRESHOLD - 0.001
    assert not live_pipeline.has_significant_change(
        current, current_valid, reference, reference_valid
    )

    current[0] = 0.3
    current_valid[0] = False
    assert not live_pipeline.has_significant_change(
        current, current_valid, reference, reference_valid
    )


def test_pose_without_enough_confident_model_keypoints_is_ignored():
    result = _result()
    result.keypoints.data[0, :, 2] = 0.1
    for index in range(5):
        result.keypoints.data[0, index, 2] = 0.9

    assert live_pipeline.extract_features(result, 640, 480) is None


def test_pose_motion_overlay_draws_small_points_and_keeps_a_trail():
    features, valid = live_pipeline.extract_features(_result(), 640, 480)
    trails = [
        deque(maxlen=live_pipeline.POSE_TRAIL_LENGTH)
        for _ in live_pipeline.FEATURE_KEYPOINTS
    ]
    first_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    live_pipeline.draw_pose_motion(first_frame, (features, valid), trails)

    moved_features = features.copy()
    moved_features[0] += 0.05
    second_frame = np.zeros_like(first_frame)
    live_pipeline.draw_pose_motion(second_frame, (moved_features, valid), trails)

    assert len(trails[0]) == 2
    assert trails[0][0] != trails[0][1]
    current_point = trails[0][-1]
    assert current_point is not None
    first_point = trails[0][0]
    assert first_point is not None
    assert tuple(second_frame[current_point[1], current_point[0]]) == (0, 255, 255)
    trail_midpoint = ((first_point[0] + current_point[0]) // 2, current_point[1])
    assert second_frame[trail_midpoint[1], trail_midpoint[0], 1] > 0
    assert second_frame[trail_midpoint[1], trail_midpoint[0], 2] > 0


def test_camera_loop_uses_rolling_motion_window_and_five_frame_stride(monkeypatch, capsys):
    class FakeCamera:
        def __init__(self):
            self.index = 0
            self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

        def isOpened(self):
            return True

        def set(self, *_args):
            return True

        def get(self, *_args):
            return 30.0

        def read(self):
            if self.index >= 107:
                return False, None
            self.frame[0, 0, 0] = self.index
            self.index += 1
            return True, self.frame

        def release(self):
            pass

    class FakePoseModel:
        def predict(self, source, **_kwargs):
            frame_index = int(source[0, 0, 0])
            x = 300 if 51 <= frame_index <= 55 else (
                100 if frame_index % 2 == 0 else 300
            )
            points = np.zeros((1, 17, 3), dtype=np.float32)
            points[0, :, :] = (200, 200, 0.9)
            points[0, 5, 0] = x
            result = SimpleNamespace(
                keypoints=SimpleNamespace(data=torch.from_numpy(points)),
                boxes=None,
            )
            return [result]

    camera = FakeCamera()
    prediction_windows = []
    clock = iter(index * 0.1 for index in range(107))

    monkeypatch.setattr(live_pipeline, "load_classifier", lambda _device: object())
    monkeypatch.setattr(live_pipeline, "YOLO", lambda _path: FakePoseModel())
    monkeypatch.setattr(live_pipeline.cv2, "VideoCapture", lambda _index: camera)
    monkeypatch.setattr(live_pipeline.cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(live_pipeline.cv2, "waitKey", lambda _delay: -1)
    monkeypatch.setattr(live_pipeline.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(live_pipeline.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        live_pipeline,
        "predict_word",
        lambda _model, sequence, _device: (
            prediction_windows.append(np.stack(sequence).copy()) or "sign",
            0.99,
        ),
    )

    live_pipeline.run_camera()

    assert [len(window) for window in prediction_windows] == [30] * 10
    for window_index in (0, 1, 2, 3, 5, 6, 7, 8):
        np.testing.assert_array_equal(
            prediction_windows[window_index + 1][:-5],
            prediction_windows[window_index][5:],
        )
    assert capsys.readouterr().out.count("Predicted sign: sign") == 10
