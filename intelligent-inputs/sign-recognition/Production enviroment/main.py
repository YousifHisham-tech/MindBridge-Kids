from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
CLASSIFIER_PATH = PROJECT_DIR / "best_sign_language_lstm.pth"
POSE_WEIGHTS_PATH = APP_DIR / "yolov8n-pose.pt"

CAMERA_FPS = 30
# Absolute normalized x/y displacement required to store a frame (~6 px at 640 px).
MOTION_THRESHOLD = 0.01
MIN_SEQUENCE_FRAMES = 30
MAX_SEQUENCE_FRAMES = 30
IDLE_TIMEOUT_SECONDS = 1.5
POST_PREDICTION_REARM_SECONDS = 0.4
KEYPOINT_CONFIDENCE_THRESHOLD = 0.4
MIN_CONFIDENT_KEYPOINTS = 6
MODEL_INPUT_SIZE = 26
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.2

# These are the normalized features in the exact order used during training.
FEATURE_KEYPOINTS = (
    "left_shoulder",
    "nose",
    "right_shoulder",
    "right_eye",
    "left_eye",
    "left_elbow",
    "right_elbow",
    "right_wrist",
    "left_wrist",
    "left_hip",
    "right_ear",
    "right_hip",
    "left_ear",
)

# COCO order used by yolov8n-pose.pt.
COCO_KEYPOINT_INDEX = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
}
FEATURE_KEYPOINT_INDICES = tuple(
    COCO_KEYPOINT_INDEX[name] for name in FEATURE_KEYPOINTS
)

# LabelEncoder orders these class names alphabetically during training.
CLASS_NAMES = (
    "3amel eh",
    "3ieb",
    "3rabia",
    "3waz",
    "akhoia",
    "alam",
    "bhab",
    "bkrh",
    "bsor3a",
    "delwaty",
    "docktor",
    "efrdha",
    "ehtrem nfsk",
    "elnhrda",
    "ermy wra dhrk",
    "fatan",
    "fe sark",
    "flos",
    "fokk many",
    "gomma",
    "harmy",
    "hba hba",
    "helw awy",
    "hta hta",
    "kdab",
    "khaif",
    "khaly balk",
    "khatbty",
    "kolya",
    "ktab",
    "mafish",
    "makar",
    "manzel",
    "mash mashy",
    "mashy",
    "meraty",
    "mohands",
    "moshwash",
    "msh 3waz",
    "oda",
    "sabhl elkheer",
    "sabhlala",
    "sadak",
    "sahby",
    "sbak",
    "shar3",
    "shbak",
    "t3ban",
    "tmam",
    "whashny",
    "whda whda",
    "y7takr",
    "yabky",
    "yadhk",
    "yallhwy",
    "yshtm",
)


class SignLanguageLSTM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=MODEL_INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=DROPOUT,
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(HIDDEN_SIZE * 2, len(CLASS_NAMES))

    def forward(self, sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(
            sequence,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        final_hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(final_hidden))


def load_classifier(device: torch.device) -> SignLanguageLSTM:
    if not CLASSIFIER_PATH.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {CLASSIFIER_PATH}")

    model = SignLanguageLSTM().to(device)
    state_dict = torch.load(
        CLASSIFIER_PATH,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def extract_features(
    result: object,
    frame_width: int,
    frame_height: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    keypoints = getattr(result, "keypoints", None)
    keypoint_data = getattr(keypoints, "data", None)
    if keypoint_data is None or len(keypoint_data) == 0:
        return None

    people = keypoint_data.detach().cpu().numpy()
    if people.ndim != 3 or people.shape[1:] != (17, 3):
        return None

    person_index = 0
    boxes = getattr(result, "boxes", None)
    box_confidence = getattr(boxes, "conf", None)
    if box_confidence is not None and len(box_confidence) == len(people):
        person_index = int(torch.argmax(box_confidence).item())

    selected = people[person_index, FEATURE_KEYPOINT_INDICES]
    xy = selected[:, :2].astype(np.float32)
    confidence = selected[:, 2]
    finite = np.isfinite(xy).all(axis=1)
    valid = finite & (confidence >= KEYPOINT_CONFIDENCE_THRESHOLD)
    if int(valid.sum()) < MIN_CONFIDENT_KEYPOINTS:
        return None

    xy /= np.array([frame_width, frame_height], dtype=np.float32)
    features = xy.reshape(MODEL_INPUT_SIZE)
    return features, valid


def has_significant_change(
    current: np.ndarray,
    current_valid: np.ndarray,
    reference: np.ndarray,
    reference_valid: np.ndarray,
) -> bool:
    comparable = current_valid & reference_valid
    if not comparable.any():
        return False

    current_xy = current.reshape(len(FEATURE_KEYPOINTS), 2)
    reference_xy = reference.reshape(len(FEATURE_KEYPOINTS), 2)
    coordinate_changes = np.abs(current_xy - reference_xy)
    return bool(np.any(coordinate_changes[comparable] >= MOTION_THRESHOLD))


def predict_word(
    model: SignLanguageLSTM,
    sequence: list[np.ndarray],
    device: torch.device,
) -> tuple[str, float]:
    sequence_array = np.stack(sequence).astype(np.float32, copy=False)
    inputs = torch.from_numpy(sequence_array).unsqueeze(0).to(device)
    lengths = torch.tensor([len(sequence_array)], dtype=torch.long)

    with torch.inference_mode():
        probabilities = torch.softmax(model(inputs, lengths), dim=1)[0]
    class_index = int(torch.argmax(probabilities).item())
    return CLASS_NAMES[class_index], float(probabilities[class_index].item())


def run_camera(camera_index: int = 0) -> None:
    if not POSE_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Pose checkpoint not found: {POSE_WEIGHTS_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pose_device: int | str = 0 if torch.cuda.is_available() else "cpu"
    classifier = load_classifier(device)
    pose_model = YOLO(str(POSE_WEIGHTS_PATH))

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera index {camera_index}.")
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    reported_fps = camera.get(cv2.CAP_PROP_FPS)
    if reported_fps <= 0:
        reported_fps = float(CAMERA_FPS)

    print(f"Camera active at approximately {reported_fps:.1f} FPS. Press q to quit.")
    print(
        f"Motion threshold: {MOTION_THRESHOLD:.2f} normalized coordinate units; "
        f"sequence length: {MIN_SEQUENCE_FRAMES}-{MAX_SEQUENCE_FRAMES} frames."
    )

    sequence: list[np.ndarray] = []
    reference_features: np.ndarray | None = None
    reference_valid: np.ndarray | None = None
    last_motion_time: float | None = None
    prediction_emitted = False
    last_prediction: str | None = None

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Camera frame could not be read; stopping.")
                break

            height, width = frame.shape[:2]
            results = pose_model.predict(
                source=frame,
                verbose=False,
                device=pose_device,
            )
            now = time.monotonic()
            detected = extract_features(results[0], width, height) if results else None

            rearm_timeout = (
                POST_PREDICTION_REARM_SECONDS
                if prediction_emitted
                else IDLE_TIMEOUT_SECONDS
            )
            if (
                sequence
                and last_motion_time is not None
                and now - last_motion_time >= rearm_timeout
            ):
                if len(sequence) >= MIN_SEQUENCE_FRAMES and not prediction_emitted:
                    word, confidence = predict_word(classifier, sequence, device)
                    last_prediction = word
                    print(f"Predicted sign: {word} ({confidence:.1%})")
                elif not prediction_emitted:
                    print(
                        f"Sequence discarded: {len(sequence)} changed frames "
                        f"(minimum {MIN_SEQUENCE_FRAMES})."
                    )

                sequence.clear()
                reference_features = None
                reference_valid = None
                last_motion_time = None
                prediction_emitted = False

            if detected is not None:
                features, valid = detected
                if reference_features is None or reference_valid is None:
                    features[~np.isfinite(features)] = 0.0
                    reference_features = features.copy()
                    reference_valid = valid.copy()
                    changed = False
                else:
                    invalid_coordinates = ~np.isfinite(features)
                    features[invalid_coordinates] = reference_features[invalid_coordinates]
                    changed = has_significant_change(
                        features,
                        valid,
                        reference_features,
                        reference_valid,
                    )

                if reference_features is not None and reference_valid is not None and changed:
                    reference_features = features.copy()
                    reference_valid = valid.copy()
                    last_motion_time = now

                    if len(sequence) < MAX_SEQUENCE_FRAMES:
                        sequence.append(features.copy())

                    if (
                        len(sequence) == MAX_SEQUENCE_FRAMES
                        and not prediction_emitted
                    ):
                        word, confidence = predict_word(classifier, sequence, device)
                        last_prediction = word
                        print(f"Predicted sign: {word} ({confidence:.1%})")
                        prediction_emitted = True

            status = f"CAMERA ACTIVE | sequence frames: {len(sequence)}/{MAX_SEQUENCE_FRAMES}"
            if prediction_emitted:
                status += " | waiting for next sign"
            cv2.putText(
                frame,
                status,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            prediction_text = (
                f"Last prediction: {last_prediction}"
                if last_prediction is not None
                else "Last prediction: none"
            )
            cv2.putText(
                frame,
                prediction_text,
                (12, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Press q to quit",
                (12, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("Sign language recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live sign language recognition.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index.")
    arguments = parser.parse_args()
    run_camera(arguments.camera)


if __name__ == "__main__":
    main()