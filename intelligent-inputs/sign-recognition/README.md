# Egyptian Sign Recognition

This folder contains a research prototype that classifies videos from a fixed
56-label Egyptian Sign Language vocabulary. It is not a general sign-language
translator and does not model grammar or open-ended conversation.

## Pipeline overview

```mermaid
flowchart LR
    A["Labeled videos<br/>data/class/video"] --> B["YOLOv8n-pose<br/>17 COCO joints per frame"]
    B --> C["Inspect and clean<br/>select 13 joints, normalize x/y"]
    C --> D["Video-level affine augmentation<br/>scale, rotate, translate"]
    D --> E["Variable-length sequences<br/>26 values per frame"]
    E --> F["Bidirectional LSTM<br/>56 output classes"]
    F --> G["PyTorch checkpoint"]
    G --> H["Local webcam application"]
    H --> I["YOLO pose + confidence filtering"]
    I --> J["30-motion-frame rolling window"]
    J --> K["Top class and confidence"]
    I --> L["Live pose overlay<br/>small joints and motion trails"]
```

## 1. Video data and pose extraction

The collection notebook reads labeled videos from class-named folders under
`Data collection & Investigation/data/`. YOLOv8-pose extracts the 17 COCO body
keypoints for each frame, along with pixel and normalized coordinates,
confidence scores, frame size, and timing metadata. The current coordinate
table contains 476 source videos across 56 labels.

The analysis notebooks inspect keypoint confidence, missing values, frame
counts, and coordinate movement over time. The training feature table keeps
13 selected joints (26 normalized x/y values) for each frame. The plots below
show normalized joint trajectories, average joint speed, and detector
confidence for one sample video.

![Normalized keypoint trajectories and confidence over time](readme-assets/collection_pose_timeseries.png)

## 2. Cleaning and augmentation

The augmentation notebook reads the selected-feature table and creates 50
video-level affine variants per source video. A single scale, rotation, and
translation is shared across every frame and keypoint in a variant, preserving
the motion sequence. The saved run creates 23,800 augmented sequences
(476 source videos x 50 variants), using scale factors from 0.50 to 1.50,
rotation from -5 to +5 degrees, translation capped at 5% of frame dimensions,
and a 1% frame margin. Invalid coordinates are repaired within each video and
the output is checked against frame boundaries.

The output includes `video_keypoint_coordinates_affine_augmented.csv` and an
audit table containing the requested and applied transforms. The figure
compares one original pose frame with its first affine variant.

![Original and affine-augmented pose coordinates](readme-assets/affine_pose_example.png)

## 3. Sequence model training

The model notebook sorts frames within each video, interpolates missing feature
values within that video, and builds variable-length sequences. Each frame has
26 normalized coordinate features from the 13 selected joints. The network is
a two-layer bidirectional LSTM with 128 hidden units, dropout, and a 56-class
output. Batches are padded and packed so the recurrent model can ignore padding;
training uses Adam, cross-entropy, validation-based checkpoint selection, and
early stopping.

The notebook's saved training log reports a test accuracy of **98.89%** on
4,760 sequences. This should be treated as a preliminary result, not a
trustworthy estimate of performance on unseen signers; see the evaluation
caveat below.

![Training and validation loss and accuracy from the saved notebook run](readme-assets/training_curves.png)

### Evaluation caveat

The training notebook intends a 60/20/20 split grouped by source video so that
augmentations of one recording stay in one split. However, its grouping code
strips the old `__translation_` suffix, while the current augmented filenames
use `__affine_`. As a result, affine variants can be treated as separate source
videos and may land in training, validation, and test sets. The reported score
may therefore be inflated by related clips crossing split boundaries.

Before using a score as evidence of generalization, fix the source-name parsing,
split original recordings (ideally by signer) before augmentation, augment only
the training split, then retrain and evaluate on untouched validation and test
signers.

## 4. Local webcam inference

`Production enviroment/main.py` loads `best_sign_language_lstm.pth` and
`Production enviroment/yolov8n-pose.pt`, opens a local camera, and runs pose
detection on each frame. It selects the model's 13 feature joints, rejects
low-confidence detections, and feeds motion-changing coordinate frames into a
30-frame rolling window. Once full, the model predicts and then updates its
prediction every five additional motion frames. The OpenCV window shows the
live pose joints, connections, short motion trails, and the most recent class;
the console prints each predicted class with its confidence. Press `q` to quit.
The current application does not save or upload camera frames.

Run from the sign-recognition directory with the project's Python dependencies
installed:

```bash
python "Production enviroment/main.py" --camera 0
```

The deployment uses a fixed 30-motion-frame window, whereas training sequences
are variable-length full-video sequences. This difference should be evaluated
and the training and inference sampling strategy aligned before relying on
live accuracy. The current application also always displays the top class; it
does not yet calibrate confidence or abstain on uncertain/unsupported signs.

## Future improvements

- **Improve evaluation first:** correct source grouping, split by signer where
  possible, and report macro-F1, per-class precision/recall, confusion matrix,
  latency, and performance on new recording conditions.
- **Improve features:** add hand and finger landmarks (for example, evaluate
  MediaPipe Holistic or another hand-pose estimator), use confidence-aware
  filtering, and test body-relative coordinates, joint angles, velocity, and
  acceleration features.
- **Compare temporal models:** benchmark the current BiLSTM against GRU,
  temporal convolutional networks, and graph-based pose models using the same
  signer-disjoint split. Compare recognition quality, runtime, and memory.
- **Harden deployment:** calibrate confidence, add an abstain/retry path,
  measure end-to-end camera latency, and consider ONNX or TensorFlow Lite only
  after validating an unseen-signer baseline.
- **Protect participants:** verify dataset consent, provenance, and license
  terms before reuse or redistribution. Keep inference on-device where
  feasible; request camera permission just before use and do not retain raw
  video.

## Project files

- `Data collection & Investigation/Data collection and orgranization.ipynb` -
  pose extraction and data inspection.
- `Data collection & Investigation/data augmentation.ipynb` and
  `Data collection & Investigation/pose_affine_augmentation.py` - affine
  augmentation and audit generation.
- `Model architecture.ipynb` - sequence preparation, training, and evaluation.
- `Production enviroment/main.py` - local webcam inference and pose overlay.
- `tests/` - focused tests for affine augmentation and the live inference
  pipeline.
