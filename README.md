# UAV Target Detection: Synthetic Data → YOLO11 → Raspberry Pi

Real-time detection of colored ground targets from a UAV camera. Built as part of the image processing work for a TEKNOFEST UAV team. <!-- TODO: yarışma/takım adını ve kendi rolünü 1 cümleyle yaz -->

The pipeline covers the full path from data to deployment: generating a synthetic training set, training a YOLO11n detector, exporting it to NCNN, and running it in real time on a Raspberry Pi camera.

<!-- TODO: kamera testinden kısa bir GIF ekle: ![demo](assets/demo.gif) -->

## Target Classes

| ID | Class | Shape | Color |
|----|-------|-------|-------|
| 0 | `mavi_kare` | Square | Blue |
| 1 | `kirmizi_kare` | Square | Red |
| 2 | `mavi_altigen` | Hexagon | Blue |
| 3 | `kirmizi_ucgen` | Triangle | Red |

## Pipeline

**1. Synthetic data generation** (`veri_uret.py`)
No labeled aerial footage was available at the start, so the training set was generated synthetically:
- Real ground photos (grass, soil, asphalt) used as backgrounds, with random 640×640 crops
- Targets drawn with random size, rotation and color variation; overlap between targets is prevented
- Augmentations: brightness changes, Gaussian blur, and shadow regions
- 10% negative samples (ground only, no targets) to reduce false alarms
- Labels written directly in YOLO format, with 4000 / 800 / 400 train / val / test images by default

**2. Training** (`egit.py`, `devam.py`)
YOLO11n (nano) was chosen because it is the smallest model in the family and can run in real time on edge hardware. `devam.py` resumes an interrupted training run from the last checkpoint.

**3. Real-data fine-tuning**
The model was then fine-tuned with real images captured by the Raspberry Pi camera to close the gap between synthetic and real-world data. <!-- TODO: kaç görüntü kullanıldı? -->

**4. Edge deployment** (`ncnn_export.py`, `kamera_test.py`)
The trained model was exported to NCNN, an inference framework optimized for ARM CPUs, and run on a Raspberry Pi with a live camera feed. <!-- TODO: RPi modeli ve FPS: "runs at X FPS on Raspberry Pi 4" -->

**5. Camera calibration** (`kamera_kalibrasyon.py`)
Chessboard calibration computes the camera matrix and lens distortion coefficients needed to undistort frames and map target pixels to real-world positions.

## Results (synthetic validation set)

| Precision | Recall | mAP50 | mAP50-95 |
|-----------|--------|-------|----------|
| 0.90 | 1.00 | 0.91 | 0.90 |

![Training curves](assets/results.png)

<p align="center"><img src="assets/confusion_matrix.png" width="550"></p>

**Analysis:** The model never confuses one target class with another, and it misses no targets (recall = 1.0). All of the errors are false positives: about 10% of predictions fall on locations labeled as background. The cause turned out to be a bug in the original data generator. For the intended 10% negative samples, it drew the targets but then deleted their labels, so the model was trained on targets marked as background. The generator in this repo is fixed: negative samples now contain no targets at all.

The sharp drop in training losses at epoch 40 is expected. Ultralytics turns off mosaic augmentation for the last 10 epochs, so training images become easier.

> These metrics are measured on synthetic validation data. Real-world performance is lower, which is why the model was fine-tuned with real camera images.

## Usage

```bash
pip install -r requirements.txt

# 1. Generate data (put background photos in dataset/arkaplanlar/ first)
python veri_uret.py --train 4000 --val 800 --test 400

# 2. Train
python egit.py --epochs 50 --device cpu      # or --device 0 for an NVIDIA GPU

# 3. Export for Raspberry Pi
python ncnn_export.py --model runs/detect/teknofest_model/weights/best.pt

# 4. Live camera test
python kamera_test.py --model best.pt               # laptop
python kamera_test.py --model best_ncnn_model       # Raspberry Pi

# Camera calibration
python kamera_kalibrasyon.py calib_photos/ --kare-boyutu 25
```

## Repository Structure

```
├── veri_uret.py            # Synthetic dataset generator
├── egit.py                 # YOLO11 training
├── devam.py                # Resume interrupted training
├── ncnn_export.py          # Export model to NCNN for Raspberry Pi
├── kamera_test.py          # Real-time detection with FPS display
├── kamera_kalibrasyon.py   # Chessboard camera calibration
├── data.yaml               # Dataset definition
└── assets/                 # Result figures
```

## Notes

- The dataset, real camera images and trained weights belong to the team and are not included.
- AI-assisted coding tools were used during development.

## Tech Stack

Python · Ultralytics YOLO11 · OpenCV · NumPy · NCNN · Raspberry Pi
