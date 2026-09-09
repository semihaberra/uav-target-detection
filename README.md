# aerial-synthetic-data-and-calibration
# Aerial Synthetic Data Generation & Camera Calibration

This repository contains generic computer vision utility scripts for autonomous UAV workflows, focusing on synthetic dataset generation and camera distortion calibration.

## Features
* **Synthetic Data Generation (`synthetic_generator.py`):** Automatically generates training datasets by overlaying geometric shapes (e.g., targets) on background images. Features an AABB (Axis-Aligned Bounding Box) collision detection algorithm to prevent shape overlapping.
* **Camera Calibration (`camera_calibration.py`):** Calculates the camera matrix and distortion coefficients using standard OpenCV chessboard calibration methods, essential for accurate target coordinate mapping in autonomous flights.

## Technologies Used
* Python 3
* OpenCV (cv2)
* NumPy

## Setup & Usage
1. Clone the repository: `git clone https://github.com/your-username/aerial-synthetic-data-and-calibration.git`
2. Install requirements: `pip install -r requirements.txt`
3. Run the synthetic generator: `python synthetic_generator.py`
