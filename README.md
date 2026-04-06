# Military Object Detection Dataset & Training Pipeline

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-8.3.0-00FFFF.svg)](https://github.com/ultralytics/ultralytics)

A comprehensive military object detection system using YOLOv8 for identifying and classifying 12 distinct classes of military and civilian objects. This project includes complete training, validation, and inference pipelines optimized for high-performance GPU training.

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
  - [Training](#training)
  - [Validation](#validation)
  - [Testing/Inference](#testinginference)
- [Configuration](#configuration)
- [Results](#results)
- [Author](#author)

## 🎯 Overview

This project implements a state-of-the-art object detection system designed for military and defense applications. It uses YOLOv8 (Large variant) to detect and classify objects in battlefield scenarios, reconnaissance imagery, and security surveillance contexts.

**Key Features:**
- 12-class military object detection
- YOLOv8 Large model (43.7M parameters) with resume capability
- Optimized for RTX A5000 GPU (batch size: 40, 23.5GB VRAM)
- Advanced augmentation pipeline (Mosaic, MixUp, Copy-Paste)
- Comprehensive training with regularization (Dropout 0.15, Label Smoothing 0.1)
- Dataset analysis tool for class imbalance detection
- Per-class validation metrics with visualizations
- Test inference with YOLO format output for submissions
- Automatic checkpoint resuming for interrupted training

## 📊 Dataset

### Classes (12 total)

| Class ID | Class Name | Occurrences | Description |
|----------|------------|-------------|-------------|
| 0 | `camouflage_soldier` | 5,376 | Soldiers in camouflage gear |
| 1 | `weapon` | 1,568 | Firearms and handheld weaponry |
| 2 | `military_tank` | 20,059 | Armored combat vehicles |
| 3 | `military_truck` | 1,489 | Military transport trucks |
| 4 | `military_vehicle` | 2,464 | General military vehicles |
| 5 | `civilian` | 53 | Unarmed civilians |
| 6 | `soldier` | 7,807 | Military personnel (no camouflage) |
| 7 | `civilian_vehicle` | 586 | Non-military vehicles |
| 8 | `military_artillery` | 606 | Heavy artillery systems |
| 9 | `trench` | 44 | Defensive earthworks |
| 10 | `military_aircraft` | 8,636 | Combat/surveillance aircraft |
| 11 | `military_warship` | 2,134 | Naval warfare vessels |

**Total Instances:** 50,822+ annotations across all classes

### Dataset Structure

```
military_object_dataset/
├── train/              # Training dataset (separate location)
│   ├── images/
│   └── labels/
├── val/                # Validation dataset (in workspace)
│   ├── images/
│   └── labels/
└── test/               # Test dataset (separate location)
    └── images/
```

## 📁 Project Structure

```
military_object_dataset/
├── README.md                    # This file
├── dataset.md                   # Dataset documentation
├── requirements.txt             # Python dependencies
├── military_dataset.yaml        # YOLO dataset configuration
├── train.py                     # Advanced training script with dataset analysis
├── validate.py                  # Comprehensive validation with metrics
├── test.py                      # Test inference with YOLO format output
├── yolov8l.pt                   # YOLOv8 Large pretrained weights (43.7M params)
├── yolo26n.pt                   # YOLOv26 Nano weights (alternative model)
├── .venv/                       # Python virtual environment
├── runs/
│   └── detect/
│       ├── output/              # Training outputs
│       │   └── train/
│       │       ├── weights/
│       │       │   ├── best.pt  # Best model checkpoint
│       │       │   └── last.pt  # Last epoch checkpoint (for resuming)
│       │       └── results.csv  # Training history
│       └── val/                 # Validation results
├── test_predictions/
│   ├── txt_predictions/         # YOLO format predictions (for submission)
│   │   ├── 000001.txt
│   │   ├── 000002.txt
│   │   └── ...
│   └── visualizations/          # Annotated test images
├── validation_results/          # Validation metrics and visualizations
│   ├── predictions/
│   ├── visualizations/          # Per-class AP, PR curves
│   └── metrics/                 # JSON metrics exports
└── val/                         # Validation dataset
    ├── images/
    └── labels/
```

## 🔧 Requirements

### Hardware
- **GPU:** NVIDIA GPU with 24GB+ VRAM (optimized and tested on RTX A5000 with 23.5GB)
- **RAM:** 32GB+ recommended (disk cache used to reduce RAM requirements)
- **Storage:** 50GB+ for dataset and outputs

**GPU Optimization:**
- Batch size of 40 optimized for 23.5GB VRAM
- Mixed precision training (AMP) enabled for faster training
- 16 worker threads for efficient data loading
- Disk cache instead of RAM cache to avoid memory issues

### Software
- Python 3.8+
- CUDA 11.8+ (for GPU acceleration)
- PyTorch 2.5.1+
- Ultralytics YOLOv8 8.3.0+

### Python Dependencies

```
torch==2.5.1
torchvision==0.20.1
ultralytics==8.3.0
opencv-python==4.10.0.84
numpy==1.26.4
matplotlib==3.9.0
PyYAML==6.0.1
tqdm==4.66.4
```

## 🚀 Installation

1. **Navigate to the project directory:**
   ```bash
   cd military_object_dataset
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   # source .venv/bin/activate  # On Linux/Mac
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify CUDA availability:**
   ```bash
   python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"}')"
   ```
   Should output:
   ```
   CUDA Available: True
   GPU: NVIDIA RTX A5000 (or your GPU name)
   ```

5. **Verify project structure:**
   Ensure these files exist:
   - `military_dataset.yaml` - Dataset configuration
   - `yolov8l.pt` - Pretrained weights
   - `train.py`, `validate.py`, `test.py` - Main scripts
   - Validation data in `val/images/` and `val/labels/`

## 💻 Usage

### Training

Train the YOLOv8 Large model on the military object dataset:

```bash
python train.py
```

**Training Process:**

1. **System Check:**
   - Verifies PyTorch and CUDA installation
   - Displays GPU name and available VRAM
   - Ensures GPU is available (training requires GPU)

2. **Dataset Analysis:**
   - Analyzes training set for class distribution
   - Identifies class imbalance issues
   - Shows rare classes (< 1% of total instances)
   - Calculates imbalance ratio

3. **Training Execution:**
   - **Fresh Training:** Starts from pretrained YOLOv8l weights
   - **Resume Training:** Automatically detects and resumes from last checkpoint
   - Real-time progress updates with ETA
   - Saves checkpoints every 10 epochs
   - Early stopping with patience of 5 epochs

**Resume Capability:**
If training is interrupted, simply run `python train.py` again. The script automatically:
- Detects existing checkpoint at `runs/detect/output/train/weights/last.pt`
- Resumes from the last epoch
- Continues appending to `results.csv`
- Preserves all optimizer states and learning rate schedule

**Example Output:**
```
==============================================================
IMPROVED MILITARY OBJECT DETECTION TRAINING
==============================================================

🖥️  System Info:
  PyTorch: 2.5.1
  CUDA Available: True
  GPU: NVIDIA RTX A5000
  GPU Memory: 23.5 GB
  Device: GPU 0 (Optimized for 23GB VRAM)

==============================================================
DATASET ANALYSIS
==============================================================

Training Set Statistics:
  Total labeled images: 5,000
  Empty labels: 12
  Total objects: 50,822
  Avg objects per image: 10.18

Class Distribution (Most to Least Common):
   2. military_tank          : 20059 ( 39.5%)
  10. military_aircraft      :  8636 ( 17.0%)
   6. soldier                :  7807 ( 15.4%)
  ...
   9. trench                 :    44 (  0.1%) ⚠️ RARE CLASS
   5. civilian               :    53 (  0.1%) ⚠️ RARE CLASS

⚠️  Class Imbalance Ratio: 455.4:1
    (Highest: 20059 | Lowest: 44)
    SEVERE IMBALANCE - Consider class weights or oversampling
```

**Training Configuration Highlights:**
- **Model:** YOLOv8 Large (43.7M parameters)
- **Epochs:** 35 (with early stopping, patience=5)
- **Batch Size:** 40 (optimized for RTX A5000 - 23.5GB VRAM)
- **Image Size:** 640x640
- **Optimizer:** AdamW (weight_decay: 0.0005)
- **Learning Rate:** 0.0005 (initial) → 0.001 (final) with cosine schedule
- **Regularization:** Dropout (0.15), Label Smoothing (0.1)
- **Cache:** Disk cache for memory optimization
- **Workers:** 16 threads for data loading

**Advanced Augmentation Pipeline:**
- Mosaic: 1.0 (disabled in last 15 epochs)
- MixUp: 0.15
- Copy-Paste: 0.1 (helps rare classes)
- HSV: H=0.015, S=0.7, V=0.4
- Rotation: ±10°
- Translation: ±10%
- Scale: 0.5
- Flip: Horizontal (0.5), No Vertical
- Perspective: 0.0001

**Training Features:**
- Automatic dataset analysis (class distribution, imbalance detection)
- Resume from last checkpoint if training interrupted
- Mixed precision training (AMP) for faster training
- Saves best model and last checkpoint every 10 epochs

Training outputs are saved to `runs/detect/output/train/`
- `weights/best.pt` - Best model by validation mAP
- `weights/last.pt` - Latest checkpoint for resuming
- `results.csv` - Training history

### Validation

Evaluate the trained model on the validation set with comprehensive metrics:

```bash
python validate.py
```

**Validation Features:**
- **Overall Metrics:**
  - mAP@0.5 (mean Average Precision at IoU 0.5)
  - mAP@0.5:0.95 (COCO-style mAP)
  - Overall Precision and Recall

- **Per-Class Analysis:**
  - Individual Precision, Recall, F1-score per class
  - Per-class mAP@0.5 and mAP@0.5:0.95
  - Problem class identification (classes with AP < 0.5)

- **Visualizations:**
  - Per-class Average Precision bar chart
  - Precision-Recall comparison chart
  - Confusion matrix (generated by YOLO)
  - Sample prediction visualizations

- **Exports:**
  - Metrics saved to JSON format
  - All visualizations saved as PNG (300 DPI)

**Output Structure:**
```
validation_results/
├── predictions/          # Prediction details
├── visualizations/       # Charts and graphs
│   ├── per_class_ap.png
│   └── precision_recall.png
└── metrics/              # JSON metric exports
```

Results are saved to `validation_results/`

### Testing/Inference

Run inference on test images with YOLO format output:

```bash
python test.py
```

**Inference Features:**
- **Batch Processing:**
  - Processes all images in test/images/ directory
  - Supports multiple formats: .jpg, .jpeg, .png
  - Progress tracking with tqdm
  - Statistics: total detections, images with/without detections

- **Output Formats:**
  1. **YOLO Format Predictions** (`txt_predictions/`):
     - One .txt file per image
     - Format: `class_id x_center y_center width height confidence`
     - Normalized coordinates [0-1]
     - Ready for hackathon/competition submission
  
  2. **Visualizations** (`visualizations/`):
     - Annotated images with bounding boxes
     - Class labels and confidence scores
     - Generated for all images (even without detections)

- **Configuration:**
  - Confidence threshold: 0.25
  - NMS IoU threshold: 0.45
  - Max detections per image: 300
  - Image size: 640x640

**Output Structure:**
```
test_predictions/
├── txt_predictions/
│   ├── 000001.txt
│   ├── 000002.txt
│   ├── ...
│   └── 002895.txt
└── visualizations/
    ├── 000001.jpg
    ├── 000002.jpg
    └── ...
```

**Prediction Format Example** (000001.txt):
```
2 0.512345 0.634567 0.123456 0.234567 0.95432
6 0.234567 0.456789 0.045678 0.087654 0.87234
```
Each line: `class_id x_center y_center width height confidence`

## ⚙️ Configuration

### Dataset Configuration (`military_dataset.yaml`)

```yaml
path: /home/mmmut/Documents/military_object_dataset
train: train/images
val: val/images
test: test/images

nc: 12  # Number of classes
names:
  0: camouflage_soldier
  1: weapon
  2: military_tank
  3: military_truck
  4: military_vehicle
  5: civilian
  6: soldier
  7: civilian_vehicle
  8: military_artillery
  9: trench
  10: military_aircraft
  11: military_warship
```

**Note:** Update the `path` in `military_dataset.yaml` to match your local dataset location.

### Training Configuration (`train.py`)

Key parameters in the `CONFIG` dictionary:

```python
CONFIG = {
    'model': 'yolov8l.pt',     # YOLOv8 Large
    'epochs': 35,              # Training epochs
    'patience': 5,             # Early stopping patience
    'imgsz': 640,              # Image size
    'batch': 40,               # Batch size (for RTX A5000)
    'cache': 'disk',           # Disk cache
    'device': '0',             # GPU device
    'workers': 16,             # Data loading threads
    'optimizer': 'AdamW',      # Optimizer
    'lr0': 0.0005,             # Initial learning rate
    'dropout': 0.15,           # Dropout rate
    'label_smoothing': 0.1,    # Label smoothing
    # ... augmentation parameters
}
```

### Validation Configuration (`validate.py`)

```python
CONFIG = {
    'imgsz': 640,
    'batch': 32,
    'conf': 0.25,      # Confidence threshold
    'iou': 0.45,       # NMS IoU threshold
    'device': '0',
    'workers': 8,
}
```

### Inference Configuration (`test.py`)

Adjust detection thresholds:

```python
CONFIG = {
    'imgsz': 640,
    'conf': 0.25,      # Confidence threshold (0.0-1.0)
    'iou': 0.45,       # NMS IoU threshold
    'max_det': 300,    # Maximum detections per image
    'device': '0',     # GPU device
}
```

**Tuning Tips:**
- Lower `conf` (e.g., 0.15): More detections, more false positives
- Higher `conf` (e.g., 0.35): Fewer detections, higher precision
- Adjust based on validation results

## 📈 Results

### Training Outputs

Training generates the following artifacts in `runs/detect/output/train/`:

1. **Model Checkpoints:**
   - `weights/best.pt` - Best model by validation mAP
   - `weights/last.pt` - Latest checkpoint (for resuming training)

2. **Training History:**
   - `results.csv` - Epoch-by-epoch metrics (loss, mAP, precision, recall)

3. **Visualizations:**
   - Training/validation loss curves (box, cls, dfl)
   - mAP curves over epochs
   - Precision-recall curves
   - Sample predictions on validation set

4. **Training Console Output:**
   - Dataset analysis (class distribution, imbalance ratio)
   - Real-time epoch metrics
   - GPU utilization and memory usage
   - ETA for training completion

### Validation Results

Validation produces detailed analysis in `validation_results/`:

- **Metrics JSON:** Overall and per-class performance metrics
- **Visualizations:**
  - Per-class Average Precision bar chart
  - Precision-Recall comparison chart
  - Confusion matrix
- **Console Output:**
  - Overall mAP@0.5, mAP@0.5:0.95, Precision, Recall
  - Per-class performance table
  - Problem classes identification (AP < 0.5)

### Test Predictions

Test inference generates submission-ready outputs in `test_predictions/`:

- **YOLO Format Files:** One .txt per image with normalized detections
- **Visualizations:** Annotated images showing all detections
- **Statistics:** Total detections, detection distribution

All results are automatically saved during training, validation, and testing.
