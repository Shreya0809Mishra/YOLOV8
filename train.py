import os
import yaml
import json
from pathlib import Path
from ultralytics import YOLO
import torch

# ============================================================================
# TRAINING CONFIGURATION FOR MILITARY OBJECT DETECTION
# ============================================================================

# Paths
DATASET_PATH = '.'
OUTPUT_PATH = './output'
WEIGHTS_PATH = f'{OUTPUT_PATH}/weights'

# Create output directories
os.makedirs(WEIGHTS_PATH, exist_ok=True)

# IMPROVED Training Configuration
CONFIG = {
    # Model - Using YOLOv8l for much better accuracy
    'model': 'yolov8l.pt',  # 43.7M parameters (9)
    
    # Training duration
    'epochs': 35,  # Optimized for faster convergence
    'patience': 5,  # Increased patience for large model
    
    # Image & Batch - Optimized for RTX A5000 (23.5GB VRAM)
    'imgsz': 640,
    'batch': 40,  # Safe batch size for RTX A5000 with 23.5GB VRAM
    'cache': 'disk',  # Use disk cache instead of RAM to avoid memory issues
    
    # Device settings - GPU ONLY for maximum performance
    'device': '0',  # Force GPU 0
    'workers': 16,  # Increased for better data loading performance
    
    # Optimizer settings - More conservative for better generalization
    'optimizer': 'AdamW',
    'lr0': 0.0005,  # Reduced from 0.001 - more stable for large model
    'lrf': 0.001,    # Lower final LR
    'momentum': 0.937,
    'weight_decay': 0.0005,  # Added weight decay to reduce overfitting
    'cos_lr': True,
    
    # Regularization - Critical for addressing overfitting
    'dropout': 0.15,  # Added dropout (was 0.0)
    'label_smoothing': 0.1,  # Soft labels to prevent overconfidence
    
    # Data Augmentation - Enhanced to improve generalization
    'hsv_h': 0.015,  # Hue augmentation
    'hsv_s': 0.7,    # Saturation augmentation
    'hsv_v': 0.4,    # Value augmentation
    'degrees': 10.0,  # Rotation augmentation (was 0)
    'translate': 0.1, # Translation augmentation
    'scale': 0.5,     # Scale augmentation
    'shear': 0.0,     # No shear
    'perspective': 0.0001,  # Perspective augmentation
    'flipud': 0.0,    # No vertical flip (military objects have orientation)
    'fliplr': 0.5,    # Horizontal flip
    'mosaic': 1.0,    # Mosaic augmentation
    'mixup': 0.15,    # Added mixup for better generalization
    'copy_paste': 0.1, # Copy-paste augmentation for rare classes
    'close_mosaic': 15,  # Disable mosaic in last epochs
    
    # Loss & IoU
    'box': 7.5,       # Box loss gain
    'cls': 0.5,       # Classification loss gain (reduced due to imbalance)
    'dfl': 1.5,       # DFL loss gain
    'iou': 0.7,       # IoU threshold
    
    # Validation & Checkpointing
    'val': False,  # Disable validation during training for faster epochs
    'save': True,
    'save_period': 10,  # Save every 10 epochs (reduces overhead)
    'plots': True,
    'exist_ok': True,
    
    # Other
    'pretrained': True,
    'amp': True,      # Mixed precision training
    'fraction': 1.0,  # Use all data
    'seed': 42,
    'verbose': True,
    'project': OUTPUT_PATH,
    'name': 'train',
}

# ============================================================================
# DATASET ANALYSIS & CORRECTION
# ============================================================================

def analyze_dataset():
    """Analyze dataset for issues and class imbalance"""
    print("\n" + "=" * 60)
    print("DATASET ANALYSIS")
    print("=" * 60)
    
    from collections import Counter
    
    class_counts = Counter()
    total_objects = 0
    empty_labels = 0
    
    label_dir = Path('military_object_dataset/train/labels')
    for label_file in label_dir.glob('*.txt'):
        lines = label_file.read_text().strip().split('\n')
        if not lines or lines == ['']:
            empty_labels += 1
            continue
        for line in lines:
            if line.strip():
                cls = int(line.split()[0])
                class_counts[cls] += 1
                total_objects += 1
    
    print(f"\nTraining Set Statistics:")
    print(f"  Total labeled images: {len(list(label_dir.glob('*.txt')))}")
    print(f"  Empty labels: {empty_labels}")
    print(f"  Total objects: {total_objects}")
    non_empty_images = len(list(label_dir.glob('*.txt'))) - empty_labels
    if non_empty_images > 0:
        print(f"  Avg objects per image: {total_objects/non_empty_images:.2f}")
    else:
        print(f"  Avg objects per image: 0")
    
    # Load class names
    yaml_path = Path('military_object_dataset/military_dataset.yaml')
    if not yaml_path.exists():
        yaml_path = Path('military_dataset.yaml')
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
        class_names = data['names']
    
    print(f"\nClass Distribution (Most to Least Common):")
    for cls, count in class_counts.most_common():
        pct = count / total_objects * 100
        name = class_names[cls]
        warning = " ⚠️ RARE CLASS" if pct < 1.0 else ""
        print(f"  {cls:2d}. {name:25s}: {count:5d} ({pct:5.1f}%){warning}")
    
    # Class imbalance issues
    imbalance_ratio = max(class_counts.values()) / min(class_counts.values())
    print(f"\n⚠️  Class Imbalance Ratio: {imbalance_ratio:.1f}:1")
    print(f"    (Highest: {max(class_counts.values())} | Lowest: {min(class_counts.values())})")
    
    if imbalance_ratio > 100:
        print(f"    SEVERE IMBALANCE - Consider class weights or oversampling")
    
    return class_counts

# ============================================================================
# MAIN TRAINING
# ============================================================================

def main():
    print("=" * 60)
    print("IMPROVED MILITARY OBJECT DETECTION TRAINING")
    print("=" * 60)
    
    # System check
    print(f"\n🖥️  System Info:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU Memory: {gpu_memory_gb:.1f} GB")
    else:
        raise RuntimeError("⚠️  CUDA not available! This training requires GPU.")
    
    print(f"  Device: GPU 0 (Optimized for 23GB VRAM)")
    
    # Analyze dataset
    class_counts = analyze_dataset()
    
    # Use existing dataset config
    data_yaml = 'military_object_dataset/military_dataset.yaml'
    print(f"✓ Using existing dataset config: {data_yaml}")
    
    # Check for existing checkpoint to resume
    checkpoint_path = Path('./runs/detect/output/train/weights/last.pt')
    resume_training = checkpoint_path.exists()
    
    if resume_training:
        print(f"\n🔄 Resuming training from checkpoint: {checkpoint_path}")
        model = YOLO(checkpoint_path)
        CONFIG['resume'] = True
        # When resuming, YOLO will automatically append to existing results.csv
        # rather than creating a new file, preserving all previous epoch data
        print(f"   📊 Results will continue appending to: {OUTPUT_PATH}/train/results.csv")
    else:
        print(f"\n📦 Starting fresh training with model: {CONFIG['model']}")
        model = YOLO(CONFIG['model'])
        CONFIG['resume'] = False
    
    # Model info
    if not resume_training:
        print(f"   Model type: YOLOv8-Large")
        print(f"   Parameters: ~43.7M")
        print(f"   Expected improvement: +10-15% mAP vs nano model")
    else:
        print(f"   Resuming from previous checkpoint")
        print(f"   All training state will be restored")
    
    # Training configuration summary
    print(f"\n⚙️  Training Configuration:")
    print(f"  Resume: {'Yes' if resume_training else 'No'}")
    print(f"  Epochs: {CONFIG['epochs']} (patience: {CONFIG['patience']})")
    print(f"  Batch size: {CONFIG['batch']} (optimized for RTX A5000 23.5GB VRAM)")
    print(f"  Image size: {CONFIG['imgsz']}")
    print(f"  Learning rate: {CONFIG['lr0']} → {CONFIG['lrf']}")
    print(f"  Dropout: {CONFIG['dropout']}")
    print(f"  Label smoothing: {CONFIG['label_smoothing']}")
    print(f"  Weight decay: {CONFIG['weight_decay']}")
    print(f"  Workers: {CONFIG['workers']}")
    print(f"  Augmentations: mosaic, mixup, copy-paste, HSV, geometric")
    
    # Start training
    print(f"\n🏋️  Starting training...")
    print("=" * 60)
    
    results = model.train(
        data=data_yaml,
        **CONFIG
    )
    
    # Training complete
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"💾 Model weights: {OUTPUT_PATH}/train/weights/best.pt")
    print(f"📊 Training plots: {OUTPUT_PATH}/train/")
    
    return results

if __name__ == '__main__':
    main()