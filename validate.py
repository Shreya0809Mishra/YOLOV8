import os
import yaml
import json
from pathlib import Path
from ultralytics import YOLO
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================================
# VALIDATION CONFIGURATION
# ============================================================================

# Paths
DATASET_PATH = '.'
OUTPUT_PATH = './validation_results'
WEIGHTS_PATH = '/home/demo8/Devdutt/military-assets-dataset/output/train/weights/best.pt'  # Best model from training

# Create output directories
os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(f'{OUTPUT_PATH}/predictions', exist_ok=True)
os.makedirs(f'{OUTPUT_PATH}/visualizations', exist_ok=True)
os.makedirs(f'{OUTPUT_PATH}/metrics', exist_ok=True)

# Validation Configuration
CONFIG = {
    'imgsz': 640,
    'batch': 32,
    'conf': 0.25,  # Confidence threshold
    'iou': 0.45,   # NMS IoU threshold
    'device': '0',
    'workers': 8,
    'verbose': True,
}

# ============================================================================
# DATASET LOADER
# ============================================================================

def load_dataset_config():
    """Load dataset configuration"""
    yaml_path = Path('military_object_dataset/military_dataset.yaml')
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {yaml_path}")
    
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    print(f"✓ Loaded dataset config: {yaml_path}")
    
    # Convert names dict to list if needed
    if isinstance(data['names'], dict):
        class_names = [data['names'][i] for i in range(len(data['names']))]
        data['nc'] = len(class_names)
    else:
        class_names = data['names']
        data['nc'] = len(class_names)
    
    print(f"  Classes: {data['nc']}")
    print(f"  Names: {', '.join(class_names)}")
    
    return data

# ============================================================================
# VALIDATION METRICS
# ============================================================================

def run_validation(model, data_yaml, split='val'):
    """Run comprehensive validation on specified split"""
    print(f"\n{'='*60}")
    print(f"RUNNING VALIDATION ON {split.upper()} SET")
    print(f"{'='*60}")
    
    # Run validation
    metrics = model.val(
        data=data_yaml,
        split=split,
        imgsz=CONFIG['imgsz'],
        batch=CONFIG['batch'],
        conf=CONFIG['conf'],
        iou=CONFIG['iou'],
        device=CONFIG['device'],
        workers=CONFIG['workers'],
        verbose=CONFIG['verbose'],
    )
    
    return metrics

# ============================================================================
# DETAILED METRICS ANALYSIS
# ============================================================================

def analyze_metrics(metrics, dataset_config):
    """Analyze and display detailed metrics"""
    print(f"\n{'='*60}")
    print("VALIDATION METRICS SUMMARY")
    print(f"{'='*60}")
    
    # Overall metrics
    print(f"\n📊 Overall Performance:")
    print(f"  mAP@0.5:     {metrics.box.map50:.4f}")
    print(f"  mAP@0.5-0.95: {metrics.box.map:.4f}")
    print(f"  Precision:   {metrics.box.mp:.4f}")
    print(f"  Recall:      {metrics.box.mr:.4f}")
    
    # Per-class metrics
    print(f"\n📈 Per-Class Performance:")
    print(f"  {'Class':<25} {'Precision':>10} {'Recall':>10} {'mAP@0.5':>10} {'mAP@0.5-0.95':>10}")
    print(f"  {'-'*70}")
    
    # Convert names dict to list if needed
    names_data = dataset_config['names']
    if isinstance(names_data, dict):
        class_names = [names_data[i] for i in range(len(names_data))]
    else:
        class_names = names_data
    
    for i, name in enumerate(class_names):
        if i < len(metrics.box.p):
            p = metrics.box.p[i] if hasattr(metrics.box.p[i], '__float__') else 0.0
            r = metrics.box.r[i] if hasattr(metrics.box.r[i], '__float__') else 0.0
            ap50 = metrics.box.ap50[i] if hasattr(metrics.box.ap50[i], '__float__') else 0.0
            ap = metrics.box.ap[i] if hasattr(metrics.box.ap[i], '__float__') else 0.0
            
            print(f"  {name:<25} {p:>10.4f} {r:>10.4f} {ap50:>10.4f} {ap:>10.4f}")
    
    # Identify problem classes
    print(f"\n⚠️  Classes Needing Attention:")
    problem_threshold = 0.5
    for i, name in enumerate(class_names):
        if i < len(metrics.box.ap50):
            ap50 = metrics.box.ap50[i] if hasattr(metrics.box.ap50[i], '__float__') else 0.0
            if ap50 < problem_threshold:
                print(f"  • {name}: mAP@0.5 = {ap50:.4f} (< {problem_threshold})")
    
    return metrics

# ============================================================================
# CREATE VISUALIZATIONS
# ============================================================================

def create_visualizations(metrics, dataset_config):
    """Create per-class AP and Precision-Recall visualizations"""
    print(f"\n{'='*60}")
    print("CREATING VISUALIZATIONS")
    print(f"{'='*60}")
    
    # Convert names dict to list if needed
    names_data = dataset_config['names']
    if isinstance(names_data, dict):
        class_names = [names_data[i] for i in range(len(names_data))]
    else:
        class_names = names_data
    
    # 1. Per-class AP bar chart
    fig, ax = plt.subplots(figsize=(12, 8))
    
    classes = list(class_names)
    ap50_values = []
    ap_values = []
    
    for i in range(len(class_names)):
        if i < len(metrics.box.ap50):
            ap50 = float(metrics.box.ap50[i]) if hasattr(metrics.box.ap50[i], '__float__') else 0.0
            ap = float(metrics.box.ap[i]) if hasattr(metrics.box.ap[i], '__float__') else 0.0
            ap50_values.append(ap50)
            ap_values.append(ap)
        else:
            ap50_values.append(0.0)
            ap_values.append(0.0)
    
    x = np.arange(len(classes))
    width = 0.35
    
    ax.bar(x - width/2, ap50_values, width, label='mAP@0.5', alpha=0.8)
    ax.bar(x + width/2, ap_values, width, label='mAP@0.5-0.95', alpha=0.8)
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Average Precision', fontsize=12)
    ax.set_title('Per-Class Average Precision Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_PATH}/visualizations/per_class_ap.png', dpi=300)
    print(f"✓ Saved: per_class_ap.png")
    plt.close()
    
    # 2. Precision-Recall chart
    fig, ax = plt.subplots(figsize=(12, 8))
    
    precision_values = []
    recall_values = []
    
    for i in range(len(class_names)):
        if i < len(metrics.box.p):
            p = float(metrics.box.p[i]) if hasattr(metrics.box.p[i], '__float__') else 0.0
            r = float(metrics.box.r[i]) if hasattr(metrics.box.r[i], '__float__') else 0.0
            precision_values.append(p)
            recall_values.append(r)
        else:
            precision_values.append(0.0)
            recall_values.append(0.0)
    
    colors = plt.cm.tab20(np.linspace(0, 1, len(classes)))
    
    for i, (p, r, name) in enumerate(zip(precision_values, recall_values, classes)):
        ax.scatter(r, p, s=200, alpha=0.6, c=[colors[i]], label=name, edgecolors='black')
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall by Class', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_PATH}/visualizations/precision_recall_scatter.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: precision_recall_scatter.png")
    plt.close()

# ============================================================================
# EXPORT METRICS TO JSON
# ============================================================================

def export_metrics_json(metrics, dataset_config):
    """Export all metrics to JSON for further analysis"""
    print(f"\n💾 Exporting metrics to JSON...")
    
    # Convert names dict to list if needed
    names_data = dataset_config['names']
    if isinstance(names_data, dict):
        class_names = [names_data[i] for i in range(len(names_data))]
    else:
        class_names = names_data
    
    metrics_dict = {
        'timestamp': datetime.now().isoformat(),
        'overall': {
            'mAP@0.5': float(metrics.box.map50),
            'mAP@0.5-0.95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
        },
        'per_class': {}
    }
    
    for i, name in enumerate(class_names):
        if i < len(metrics.box.p):
            metrics_dict['per_class'][name] = {
                'precision': float(metrics.box.p[i]) if hasattr(metrics.box.p[i], '__float__') else 0.0,
                'recall': float(metrics.box.r[i]) if hasattr(metrics.box.r[i], '__float__') else 0.0,
                'mAP@0.5': float(metrics.box.ap50[i]) if hasattr(metrics.box.ap50[i], '__float__') else 0.0,
                'mAP@0.5-0.95': float(metrics.box.ap[i]) if hasattr(metrics.box.ap[i], '__float__') else 0.0,
            }
    
    json_path = f'{OUTPUT_PATH}/metrics/validation_metrics.json'
    with open(json_path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    
    print(f"✓ Metrics exported to: {json_path}")

def main():
    print("=" * 60)
    print("MILITARY OBJECT DETECTION - MODEL VALIDATION")
    print("=" * 60)
    
    # System check
    print(f"\n🖥️  System Info:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Check if model exists
    weights_path = Path(WEIGHTS_PATH)
    if not weights_path.exists():
        print(f"\n❌ Error: Model weights not found at {WEIGHTS_PATH}")
        print(f"   Please train the model first using train.py")
        return
    
    print(f"\n✓ Found model weights: {weights_path}")
    
    # Load model
    print(f"\n📦 Loading model...")
    model = YOLO(weights_path)
    print(f"✓ Model loaded successfully")
    
    # Load dataset config
    dataset_config = load_dataset_config()
    data_yaml = 'military_object_dataset/military_dataset.yaml'
    
    # Run validation on validation set only
    print(f"\n{'='*60}")
    print("VALIDATION SET EVALUATION")
    print(f"{'='*60}")
    val_metrics = run_validation(model, data_yaml, split='val')
    analyze_metrics(val_metrics, dataset_config)
    
    # Create visualizations
    create_visualizations(val_metrics, dataset_config)
    
    # Export metrics
    export_metrics_json(val_metrics, dataset_config)
    
    # Final summary
    print(f"\n{'='*60}")
    print("✅ VALIDATION COMPLETE!")
    print(f"{'='*60}")
    print(f"\n📊 Key Metrics:")
    print(f"  Validation mAP@0.5: {val_metrics.box.map50:.4f}")
    print(f"  Validation mAP@0.5-0.95: {val_metrics.box.map:.4f}")
    
    print(f"\n📁 Output Location: {OUTPUT_PATH}/")
    print(f"  • Metrics: {OUTPUT_PATH}/metrics/")
    print(f"  • Visualizations: {OUTPUT_PATH}/visualizations/")
    print(f"  • YOLO Results: runs/detect/val/")
    
    return val_metrics

if __name__ == '__main__':
    main()
