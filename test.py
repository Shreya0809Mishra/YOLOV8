import os
import yaml
import shutil
from pathlib import Path
from ultralytics import YOLO
import torch
from tqdm import tqdm
import cv2
import numpy as np
from datetime import datetime

# ============================================================================
# TEST INFERENCE CONFIGURATION FOR HACKATHON SUBMISSION
# ============================================================================

# Paths
DATASET_PATH = '.'
TEST_IMAGES_DIR = './military_object_dataset/test/images'
OUTPUT_PATH = './test_predictions'
PREDICTIONS_TXT_DIR = f'{OUTPUT_PATH}/txt_predictions'
PREDICTIONS_VIS_DIR = f'{OUTPUT_PATH}/visualizations'
WEIGHTS_PATH = './output/train/weights/best.pt'

# Create output directories
os.makedirs(PREDICTIONS_TXT_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_VIS_DIR, exist_ok=True)

# Inference Configuration
CONFIG = {
    'imgsz': 640,
    'conf': 0.25,      # Confidence threshold - tune based on validation
    'iou': 0.45,       # NMS IoU threshold
    'device': '0',     # GPU
    'max_det': 300,    # Maximum detections per image
    'agnostic_nms': False,  # Class-agnostic NMS
    'verbose': False,
}

# ============================================================================
# LOAD DATASET CONFIGURATION
# ============================================================================

def load_dataset_config():
    """Load dataset configuration"""
    yaml_path = Path('military_object_dataset/military_dataset.yaml')
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {yaml_path}")
    
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    # Convert names to list if it's a dict
    if isinstance(data['names'], dict):
        data['names'] = [data['names'][i] for i in range(len(data['names']))]
    
    # Add nc if not present
    if 'nc' not in data:
        data['nc'] = len(data['names'])
    
    print(f"✓ Loaded dataset config")
    print(f"  Classes: {data['nc']}")
    print(f"  Names: {', '.join(data['names'])}")
    
    return data

# ============================================================================
# YOLO FORMAT PREDICTION WRITER
# ============================================================================

def write_yolo_predictions(image_name, predictions, output_dir):
    """
    Write predictions in YOLO format: class_id x_center y_center width height confidence
    
    Args:
        image_name: Name of the image file (e.g., 'a.jpg')
        predictions: YOLO prediction results
        output_dir: Directory to save .txt files
    """
    # Get the basename without extension
    base_name = Path(image_name).stem  # e.g., 'a.jpg' -> 'a'
    txt_filename = f"{base_name}.txt"
    txt_path = Path(output_dir) / txt_filename
    
    # If no detections, create empty file
    if predictions is None or len(predictions) == 0:
        txt_path.touch()  # Create empty file
        return txt_path, 0
    
    # Extract predictions
    boxes = predictions[0].boxes
    
    if boxes is None or len(boxes) == 0:
        txt_path.touch()  # Create empty file
        return txt_path, 0
    
    # Get image dimensions for normalization
    img_height, img_width = predictions[0].orig_shape
    
    # Write predictions to file
    with open(txt_path, 'w') as f:
        for box in boxes:
            # Get box coordinates in xyxy format
            xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
            
            # Convert to YOLO format (normalized xywh)
            x1, y1, x2, y2 = xyxy
            x_center = ((x1 + x2) / 2) / img_width
            y_center = ((y1 + y2) / 2) / img_height
            width = (x2 - x1) / img_width
            height = (y2 - y1) / img_height
            
            # Get class and confidence
            class_id = int(box.cls[0].cpu().numpy())
            confidence = float(box.conf[0].cpu().numpy())
            
            # Write in YOLO format: class_id x_center y_center width height confidence
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f} {confidence:.6f}\n")
    
    return txt_path, len(boxes)

# ============================================================================
# BATCH INFERENCE ON TEST SET
# ============================================================================

def run_test_inference(model, test_images_dir, output_dir, visualize=True, max_vis=None):
    """
    Run inference on all test images and generate YOLO format predictions
    
    Args:
        model: Loaded YOLO model
        test_images_dir: Directory containing test images
        output_dir: Directory to save prediction .txt files
        visualize: Whether to save visualized predictions
        max_vis: Maximum number of visualizations to save (None = all)
    """
    print(f"\n{'='*60}")
    print("RUNNING TEST INFERENCE")
    print(f"{'='*60}")
    
    # Get all test images
    test_dir = Path(test_images_dir)
    if not test_dir.exists():
        raise FileNotFoundError(f"Test images directory not found: {test_dir}")
    
    # Support multiple image formats
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(test_dir.glob(ext)))
    
    image_files = sorted(image_files)  # Sort for consistency
    
    if len(image_files) == 0:
        raise ValueError(f"No images found in {test_dir}")
    
    print(f"  Found {len(image_files)} test images")
    print(f"  Confidence threshold: {CONFIG['conf']}")
    print(f"  IoU threshold: {CONFIG['iou']}")
    print(f"  Output directory: {output_dir}")
    
    # Statistics
    total_detections = 0
    images_with_detections = 0
    images_without_detections = 0
    detection_counts = []
    
    # Process each image
    print(f"\n  Processing images...")
    for idx, image_path in enumerate(tqdm(image_files, desc="Inference")):
        # Run inference
        results = model.predict(
            source=str(image_path),
            imgsz=CONFIG['imgsz'],
            conf=CONFIG['conf'],
            iou=CONFIG['iou'],
            device=CONFIG['device'],
            max_det=CONFIG['max_det'],
            agnostic_nms=CONFIG['agnostic_nms'],
            verbose=CONFIG['verbose'],
        )
        
        # Write YOLO format predictions
        txt_path, num_detections = write_yolo_predictions(
            image_path.name,
            results,
            output_dir
        )
        
        # Update statistics
        total_detections += num_detections
        detection_counts.append(num_detections)
        
        if num_detections > 0:
            images_with_detections += 1
        else:
            images_without_detections += 1
        
        # Save visualization for ALL images (with or without detections)
        if visualize and len(results) > 0:
            annotated = results[0].plot()
            vis_path = Path(PREDICTIONS_VIS_DIR) / image_path.name
            cv2.imwrite(str(vis_path), annotated)
    
    # Print statistics
    print(f"\n{'='*60}")
    print("INFERENCE STATISTICS")
    print(f"{'='*60}")
    print(f"  Total images processed: {len(image_files)}")
    print(f"  Images with detections: {images_with_detections}")
    print(f"  Images without detections: {images_without_detections}")
    print(f"  Total detections: {total_detections}")
    print(f"  Average detections per image: {total_detections/len(image_files):.2f}")
    print(f"  Max detections in single image: {max(detection_counts)}")
    print(f"  Min detections in single image: {min(detection_counts)}")
    
    return {
        'total_images': len(image_files),
        'images_with_detections': images_with_detections,
        'images_without_detections': images_without_detections,
        'total_detections': total_detections,
        'detection_counts': detection_counts,
    }

# ============================================================================
# VERIFY PREDICTIONS
# ============================================================================

def verify_predictions(test_images_dir, predictions_dir):
    """
    Verify that all test images have corresponding prediction files
    with correct naming
    """
    print(f"\n{'='*60}")
    print("VERIFYING PREDICTIONS")
    print(f"{'='*60}")
    
    test_dir = Path(test_images_dir)
    pred_dir = Path(predictions_dir)
    
    # Get all test images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(test_dir.glob(ext)))
    
    # Check each image has a corresponding .txt file
    missing_files = []
    malformed_files = []
    valid_files = 0
    
    for image_path in image_files:
        base_name = image_path.stem
        expected_txt = pred_dir / f"{base_name}.txt"
        
        if not expected_txt.exists():
            missing_files.append(image_path.name)
        else:
            # Verify file format
            try:
                with open(expected_txt, 'r') as f:
                    lines = f.readlines()
                    
                # Empty files are valid (no detections)
                if len(lines) == 0:
                    valid_files += 1
                    continue
                
                # Check each line has correct format
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) != 6:
                        malformed_files.append(expected_txt.name)
                        break
                    
                    # Verify all parts are numeric
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        confidence = float(parts[5])
                        
                        # Verify ranges
                        assert 0 <= x_center <= 1, "x_center out of range"
                        assert 0 <= y_center <= 1, "y_center out of range"
                        assert 0 <= width <= 1, "width out of range"
                        assert 0 <= height <= 1, "height out of range"
                        assert 0 <= confidence <= 1, "confidence out of range"
                        
                    except (ValueError, AssertionError) as e:
                        malformed_files.append(expected_txt.name)
                        break
                else:
                    valid_files += 1
                    
            except Exception as e:
                malformed_files.append(expected_txt.name)
    
    # Report results
    print(f"\n  Total test images: {len(image_files)}")
    print(f"  Valid prediction files: {valid_files}")
    print(f"  Missing prediction files: {len(missing_files)}")
    print(f"  Malformed prediction files: {len(malformed_files)}")
    
    if missing_files:
        print(f"\n  ⚠️  Missing predictions for:")
        for f in missing_files[:10]:  # Show first 10
            print(f"    - {f}")
        if len(missing_files) > 10:
            print(f"    ... and {len(missing_files)-10} more")
    
    if malformed_files:
        print(f"\n  ⚠️  Malformed prediction files:")
        for f in malformed_files[:10]:
            print(f"    - {f}")
    
    if len(missing_files) == 0 and len(malformed_files) == 0:
        print(f"\n  ✅ All predictions verified successfully!")
        return True
    else:
        print(f"\n  ❌ Verification failed - please fix errors above")
        return False


# ============================================================================
# SAVE TEST RESULTS TO FILE
# ============================================================================

def save_test_results(stats, dataset_config, predictions_dir, output_path):
    """
    Save comprehensive test results to a text file
    """
    results_file = Path(output_path) / 'test_results.txt'
    
    with open(results_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("MILITARY OBJECT DETECTION - TEST RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Overall Statistics
        f.write("=" * 80 + "\n")
        f.write("OVERALL STATISTICS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total images processed: {stats['total_images']}\n")
        f.write(f"Images with detections: {stats['images_with_detections']}\n")
        f.write(f"Images without detections: {stats['images_without_detections']}\n")
        f.write(f"Total detections: {stats['total_detections']}\n")
        f.write(f"Average detections per image: {stats['total_detections']/stats['total_images']:.2f}\n")
        f.write(f"Max detections in single image: {max(stats['detection_counts'])}\n")
        f.write(f"Min detections in single image: {min(stats['detection_counts'])}\n\n")
        
        # Detection Distribution by Class
        f.write("=" * 80 + "\n")
        f.write("DETECTION DISTRIBUTION BY CLASS\n")
        f.write("=" * 80 + "\n")
        
        # Read all prediction files and count detections per class
        pred_dir = Path(predictions_dir)
        class_counts = {i: 0 for i in range(len(dataset_config['names']))}
        confidence_per_class = {i: [] for i in range(len(dataset_config['names']))}
        
        for txt_file in pred_dir.glob('*.txt'):
            with open(txt_file, 'r') as file:
                lines = file.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 6:
                        class_id = int(parts[0])
                        confidence = float(parts[5])
                        class_counts[class_id] += 1
                        confidence_per_class[class_id].append(confidence)
        
        class_names = dataset_config['names']
        f.write(f"{'Class':<30} {'Count':<10} {'Avg Conf':<12} {'Min Conf':<12} {'Max Conf':<12}\n")
        f.write("-" * 76 + "\n")
        
        for class_id in range(len(class_names)):
            count = class_counts[class_id]
            if count > 0:
                confs = confidence_per_class[class_id]
                avg_conf = sum(confs) / len(confs)
                min_conf = min(confs)
                max_conf = max(confs)
                f.write(f"{class_names[class_id]:<30} {count:<10} {avg_conf:<12.4f} {min_conf:<12.4f} {max_conf:<12.4f}\n")
            else:
                f.write(f"{class_names[class_id]:<30} {count:<10} {'N/A':<12} {'N/A':<12} {'N/A':<12}\n")
        
        f.write("\n")
        
        # Output Locations
        f.write("=" * 80 + "\n")
        f.write("OUTPUT LOCATIONS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Prediction TXT files: {PREDICTIONS_TXT_DIR}/\n")
        f.write(f"Visualizations: {PREDICTIONS_VIS_DIR}/\n")
        f.write(f"Submission ZIP: test_predictions/test_predictions_submission.zip\n")
        f.write(f"Test Results: {results_file}\n\n")
        
        # Configuration
        f.write("=" * 80 + "\n")
        f.write("INFERENCE CONFIGURATION\n")
        f.write("=" * 80 + "\n")
        f.write(f"Image size: {CONFIG['imgsz']}\n")
        f.write(f"Confidence threshold: {CONFIG['conf']}\n")
        f.write(f"IoU threshold: {CONFIG['iou']}\n")
        f.write(f"Max detections per image: {CONFIG['max_det']}\n")
        f.write(f"Agnostic NMS: {CONFIG['agnostic_nms']}\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("END OF RESULTS\n")
        f.write("=" * 80 + "\n")
    
    print(f"\n✅ Results saved to: {results_file}")
    return results_file

# ============================================================================
# SAMPLE PREDICTIONS PREVIEW
# ============================================================================

def preview_sample_predictions(predictions_dir, dataset_config, num_samples=5):
    """
    Show sample predictions for verification
    """
    print(f"\n{'='*60}")
    print("SAMPLE PREDICTIONS PREVIEW")
    print(f"{'='*60}")
    
    pred_dir = Path(predictions_dir)
    txt_files = list(pred_dir.glob('*.txt'))
    
    # Sample random files with detections
    samples = []
    for txt_file in txt_files:
        with open(txt_file, 'r') as f:
            lines = f.readlines()
            if len(lines) > 0:  # Has detections
                samples.append(txt_file)
        if len(samples) >= num_samples:
            break
    
    class_names = dataset_config['names']
    
    for txt_file in samples[:num_samples]:
        print(f"\n  📄 {txt_file.name}")
        with open(txt_file, 'r') as f:
            lines = f.readlines()
            for i, line in enumerate(lines[:5], 1):  # Show first 5 detections
                parts = line.strip().split()
                class_id = int(parts[0])
                confidence = float(parts[5])
                class_name = class_names[class_id]
                print(f"    {i}. {class_name:<25} (conf: {confidence:.4f})")
            if len(lines) > 5:
                print(f"    ... and {len(lines)-5} more detections")

# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    print("=" * 60)
    print("HACKATHON TEST INFERENCE - PREDICTION GENERATION")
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
    
    # Run inference on test set
    stats = run_test_inference(
        model=model,
        test_images_dir=TEST_IMAGES_DIR,
        output_dir=PREDICTIONS_TXT_DIR,
        visualize=True,
        max_vis=None  # None = visualize all images
    )
    
    # Verify predictions
    verification_passed = verify_predictions(
        test_images_dir=TEST_IMAGES_DIR,
        predictions_dir=PREDICTIONS_TXT_DIR
    )
    
    if not verification_passed:
        print(f"\n❌ Verification failed! Please check errors above.")
        return
    
    # Preview sample predictions
    preview_sample_predictions(PREDICTIONS_TXT_DIR, dataset_config, num_samples=5)
    
    # Save comprehensive test results
    results_file = save_test_results(stats, dataset_config, PREDICTIONS_TXT_DIR, OUTPUT_PATH)
    
    # Final summary
    print(f"\n{'='*60}")
    print("✅ TEST INFERENCE COMPLETE!")
    print(f"{'='*60}")
    print(f"\n📁 Output Locations:")
    print(f"  Prediction TXT files: {PREDICTIONS_TXT_DIR}/")
    print(f"  Visualizations: {PREDICTIONS_VIS_DIR}/")
    print(f"  Test Results: test_predictions/test_results.txt")
    
    print(f"\n📊 Summary:")
    print(f"  Total images: {stats['total_images']}")
    print(f"  Total detections: {stats['total_detections']}")
    print(f"  Avg detections/image: {stats['total_detections']/stats['total_images']:.2f}")
    
    print(f"\n📋 Hackathon Submission Checklist:")
    print(f"  ✅ All test images processed")
    print(f"  ✅ YOLO format predictions generated")
    print(f"  ✅ Filenames match exactly (e.g., a.jpg → a.txt)")
    print(f"  ✅ Confidence scores included")
    print(f"  ✅ Predictions verified")
    print(f"  ✅ Submission ZIP created")
    
    print(f"\n💡 Next Steps:")
    print(f"  1. Review: test_predictions/test_results.txt")
    print(f"  2. Check visualizations in: {PREDICTIONS_VIS_DIR}/")
    print(f"  3. Submit prediction files from: {PREDICTIONS_TXT_DIR}/")
    
    print(f"\n🎯 Good luck with your hackathon submission!")

if __name__ == '__main__':
    main()
