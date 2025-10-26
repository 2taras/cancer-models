#!/usr/bin/env python3
import os
import shutil
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def find_matching_pairs():
    logger.info("Finding matching image-label pairs...")
    
    if not os.path.exists('images') or not os.path.exists('labels'):
        logger.error("images/ or labels/ folder not found!")
        return []
    
    image_files = set()
    for img_file in os.listdir('images'):
        if img_file.endswith(('.jpg', '.png', '.jpeg')):
            base_name = img_file.rsplit('.', 1)[0]
            image_files.add(base_name)
    
    label_files = set()
    for label_file in os.listdir('labels'):
        if label_file.endswith('.txt'):
            base_name = label_file.rsplit('.', 1)[0]
            label_files.add(base_name)
    
    matching_pairs = image_files.intersection(label_files)
    
    logger.info(f"Found {len(image_files)} images")
    logger.info(f"Found {len(label_files)} labels")
    logger.info(f"Found {len(matching_pairs)} matching pairs")
    
    if len(matching_pairs) == 0:
        logger.warning("No matching image-label pairs found!")
        return []
    
    pairs = []
    for base_name in matching_pairs:
        img_file = None
        for ext in ['.jpg', '.jpeg', '.png']:
            if os.path.exists(os.path.join('images', base_name + ext)):
                img_file = base_name + ext
                break
        
        if img_file:
            pairs.append((img_file, base_name + '.txt'))
    
    return pairs

def organize_segmentation_data(pairs, train_ratio=0.8):
    logger.info(f"Organizing segmentation data: {len(pairs)} pairs")
    
    if len(pairs) == 0:
        logger.warning("No pairs to organize for segmentation")
        return
    
    seg_dirs = [
        'segmentation_data/train/images',
        'segmentation_data/train/labels', 
        'segmentation_data/val/images',
        'segmentation_data/val/labels'
    ]
    
    for directory in seg_dirs:
        os.makedirs(directory, exist_ok=True)
    
    train_pairs, val_pairs = train_test_split(pairs, test_size=1-train_ratio, random_state=42)
    
    logger.info(f"Copying {len(train_pairs)} pairs to segmentation train set...")
    for img_file, label_file in train_pairs:
        shutil.copy2(
            os.path.join('images', img_file),
            os.path.join('segmentation_data/train/images', img_file)
        )
        shutil.copy2(
            os.path.join('labels', label_file),
            os.path.join('segmentation_data/train/labels', label_file)
        )
    
    logger.info(f"Copying {len(val_pairs)} pairs to segmentation val set...")
    for img_file, label_file in val_pairs:
        shutil.copy2(
            os.path.join('images', img_file),
            os.path.join('segmentation_data/val/images', img_file)
        )
        shutil.copy2(
            os.path.join('labels', label_file),
            os.path.join('segmentation_data/val/labels', label_file)
        )
    
    logger.info(f"Segmentation data organized: {len(train_pairs)} train, {len(val_pairs)} val")

def organize_classification_data():
    logger.info("Checking classification data...")
    
    categories = ['cancer', 'no_cancer', 'other_illness']
    total_images = 0
    
    for category in categories:
        if os.path.exists(category):
            count = len([f for f in os.listdir(category) if f.endswith(('.jpg', '.png', '.jpeg'))])
            logger.info(f"  {category}: {count} images")
            total_images += count
        else:
            logger.warning(f"  {category}: folder not found")
    
    logger.info(f"Classification data ready: {total_images} total images")

def update_config_for_real_data():
    logger.info("Updating configuration for real data...")
    
    config_updates = """
REAL_DATA_CONFIG = {
    # Segmentation training (YOLO models) - use real labeled data
    'segmentation_train_images': '/home/taras/hdd/taras/models/segmentation_data/train/images',
    'segmentation_train_labels': '/home/taras/hdd/taras/models/segmentation_data/train/labels',
    'segmentation_val_images': '/home/taras/hdd/taras/models/segmentation_data/val/images',
    'segmentation_val_labels': '/home/taras/hdd/taras/models/segmentation_data/val/labels',
    
    # Classification training - use categorized data
    'classification_data_dir': '/home/taras/hdd/taras/models',  # Contains cancer/, no_cancer/, other_illness/
}

for model_name, config in MODEL_CONFIGS.items():
    if model_name in ['model1', 'model2', 'model4']:
        config['train_images'] = REAL_DATA_CONFIG['segmentation_train_images']
        config['train_labels'] = REAL_DATA_CONFIG['segmentation_train_labels']
        config['val_images'] = REAL_DATA_CONFIG['segmentation_val_images']
        config['val_labels'] = REAL_DATA_CONFIG['segmentation_val_labels']
    
    config['data_dir'] = REAL_DATA_CONFIG['classification_data_dir']
"""
    
    with open('config.py', 'a') as f:
        f.write(config_updates)
    
    logger.info("Configuration updated for real data")

def create_yolo_config():
    yolo_config = """# YOLO configuration for tongue segmentation
path: segmentation_data
train: train/images
val: val/images

nc: 1  # number of classes
names: ['tongue']  # class names
"""
    
    with open('yolo_segmentation_config.yaml', 'w') as f:
        f.write(yolo_config)
    
    logger.info("Created yolo_segmentation_config.yaml")

def main():
    logger.info("Organizing real labeled data...")
    
    pairs = find_matching_pairs()
    
    if len(pairs) == 0:
        logger.error("No matching image-label pairs found!")
        logger.info("Make sure you have:")
        logger.info("  - images/ folder with .jpg/.png files")
        logger.info("  - labels/ folder with .txt files")
        logger.info("  - Matching filenames (e.g., image1.jpg + image1.txt)")
        return
    
    organize_segmentation_data(pairs)
    
    organize_classification_data()
    
    update_config_for_real_data()
    
    create_yolo_config()
    
    logger.info("Real data organization completed!")
    logger.info("\nData Summary:")
    logger.info(f"  Segmentation training: {len(pairs)} image-label pairs")
    logger.info("  Classification training: cancer/no_cancer/other_illness folders")
    logger.info("\nReady for training:")
    logger.info("  python verify_config.py")
    logger.info("  python train_all_models.py")

if __name__ == "__main__":
    main()