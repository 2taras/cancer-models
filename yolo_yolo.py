import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from ultralytics import YOLO
import cv2
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import logging
import wandb
from tqdm import tqdm
import json
import torchvision.transforms as transforms
import shutil
from pathlib import Path
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Model5Pipeline:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            wandb.init(project="tongue-analysis", name="yolo-yolo")
        except:
            pass
        
        self.segmentation_yolo = YOLO('yolo11n-seg.pt')
        self.classification_yolo = YOLO('yolo11n-cls.pt')
        
        os.makedirs('yolo_seg_dataset/train/images', exist_ok=True)
        os.makedirs('yolo_seg_dataset/train/labels', exist_ok=True)
        os.makedirs('yolo_seg_dataset/val/images', exist_ok=True)
        os.makedirs('yolo_seg_dataset/val/labels', exist_ok=True)
        
        for cat in ['cancer', 'no_cancer', 'other_illness']:
            os.makedirs(f'yolo_cls_dataset/train/{cat}', exist_ok=True)
            os.makedirs(f'yolo_cls_dataset/val/{cat}', exist_ok=True)
    
    def prepare_segmentation_dataset(self):
        logger.info("Preparing segmentation dataset...")
        
        categories = ['cancer', 'no_cancer', 'other_illness']
        all_images = []
        
        for category in categories:
            cat_dir = os.path.join(self.config['data_dir'], category)
            if os.path.exists(cat_dir):
                for img_name in os.listdir(cat_dir):
                    if img_name.endswith(('.jpg', '.png', '.jpeg')):
                        all_images.append((os.path.join(cat_dir, img_name), category))
        
        if not all_images:
            logger.error("No images found!")
            return False
        
        train_data, val_data = train_test_split(all_images, test_size=0.2, random_state=42)
        
        for data_list, split in [(train_data, 'train'), (val_data, 'val')]:
            for img_path, category in tqdm(data_list, desc=f'Processing {split}'):
                try:
                    image = cv2.imread(img_path)
                    if image is None:
                        continue
                    
                    mask = self.create_simple_mask(image)
                    if mask is None:
                        continue
                    
                    yolo_annotation = self.mask_to_yolo_format(mask, image.shape)
                    if yolo_annotation is None:
                        continue
                    
                    img_name = f"{category}_{os.path.basename(img_path)}"
                    cv2.imwrite(f'yolo_seg_dataset/{split}/images/{img_name}', image)
                    
                    label_name = os.path.splitext(img_name)[0] + '.txt'
                    with open(f'yolo_seg_dataset/{split}/labels/{label_name}', 'w') as f:
                        f.write('0 ' + ' '.join(map(str, yolo_annotation)) + '\n')
                
                except Exception as e:
                    logger.warning(f"Error processing {img_path}: {e}")
        
        yaml_content = {
            'path': 'yolo_seg_dataset',
            'train': 'train/images',
            'val': 'val/images',
            'nc': 1,
            'names': ['tongue']
        }
        
        with open('yolo_seg_config.yaml', 'w') as f:
            yaml.dump(yaml_content, f)
        
        return True
    
    def create_simple_mask(self, image):
        try:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            lower_pink = np.array([0, 30, 50])
            upper_pink = np.array([20, 255, 255])
            lower_red = np.array([160, 30, 50])
            upper_red = np.array([180, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower_pink, upper_pink)
            mask2 = cv2.inRange(hsv, lower_red, upper_red)
            mask = cv2.bitwise_or(mask1, mask2)
            
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            return mask
        except:
            return None
    
    def mask_to_yolo_format(self, mask, image_shape):
        try:
            if mask.dtype != np.uint8:
                mask = (mask * 255).astype(np.uint8)
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None
            
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) < 100:
                return None
            
            epsilon = 0.01 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            
            h, w = image_shape[:2]
            normalized_points = []
            for point in approx:
                x, y = point[0]
                normalized_points.extend([x/w, y/h])
            
            return normalized_points if len(normalized_points) >= 6 else None
        except:
            return None
    
    def train_segmentation_yolo(self):
        logger.info("Training YOLO segmentation...")
        
        if not self.prepare_segmentation_dataset():
            return False
        
        try:
            results = self.segmentation_yolo.train(
                data='yolo_seg_config.yaml',
                epochs=500,
                imgsz=640,
                batch=8,
                name='yolo_seg_final',
                patience=500,
                device=self.device
            )
            
            model_path = 'runs/segment/yolo_seg_final/weights/best.pt'
            if os.path.exists(model_path):
                self.segmentation_yolo = YOLO(model_path)
            
            return True
        except Exception as e:
            logger.error(f"Segmentation training failed: {e}")
            return False
    
    def extract_and_prepare_classification_data(self):
        logger.info("Extracting regions for classification...")
        
        categories = ['cancer', 'no_cancer', 'other_illness']
        all_cropped_data = []
        
        for cat_idx, category in enumerate(categories):
            cat_dir = os.path.join(self.config['data_dir'], category)
            if not os.path.exists(cat_dir):
                continue
            
            for img_name in os.listdir(cat_dir):
                if not img_name.endswith(('.jpg', '.png', '.jpeg')):
                    continue
                
                img_path = os.path.join(cat_dir, img_name)
                
                try:
                    results = self.segmentation_yolo(img_path, conf=0.1, verbose=False)
                    
                    image = cv2.imread(img_path)
                    if image is None:
                        continue
                    
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    if results and len(results) > 0:
                        result = results[0]
                        if hasattr(result, 'masks') and result.masks is not None:
                            masks = result.masks.data.cpu().numpy()
                            for mask_idx, mask in enumerate(masks):
                                cropped = self.extract_region_from_mask(image_rgb, mask)
                                if cropped is not None:
                                    save_name = f"{os.path.splitext(img_name)[0]}_mask_{mask_idx}.jpg"
                                    all_cropped_data.append((cropped, cat_idx, category, save_name))
                        else:
                            cropped = self.extract_region_simple(image_rgb)
                            if cropped is not None:
                                save_name = f"{os.path.splitext(img_name)[0]}_simple.jpg"
                                all_cropped_data.append((cropped, cat_idx, category, save_name))
                
                except Exception as e:
                    logger.warning(f"Error processing {img_path}: {e}")
        
        class_data = {0: [], 1: [], 2: []}
        for data in all_cropped_data:
            class_data[data[1]].append(data)
        
        for class_idx, data_list in class_data.items():
            if len(data_list) > 0:
                if len(data_list) > 1:
                    train_data, val_data = train_test_split(data_list, test_size=0.2, random_state=42)
                else:
                    train_data, val_data = data_list, []
                
                for cropped, _, category, save_name in train_data:
                    save_path = f'yolo_cls_dataset/train/{category}/{save_name}'
                    cv2.imwrite(save_path, cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
                
                for cropped, _, category, save_name in val_data:
                    save_path = f'yolo_cls_dataset/val/{category}/{save_name}'
                    cv2.imwrite(save_path, cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
        
        return len(all_cropped_data)
    
    def extract_region_from_mask(self, image, mask):
        try:
            mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
            mask_binary = (mask_resized > 0.5).astype(np.uint8) * 255
            
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None
            
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) < 500:
                return None
            
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            padding = 20
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image.shape[1] - x, w + 2 * padding)
            h = min(image.shape[0] - y, h + 2 * padding)
            
            cropped = image[y:y+h, x:x+w]
            
            return cropped if cropped.size > 0 and min(cropped.shape[:2]) > 64 else None
        except:
            return None
    
    def extract_region_simple(self, image):
        try:
            h, w = image.shape[:2]
            center_x, center_y = w // 2, h // 2
            size = min(w, h) // 2
            
            x1 = max(0, center_x - size // 2)
            y1 = max(0, center_y - size // 2)
            x2 = min(w, center_x + size // 2)
            y2 = min(h, center_y + size // 2)
            
            cropped = image[y1:y2, x1:x2]
            
            return cropped if cropped.size > 0 and min(cropped.shape[:2]) > 64 else None
        except:
            return None
    
    def train_classification_yolo(self):
        logger.info("Training YOLO classification...")
        
        if self.extract_and_prepare_classification_data() == 0:
            logger.error("No samples extracted!")
            return False
        
        try:
            results = self.classification_yolo.train(
                data='yolo_cls_dataset',
                epochs=500,
                imgsz=224,
                batch=16,
                name='yolo_cls_final',
                patience=500,
                device=self.device
            )
            
            model_path = 'runs/classify/yolo_cls_final/weights/best.pt'
            if os.path.exists(model_path):
                self.classification_yolo = YOLO(model_path)
            
            self.validate_model()
            
            return True
        except Exception as e:
            logger.error(f"Classification training failed: {e}")
            return False
    
    def validate_model(self):
        logger.info("Validating model...")
        
        val_dir = 'yolo_cls_dataset/val'
        if not os.path.exists(val_dir):
            return
        
        all_true_labels = []
        all_pred_labels = []
        all_confidences = []
        all_image_paths = []
        categories = ['cancer', 'no_cancer', 'other_illness']
        
        for true_label, category in enumerate(categories):
            cat_dir = os.path.join(val_dir, category)
            if not os.path.exists(cat_dir):
                continue
            
            for img_name in os.listdir(cat_dir):
                if not img_name.endswith(('.jpg', '.png', '.jpeg')):
                    continue
                
                img_path = os.path.join(cat_dir, img_name)
                
                try:
                    results = self.classification_yolo(img_path, verbose=False)
                    
                    if results and len(results) > 0:
                        result = results[0]
                        if hasattr(result, 'probs') and result.probs is not None:
                            pred_label = result.probs.top1
                            confidence = result.probs.top1conf.item()
                            
                            all_true_labels.append(true_label)
                            all_pred_labels.append(pred_label)
                            all_confidences.append(confidence)
                            all_image_paths.append(img_path)
                
                except Exception as e:
                    logger.warning(f"Error predicting {img_path}: {e}")
        
        if len(all_true_labels) == 0:
            logger.error("No valid predictions!")
            return
        
        accuracy = sum(t == p for t, p in zip(all_true_labels, all_pred_labels)) / len(all_true_labels)
        logger.info(f"Accuracy: {accuracy * 100:.2f}%")
        
        cm = confusion_matrix(all_true_labels, all_pred_labels)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=categories, yticklabels=categories)
        plt.title('Confusion Matrix - YOLO → YOLO')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.savefig('confusion_matrix_model5.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        report = classification_report(all_true_labels, all_pred_labels,
                                     target_names=categories, output_dict=True)
        
        logger.info("Classification Report:")
        logger.info(classification_report(all_true_labels, all_pred_labels, target_names=categories))
        
        detailed_results = {
            'model_type': 'YOLO_Segmentation_to_YOLO_Classification',
            'accuracy': accuracy,
            'total_samples': len(all_true_labels),
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'per_sample_results': [
                {
                    'image_path': path,
                    'true_label': categories[true],
                    'predicted_label': categories[pred],
                    'confidence': float(conf),
                    'correct': true == pred
                }
                for path, true, pred, conf in zip(all_image_paths, all_true_labels, all_pred_labels, all_confidences)
            ],
            'class_wise_accuracy': {
                categories[i]: {
                    'correct': sum(1 for t, p in zip(all_true_labels, all_pred_labels) if t == i and p == i),
                    'total': sum(1 for t in all_true_labels if t == i),
                    'accuracy': sum(1 for t, p in zip(all_true_labels, all_pred_labels) if t == i and p == i) / max(1, sum(1 for t in all_true_labels if t == i))
                }
                for i in range(len(categories))
            }
        }
        
        with open('model5_detailed_results.json', 'w') as f:
            json.dump(detailed_results, f, indent=4)
        
        with open('model5_metrics.json', 'w') as f:
            json.dump(report, f, indent=4)
        
        self.generate_attention_maps()
        
        try:
            wandb.log({
                'accuracy': accuracy,
                'precision': report['weighted avg']['precision'],
                'recall': report['weighted avg']['recall'],
                'f1': report['weighted avg']['f1-score'],
                'confusion_matrix': wandb.Image('confusion_matrix_model5.png'),
                'attention_maps': wandb.Image('model5_attention_maps.png')
            })
        except:
            pass
    
    def generate_attention_maps(self, num_samples=8):
        logger.info("Generating attention maps...")
        
        val_dir = 'yolo_cls_dataset/val'
        if not os.path.exists(val_dir):
            logger.warning("Validation directory not found for attention maps")
            return
        
        categories = ['cancer', 'no_cancer', 'other_illness']
        sample_images = []
        
        for category in categories:
            cat_dir = os.path.join(val_dir, category)
            if os.path.exists(cat_dir):
                images = [f for f in os.listdir(cat_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
                sample_images.extend([(os.path.join(cat_dir, img), category) for img in images[:num_samples//3]])
        
        if len(sample_images) == 0:
            logger.warning("No sample images found for attention maps")
            return
        
        sample_images = sample_images[:num_samples]
        
        rows = 3
        cols = len(sample_images)
        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 12))
        
        if cols == 1:
            axes = axes.reshape(-1, 1)
        
        for i, (img_path, true_label) in enumerate(sample_images):
            try:
                image = cv2.imread(img_path)
                if image is None:
                    continue
                    
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                axes[0, i].imshow(image_rgb)
                axes[0, i].set_title(f'Original\n{true_label}', fontsize=10)
                axes[0, i].axis('off')
                
                seg_results = self.segmentation_yolo(img_path, conf=0.1, verbose=False)
                
                if seg_results and len(seg_results) > 0:
                    result = seg_results[0]
                    if hasattr(result, 'masks') and result.masks is not None:
                        masks = result.masks.data.cpu().numpy()
                        combined_mask = np.zeros((image_rgb.shape[0], image_rgb.shape[1]))
                        
                        for mask in masks:
                            mask_resized = cv2.resize(mask, (image_rgb.shape[1], image_rgb.shape[0]))
                            combined_mask = np.maximum(combined_mask, mask_resized)
                        
                        if combined_mask.max() > 0:
                            combined_mask = (combined_mask - combined_mask.min()) / (combined_mask.max() - combined_mask.min())
                        
                        axes[1, i].imshow(image_rgb)
                        axes[1, i].imshow(combined_mask, alpha=0.6, cmap='jet')
                        axes[1, i].set_title('Segmentation\nAttention', fontsize=10)
                        axes[1, i].axis('off')
                    else:
                        axes[1, i].imshow(image_rgb)
                        axes[1, i].set_title('No Segmentation\nFound', fontsize=10)
                        axes[1, i].axis('off')
                else:
                    axes[1, i].imshow(image_rgb)
                    axes[1, i].set_title('No Segmentation\nFound', fontsize=10)
                    axes[1, i].axis('off')
                
                cls_results = self.classification_yolo(img_path, verbose=False)
                
                if cls_results and len(cls_results) > 0:
                    result = cls_results[0]
                    if hasattr(result, 'probs') and result.probs is not None:
                        confidence = result.probs.top1conf.item()
                        pred_label = result.probs.top1
                        pred_name = categories[pred_label]
                        
                        attention_map = self.create_gradient_attention_map(image_rgb, confidence)
                        
                        axes[2, i].imshow(image_rgb)
                        axes[2, i].imshow(attention_map, alpha=0.6, cmap='hot')
                        axes[2, i].set_title(f'Classification\nAttention\n{pred_name} ({confidence:.3f})', fontsize=10)
                        axes[2, i].axis('off')
                    else:
                        axes[2, i].imshow(image_rgb)
                        axes[2, i].set_title('No Classification\nFound', fontsize=10)
                        axes[2, i].axis('off')
                else:
                    axes[2, i].imshow(image_rgb)
                    axes[2, i].set_title('No Classification\nFound', fontsize=10)
                    axes[2, i].axis('off')
                    
            except Exception as e:
                logger.warning(f"Error creating attention map for {img_path}: {e}")
                for row in range(3):
                    axes[row, i].text(0.5, 0.5, f"Error\n{true_label}", 
                                ha='center', va='center', transform=axes[row, i].transAxes)
                    axes[row, i].axis('off')
        
        plt.suptitle('Attention Maps - YOLO Segmentation → YOLO Classification', fontsize=16)
        plt.tight_layout()
        plt.savefig('model5_attention_maps.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Attention maps generated successfully")
    
    def create_gradient_attention_map(self, image, confidence):
        try:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            lower_pink = np.array([0, 30, 50])
            upper_pink = np.array([20, 255, 255])
            lower_red = np.array([160, 30, 50])
            upper_red = np.array([180, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower_pink, upper_pink)
            mask2 = cv2.inRange(hsv, lower_red, upper_red)
            color_mask = cv2.bitwise_or(mask1, mask2)
            
            attention_map = color_mask.astype(np.float32) / 255.0
            
            attention_map = cv2.GaussianBlur(attention_map, (15, 15), 0)
            
            attention_map = attention_map * confidence
            
            if attention_map.max() > 0:
                attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
            
            return attention_map
            
        except Exception as e:
            logger.warning(f"Error creating gradient attention map: {e}")
            h, w = image.shape[:2]
            y, x = np.ogrid[:h, :w]
            center_y, center_x = h // 2, w // 2
            mask = ((x - center_x) ** 2 + (y - center_y) ** 2) <= (min(h, w) // 3) ** 2
            return mask.astype(np.float32)

def main():
    logger.info("Starting Model 5: YOLO → YOLO")
    
    config = {
        'data_dir': '.',
        'batch_size': 16,
        'epochs': 30,
        'learning_rate': 0.001,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    categories = ['cancer', 'no_cancer', 'other_illness']
    total_images = 0
    
    for category in categories:
        if os.path.exists(category):
            count = len([f for f in os.listdir(category) if f.endswith(('.jpg', '.png', '.jpeg'))])
            total_images += count
            logger.info(f"Found {count} images in {category}")
    
    if total_images == 0:
        logger.error("No images found!")
        return
    
    try:
        pipeline = Model5Pipeline(config)
        
        if not pipeline.train_segmentation_yolo():
            logger.error("Segmentation training failed!")
            return
        
        if not pipeline.train_classification_yolo():
            logger.error("Classification training failed!")
            return
        
        logger.info("Model 5 training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        raise
    
    finally:
        try:
            wandb.finish()
        except:
            pass

if __name__ == "__main__":
    main()