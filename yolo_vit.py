import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from transformers import ViTForImageClassification, ViTConfig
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
import shutil
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ClassificationDataset(Dataset):
    def __init__(self, images_list, labels_list, transform=None):
        self.images = images_list
        self.labels = labels_list
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        if isinstance(image, np.ndarray):
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class ViTClassifier(nn.Module):
    def __init__(self, num_classes=3, model_name='google/vit-base-patch16-224'):
        super().__init__()
        
        self.vit = ViTForImageClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )
        
        for param in self.vit.vit.embeddings.parameters():
            param.requires_grad = False
        
        for param in self.vit.vit.encoder.layer[-3:].parameters():
            param.requires_grad = True
    
    def forward(self, x):
        outputs = self.vit(x)
        return outputs.logits

class Model3Pipeline:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        wandb.init(project="tongue-analysis", name="yolo-vit")
        
        self.yolo_model = YOLO('yolo11n-seg.pt')
        self.classification_model = ViTClassifier(num_classes=3).to(self.device)
        
        self.yolo_weights_path = 'runs/segment/yolo_vit_seg/weights/best.pt'
        
    def convert_bbox_to_polygon(self, bbox_file, output_file):
        with open(bbox_file, 'r') as f:
            lines = f.readlines()
        
        converted_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = parts[0]
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                width = max(0, min(1, width))
                height = max(0, min(1, height))
                
                x1 = max(0, x_center - width/2)
                y1 = max(0, y_center - height/2)
                x2 = min(1, x_center + width/2)
                y2 = max(0, y_center - height/2)
                x3 = min(1, x_center + width/2)
                y3 = min(1, y_center + height/2)
                x4 = max(0, x_center - width/2)
                y4 = min(1, y_center + height/2)
                
                polygon_line = f"{class_id} {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x3:.6f} {y3:.6f} {x4:.6f} {y4:.6f}"
                converted_lines.append(polygon_line)
        
        with open(output_file, 'w') as f:
            f.write('\n'.join(converted_lines))
    
    def find_data_directories(self):
        possible_image_dirs = [
            'train_images', 'images', 'yolo_dataset/train/images', 
            'yolo_vit_dataset/train/images', 'cancer', 'no_cancer', 'other_illness'
        ]
        
        train_images_dir = None
        for img_dir in possible_image_dirs:
            if os.path.exists(img_dir):
                train_images_dir = img_dir
                break
        
        possible_label_dirs = [
            'train_labels', 'labels', 'yolo_dataset/train/labels',
            'yolo_vit_dataset/train/labels'
        ]
        
        train_labels_dir = None
        for label_dir in possible_label_dirs:
            if os.path.exists(label_dir):
                train_labels_dir = label_dir
                break
        
        return train_images_dir, train_labels_dir
    
    def prepare_yolo_dataset(self):
        yolo_dir = 'yolo_vit_dataset'
        os.makedirs(f'{yolo_dir}/train/images', exist_ok=True)
        os.makedirs(f'{yolo_dir}/train/labels', exist_ok=True)
        os.makedirs(f'{yolo_dir}/val/images', exist_ok=True)
        os.makedirs(f'{yolo_dir}/val/labels', exist_ok=True)
        
        for dir_path in [f'{yolo_dir}/train/images', f'{yolo_dir}/train/labels', 
                        f'{yolo_dir}/val/images', f'{yolo_dir}/val/labels']:
            if os.path.exists(dir_path):
                shutil.rmtree(dir_path)
            os.makedirs(dir_path)
        
        train_images_dir, train_labels_dir = self.find_data_directories()
        
        if not train_images_dir:
            logger.error("No images directory found")
            logger.info("Available directories:")
            for item in os.listdir('.'):
                if os.path.isdir(item):
                    logger.info(f"  {item}")
            return 0, 0
        
        if not train_labels_dir:
            logger.error("No labels directory found")
            logger.info("Available directories:")
            for item in os.listdir('.'):
                if os.path.isdir(item):
                    logger.info(f"  {item}")
            return 0, 0
        
        logger.info(f"Using images from: {train_images_dir}")
        logger.info(f"Using labels from: {train_labels_dir}")
        
        all_images = []
        if os.path.exists(train_images_dir):
            for img_name in os.listdir(train_images_dir):
                if img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    label_name = os.path.splitext(img_name)[0] + '.txt'
                    if os.path.exists(os.path.join(train_labels_dir, label_name)):
                        all_images.append(img_name)
        
        if not all_images:
            logger.warning("No images with corresponding labels found")
            return 0, 0
        
        train_imgs, val_imgs = train_test_split(all_images, test_size=0.2, random_state=42)
        
        for img_name in train_imgs:
            src_img = os.path.join(train_images_dir, img_name)
            dst_img = os.path.join(f'{yolo_dir}/train/images', img_name)
            if os.path.exists(src_img):
                shutil.copy2(src_img, dst_img)
                
                label_name = os.path.splitext(img_name)[0] + '.txt'
                src_label = os.path.join(train_labels_dir, label_name)
                dst_label = os.path.join(f'{yolo_dir}/train/labels', label_name)
                if os.path.exists(src_label):
                    self.convert_bbox_to_polygon(src_label, dst_label)
        
        for img_name in val_imgs:
            src_img = os.path.join(train_images_dir, img_name)
            dst_img = os.path.join(f'{yolo_dir}/val/images', img_name)
            if os.path.exists(src_img):
                shutil.copy2(src_img, dst_img)
                
                label_name = os.path.splitext(img_name)[0] + '.txt'
                src_label = os.path.join(train_labels_dir, label_name)
                dst_label = os.path.join(f'{yolo_dir}/val/labels', label_name)
                if os.path.exists(src_label):
                    self.convert_bbox_to_polygon(src_label, dst_label)
        
        yaml_config = {
            'path': os.path.abspath(yolo_dir),
            'train': 'train/images',
            'val': 'val/images',
            'nc': 1,
            'names': ['tongue']
        }
        
        with open('yolo_vit_config.yaml', 'w') as f:
            yaml.dump(yaml_config, f)
        
        logger.info(f"YOLO dataset prepared: {len(train_imgs)} train, {len(val_imgs)} val images")
        
        sample_labels = os.listdir(f'{yolo_dir}/train/labels')[:3]
        logger.info("Sample converted labels:")
        for label_file in sample_labels:
            with open(os.path.join(f'{yolo_dir}/train/labels', label_file), 'r') as f:
                logger.info(f"  {label_file}: {f.read().strip()}")
        
        return len(train_imgs), len(val_imgs)
    
    def train_yolo_segmentation(self):
        train_count, val_count = self.prepare_yolo_dataset()
        
        if train_count == 0:
            logger.error("No training images found")
            return False
        
        try:
            results = self.yolo_model.train(
                data='yolo_vit_config.yaml',
                epochs=500,
                imgsz=640,
                batch=self.config.get('batch_size', 8),
                name='yolo_vit_seg',
                patience=500,
                save=True,
                plots=True,
                device=self.device,
                augment=True,
                verbose=True,
                val=True,
                rect=False,
                cos_lr=True,
                close_mosaic=50,
                amp=True
            )
            
            logger.info("YOLO training completed")
            
            possible_weight_paths = [
                'runs/segment/yolo_vit_seg/weights/best.pt',
                'runs/segment/yolo_vit_seg/weights/last.pt',
                'runs/segment/yolo_vit_seg2/weights/best.pt',
                'runs/segment/yolo_vit_seg3/weights/best.pt'
            ]
            
            for weight_path in possible_weight_paths:
                if os.path.exists(weight_path):
                    self.yolo_model = YOLO(weight_path)
                    self.yolo_weights_path = weight_path
                    logger.info(f"Loaded YOLO weights from: {weight_path}")
                    return True
            
            logger.error("No YOLO weights found")
            return False
                
        except Exception as e:
            logger.error(f"YOLO training failed: {e}")
            return False
    
    def extract_cropped_regions_yolo(self):
        if not os.path.exists(self.yolo_weights_path):
            logger.error(f"YOLO model not found at {self.yolo_weights_path}")
            return [], []
        
        cropped_images = []
        labels = []
        
        categories = ['cancer', 'no_cancer', 'other_illness']
        for cat_idx, category in enumerate(categories):
            cat_dir = os.path.join(self.config['data_dir'], category)
            if not os.path.exists(cat_dir):
                logger.warning(f"Category directory not found: {cat_dir}")
                continue
                
            for img_name in tqdm(os.listdir(cat_dir), desc=f'Processing {category}'):
                if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                    
                img_path = os.path.join(cat_dir, img_name)
                
                try:
                    results = self.yolo_model(img_path, conf=0.25, verbose=False)
                    
                    for result in results:
                        if result.masks is not None and len(result.masks.data) > 0:
                            image = cv2.imread(img_path)
                            if image is None:
                                continue
                            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                            
                            best_mask_idx = 0
                            if len(result.boxes.conf) > 1:
                                best_mask_idx = torch.argmax(result.boxes.conf).item()
                            
                            mask = result.masks.data[best_mask_idx].cpu().numpy()
                            
                            mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
                            mask_binary = (mask_resized > 0.5).astype(np.uint8)
                            
                            y_indices, x_indices = np.where(mask_binary == 1)
                            if len(y_indices) > 0 and len(x_indices) > 0:
                                y_min, y_max = y_indices.min(), y_indices.max()
                                x_min, x_max = x_indices.min(), x_indices.max()
                                
                                h, w = image.shape[:2]
                                padding = 20
                                y_min = max(0, y_min - padding)
                                y_max = min(h, y_max + padding)
                                x_min = max(0, x_min - padding)
                                x_max = min(w, x_max + padding)
                                
                                cropped = image[y_min:y_max, x_min:x_max]
                                if cropped.size > 0 and min(cropped.shape[:2]) > 32:
                                    cropped_images.append(cropped)
                                    labels.append(cat_idx)
                        else:
                            image = cv2.imread(img_path)
                            if image is not None:
                                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                                cropped_images.append(image)
                                labels.append(cat_idx)
                                
                except Exception as e:
                    logger.warning(f"Error processing {img_path}: {e}")
                    try:
                        image = cv2.imread(img_path)
                        if image is not None:
                            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                            cropped_images.append(image)
                            labels.append(cat_idx)
                    except:
                        continue
        
        logger.info(f'Extracted {len(cropped_images)} cropped regions with YOLO')
        return cropped_images, labels
    
    def train_vit_classification(self, cropped_images, labels):
        if len(cropped_images) == 0:
            logger.error("No cropped images found")
            return
        
        train_images, val_images, train_labels, val_labels = train_test_split(
            cropped_images, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(20),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        train_dataset = ClassificationDataset(train_images, train_labels, train_transform)
        val_dataset = ClassificationDataset(val_images, val_labels, val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
        
        vit_params = []
        head_params = []
        
        for name, param in self.classification_model.named_parameters():
            if 'classifier' in name or 'head' in name:
                head_params.append(param)
            else:
                vit_params.append(param)
        
        optimizer = optim.AdamW([
            {'params': vit_params, 'lr': 1e-5},
            {'params': head_params, 'lr': 1e-4}
        ], weight_decay=0.01)
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        
        best_acc = 0
        patience = 500
        patience_counter = 0
        
        for epoch in range(500):
            self.classification_model.train()
            train_loss = 0
            correct = 0
            total = 0
            
            for images, labels_batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/500'):
                images, labels_batch = images.to(self.device), labels_batch.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.classification_model(images)
                loss = criterion(outputs, labels_batch)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.classification_model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels_batch.size(0)
                correct += predicted.eq(labels_batch).sum().item()
            
            train_acc = 100. * correct / total
            
            self.classification_model.eval()
            val_loss = 0
            correct = 0
            total = 0
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for images, labels_batch in val_loader:
                    images, labels_batch = images.to(self.device), labels_batch.to(self.device)
                    outputs = self.classification_model(images)
                    loss = criterion(outputs, labels_batch)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    total += labels_batch.size(0)
                    correct += predicted.eq(labels_batch).sum().item()
                    
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels_batch.cpu().numpy())
            
            val_acc = 100. * correct / total
            scheduler.step()
            
            wandb.log({
                'cls_train_loss': train_loss/len(train_loader),
                'cls_val_loss': val_loss/len(val_loader),
                'cls_train_acc': train_acc,
                'cls_val_acc': val_acc,
                'cls_lr': optimizer.param_groups[0]['lr']
            })
            
            logger.info(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
            
            if val_acc > best_acc:
                best_acc = val_acc
                patience_counter = 0
                torch.save(self.classification_model.state_dict(), 'best_vit_model3.pth')
                
                cm = confusion_matrix(all_labels, all_preds)
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                           xticklabels=['cancer', 'no_cancer', 'other_illness'],
                           yticklabels=['cancer', 'no_cancer', 'other_illness'])
                plt.title('Confusion Matrix - YOLO → ViT')
                plt.savefig('confusion_matrix_model3.png', dpi=300, bbox_inches='tight')
                wandb.log({"confusion_matrix": wandb.Image('confusion_matrix_model3.png')})
                plt.close()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f'Early stopping at epoch {epoch+1}')
                    break
        
        logger.info(f'Best ViT classification accuracy: {best_acc:.2f}%')
        self.generate_final_report(all_labels, all_preds)
        
        try:
            self.generate_attention_maps(val_images[:12], val_labels[:12])
        except Exception as e:
            logger.warning(f"Could not generate attention maps: {e}")
    
    def generate_attention_maps(self, val_images, val_labels):
        self.classification_model.eval()
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        num_samples = min(8, len(val_images))
        fig, axes = plt.subplots(2, num_samples, figsize=(20, 10))
        
        for i in range(num_samples):
            if isinstance(val_images[i], np.ndarray):
                orig_img = val_images[i]
                if orig_img.max() <= 1.0:
                    orig_img = (orig_img * 255).astype(np.uint8)
                pil_img = Image.fromarray(orig_img)
            else:
                pil_img = val_images[i]
                orig_img = np.array(pil_img)
            
            input_tensor = transform(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.classification_model.vit.vit(input_tensor, output_attentions=True)
                attentions = outputs.attentions
                
                last_attention = attentions[-1]  # [batch_size, num_heads, seq_len, seq_len]
                
                attention_weights = last_attention[0, :, 0, 1:].mean(dim=0)  # [num_patches]
                
                grid_size = int(np.sqrt(attention_weights.shape[0]))
                attention_map = attention_weights.reshape(grid_size, grid_size).cpu().numpy()
                
                attention_map = cv2.resize(attention_map, (224, 224))
                attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
            
            orig_resized = cv2.resize(orig_img, (224, 224))
            axes[0, i].imshow(orig_resized)
            axes[0, i].set_title(f'Original - {["cancer", "no_cancer", "other"][val_labels[i]]}')
            axes[0, i].axis('off')
            
            axes[1, i].imshow(orig_resized)
            axes[1, i].imshow(attention_map, alpha=0.6, cmap='jet')
            axes[1, i].set_title('Attention Map')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.savefig('model3_attention_maps.png', dpi=300, bbox_inches='tight')
        wandb.log({"attention_maps": wandb.Image('model3_attention_maps.png')})
        plt.close()
    
    def generate_final_report(self, true_labels, pred_labels):
        report = classification_report(true_labels, pred_labels,
                                     target_names=['cancer', 'no_cancer', 'other_illness'],
                                     output_dict=True)
        
        logger.info("Final YOLO → ViT Classification Report:")
        logger.info(classification_report(true_labels, pred_labels,
                                        target_names=['cancer', 'no_cancer', 'other_illness']))
        
        with open('model3_metrics.json', 'w') as f:
            json.dump(report, f, indent=4)
        
        wandb.log({
            'final_precision': report['weighted avg']['precision'],
            'final_recall': report['weighted avg']['recall'],
            'final_f1': report['weighted avg']['f1-score']
        })

def main():
    default_config = {
        'data_dir': '/home/taras/hdd/taras/models',
        'train_images': 'train_images',
        'train_labels': 'train_labels',
        'yolo_epochs': 30,
        'batch_size': 8
    }
    
    try:
        from config import get_config
        config = get_config('model3')
    except ImportError:
        config = default_config
        logger.warning("Using default configuration")
    
    pipeline = Model3Pipeline(config)
    
    logger.info("Starting YOLO segmentation training...")
    yolo_success = pipeline.train_yolo_segmentation()
    
    if not yolo_success:
        logger.error("YOLO training failed")
        return
    
    logger.info("Extracting cropped regions with YOLO...")
    cropped_images, labels = pipeline.extract_cropped_regions_yolo()
    
    if len(cropped_images) == 0:
        logger.error("No cropped regions extracted")
        return
    
    logger.info("Starting ViT classification training...")
    pipeline.train_vit_classification(cropped_images, labels)
    
    wandb.finish()

if __name__ == "__main__":
    main()