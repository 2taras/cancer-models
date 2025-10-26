import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from transformers import ViTForImageClassification
import segmentation_models_pytorch as smp
import cv2
import numpy as np
import os
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import logging
from tqdm import tqdm
import json
import torch.nn.functional as F
from datetime import datetime
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LocalLogger:
    def __init__(self, experiment_name="tongue-analysis"):
        self.experiment_name = experiment_name
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = f"logs/{experiment_name}_{self.timestamp}"
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(f"{self.log_dir}/plots", exist_ok=True)
        os.makedirs(f"{self.log_dir}/images", exist_ok=True)
        
        self.metrics = {}
        self.current_epoch = 0
        
    def log(self, metrics_dict, step=None):
        if step is None:
            step = self.current_epoch
            
        for key, value in metrics_dict.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append({'step': step, 'value': value})
    
    def plot_metrics(self):
        if not self.metrics:
            return
            
        loss_metrics = [k for k in self.metrics.keys() if 'loss' in k.lower()]
        acc_metrics = [k for k in self.metrics.keys() if 'acc' in k.lower()]
        dice_metrics = [k for k in self.metrics.keys() if 'dice' in k.lower()]
        iou_metrics = [k for k in self.metrics.keys() if 'iou' in k.lower()]
        
        if loss_metrics:
            plt.figure(figsize=(12, 8))
            for metric in loss_metrics:
                steps = [m['step'] for m in self.metrics[metric]]
                values = [m['value'] for m in self.metrics[metric]]
                plt.plot(steps, values, label=metric, marker='o', markersize=3)
            plt.title('Training and Validation Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)
            plt.savefig(f"{self.log_dir}/plots/loss_curves.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        if acc_metrics:
            plt.figure(figsize=(12, 8))
            for metric in acc_metrics:
                steps = [m['step'] for m in self.metrics[metric]]
                values = [m['value'] for m in self.metrics[metric]]
                plt.plot(steps, values, label=metric, marker='o', markersize=3)
            plt.title('Training and Validation Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.legend()
            plt.grid(True)
            plt.savefig(f"{self.log_dir}/plots/accuracy_curves.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        if dice_metrics:
            plt.figure(figsize=(12, 8))
            for metric in dice_metrics:
                steps = [m['step'] for m in self.metrics[metric]]
                values = [m['value'] for m in self.metrics[metric]]
                plt.plot(steps, values, label=metric, marker='o', markersize=3)
            plt.title('Segmentation Dice Score')
            plt.xlabel('Epoch')
            plt.ylabel('Dice Score')
            plt.legend()
            plt.grid(True)
            plt.savefig(f"{self.log_dir}/plots/dice_curves.png", dpi=300, bbox_inches='tight')
            plt.close()
    
    def save_image(self, image_path, log_name):
        import shutil
        if os.path.exists(image_path):
            shutil.copy(image_path, f"{self.log_dir}/images/{log_name}")
    
    def save_metrics_csv(self):
        all_data = []
        for metric_name, metric_data in self.metrics.items():
            for entry in metric_data:
                all_data.append({
                    'metric': metric_name,
                    'step': entry['step'],
                    'value': entry['value']
                })
        
        if all_data:
            df = pd.DataFrame(all_data)
            df.to_csv(f"{self.log_dir}/metrics.csv", index=False)
    
    def finish(self):
        self.plot_metrics()
        self.save_metrics_csv()
        logger.info(f"Logs saved to: {self.log_dir}")

class YOLOSegmentationDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        
        mask = np.zeros((height, width), dtype=np.uint8)
        label_path = os.path.join(self.labels_dir, img_name.replace('.jpg', '.txt').replace('.png', '.txt'))
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cx, cy, w, h = map(float, parts[1:5])
                        x1 = int((cx - w/2) * width)
                        y1 = int((cy - h/2) * height)
                        x2 = int((cx + w/2) * width)
                        y2 = int((cy + h/2) * height)
                        mask[y1:y2, x1:x2] = 1
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        return image, mask.long()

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
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            image = Image.fromarray(image)
        elif isinstance(image, torch.Tensor):
            image = image.cpu().numpy()
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
            image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class DeepLabSegmentationModel(nn.Module):
    def __init__(self, encoder_name='resnet50'):
        super().__init__()
        self.model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=2,
            activation=None,
        )
    
    def forward(self, x):
        return self.model(x)

class ViTClassifier(nn.Module):
    def __init__(self, num_classes=3, model_name='google/vit-base-patch16-224'):
        super().__init__()
        self.vit = ViTForImageClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )
        
        for param in self.vit.vit.embeddings.parameters():
            param.requires_grad = True
        
        for param in self.vit.vit.encoder.layer[-8:].parameters():
            param.requires_grad = True
    
    def forward(self, x):
        outputs = self.vit(x)
        return outputs.logits

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)[:, 1]
        target = target.float()
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice

class Model4Pipeline:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = LocalLogger("deeplab-vit-model4")
        
        os.makedirs("debug_output", exist_ok=True)
        os.makedirs("debug_output/segmentation", exist_ok=True)
        os.makedirs("debug_output/cropped", exist_ok=True)
        os.makedirs("debug_output/masks", exist_ok=True)
        
        self.segmentation_model = DeepLabSegmentationModel(encoder_name='resnet50').to(self.device)
        self.classification_model = ViTClassifier(num_classes=3).to(self.device)
        
    def visualize_segmentation_debug(self, images, masks, predictions, epoch, batch_idx, save_limit=4):
        batch_size = min(save_limit, images.size(0))
        
        fig, axes = plt.subplots(batch_size, 3, figsize=(15, 5*batch_size))
        if batch_size == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(batch_size):
            image = images[i].cpu()
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            image = image * std + mean
            image = torch.clamp(image, 0, 1)
            image = image.permute(1, 2, 0).numpy()
            
            true_mask = masks[i].cpu().numpy()
            
            pred_probs = torch.softmax(predictions[i], dim=0)
            pred_mask = torch.argmax(predictions[i], dim=0).cpu().numpy()
            
            axes[i, 0].imshow(image)
            axes[i, 0].set_title(f'Original Image {i+1}')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(true_mask, cmap='gray')
            axes[i, 1].set_title(f'True Mask {i+1}')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(pred_mask, cmap='gray')
            axes[i, 2].set_title(f'Predicted Mask {i+1}')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        debug_path = f"debug_output/segmentation/epoch_{epoch}_batch_{batch_idx}.png"
        plt.savefig(debug_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        self.logger.save_image(debug_path, f"segmentation_epoch_{epoch}_batch_{batch_idx}.png")
    
    def train_deeplab_segmentation(self):
        train_transform = A.Compose([
            A.Resize(512, 512),
            A.RandomRotate90(p=0.3),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10, p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        val_transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        train_dataset = YOLOSegmentationDataset(
            self.config['train_images'], 
            self.config['train_labels'], 
            train_transform
        )
        val_dataset = YOLOSegmentationDataset(
            self.config['val_images'], 
            self.config['val_labels'], 
            val_transform
        )
        
        logger.info(f"Training dataset size: {len(train_dataset)}")
        logger.info(f"Validation dataset size: {len(val_dataset)}")
        
        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
        
        class_weights = torch.tensor([0.3, 0.7]).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        dice_loss = DiceLoss()
        
        optimizer = optim.AdamW(self.segmentation_model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
        
        best_dice = 0
        patience = 500
        patience_counter = 0
        
        for epoch in range(500):
            self.logger.current_epoch = epoch
            
            self.segmentation_model.train()
            train_loss = 0
            train_dice = 0
            
            for batch_idx, (images, masks) in enumerate(tqdm(train_loader, desc=f'Segmentation Epoch {epoch+1}/50')):
                images, masks = images.to(self.device), masks.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.segmentation_model(images)
                
                ce_loss = criterion(outputs, masks)
                dice_loss_val = dice_loss(outputs, masks)
                total_loss = ce_loss + 0.5 * dice_loss_val
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.segmentation_model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += total_loss.item()
                train_dice += (1 - dice_loss_val.item())
                
                if batch_idx % 10 == 0:
                    self.visualize_segmentation_debug(images, masks, outputs, epoch, batch_idx)
            
            self.segmentation_model.eval()
            val_loss = 0
            val_dice = 0
            iou_scores = []
            
            with torch.no_grad():
                for batch_idx, (images, masks) in enumerate(val_loader):
                    images, masks = images.to(self.device), masks.to(self.device)
                    outputs = self.segmentation_model(images)
                    
                    ce_loss = criterion(outputs, masks)
                    dice_loss_val = dice_loss(outputs, masks)
                    total_loss = ce_loss + 0.5 * dice_loss_val
                    
                    val_loss += total_loss.item()
                    val_dice += (1 - dice_loss_val.item())
                    
                    pred_masks = torch.argmax(outputs, dim=1)
                    iou = self.calculate_iou(pred_masks, masks)
                    iou_scores.extend(iou)
                    
                    if batch_idx == 0:
                        self.visualize_segmentation_debug(images, masks, outputs, epoch, f"val_{batch_idx}")
            
            avg_iou = np.mean(iou_scores) if iou_scores else 0
            avg_dice = val_dice / len(val_loader)
            scheduler.step(avg_dice)
            
            metrics = {
                'seg_train_loss': train_loss/len(train_loader),
                'seg_val_loss': val_loss/len(val_loader),
                'seg_train_dice': train_dice/len(train_loader),
                'seg_val_dice': avg_dice,
                'seg_iou': avg_iou,
                'seg_lr': optimizer.param_groups[0]['lr']
            }
            self.logger.log(metrics)
            
            logger.info(f'Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, '
                       f'Val Loss: {val_loss/len(val_loader):.4f}, '
                       f'Dice: {avg_dice:.4f}, IoU: {avg_iou:.4f}')
            
            if avg_dice > best_dice:
                best_dice = avg_dice
                patience_counter = 0
                torch.save(self.segmentation_model.state_dict(), 'best_deeplab_model4.pth')
                logger.info(f'New best model saved with Dice: {best_dice:.4f}')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f'Early stopping at epoch {epoch+1}')
                    break
        
        logger.info(f'Best segmentation Dice: {best_dice:.4f}')
    
    def extract_cropped_regions_deeplab(self):
        if os.path.exists('best_deeplab_model4.pth'):
            self.segmentation_model.load_state_dict(torch.load('best_deeplab_model4.pth'))
            logger.info("Loaded best segmentation model")
        self.segmentation_model.eval()
        
        cropped_images = []
        labels = []
        debug_info = []
        
        transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        categories = ['cancer', 'no_cancer', 'other_illness']
        
        for cat_idx, category in enumerate(categories):
            cat_dir = os.path.join(self.config['data_dir'], category)
            if not os.path.exists(cat_dir):
                logger.warning(f"Directory not found: {cat_dir}")
                continue
                
            image_files = [f for f in os.listdir(cat_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
            logger.info(f"Processing {len(image_files)} images from {category}")
            
            for img_idx, img_name in enumerate(tqdm(image_files, desc=f'Processing {category}')):
                img_path = os.path.join(cat_dir, img_name)
                try:
                    image = cv2.imread(img_path)
                    if image is None:
                        logger.warning(f"Could not read image: {img_path}")
                        continue
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    orig_h, orig_w = image.shape[:2]
                    
                    augmented = transform(image=image)
                    input_tensor = augmented['image'].unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        output = self.segmentation_model(input_tensor)
                        prob_mask = torch.softmax(output, dim=1)[0, 1].cpu().numpy()
                        
                        threshold = max(0.3, np.percentile(prob_mask, 70))
                        mask = (prob_mask > threshold).astype(np.uint8)
                    
                    mask_debug_path = f"debug_output/masks/{category}_{img_idx}_{img_name}"
                    cv2.imwrite(mask_debug_path, mask * 255)
                    
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, kernel)
                    
                    contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    if contours:
                        min_area = 100
                        valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]
                        
                        if valid_contours:
                            largest_contour = max(valid_contours, key=cv2.contourArea)
                            
                            x, y, w, h = cv2.boundingRect(largest_contour)
                            
                            x = int(x * orig_w / 512)
                            y = int(y * orig_h / 512)
                            w = int(w * orig_w / 512)
                            h = int(h * orig_h / 512)
                            
                            padding_x = max(5, w // 10)
                            padding_y = max(5, h // 10)
                            
                            x1 = max(0, x - padding_x)
                            y1 = max(0, y - padding_y)
                            x2 = min(orig_w, x + w + padding_x)
                            y2 = min(orig_h, y + h + padding_y)
                            
                            if (x2 - x1) > 20 and (y2 - y1) > 20:
                                cropped = image[y1:y2, x1:x2]
                                
                                if cropped.size > 0:
                                    cropped_images.append(cropped)
                                    labels.append(cat_idx)
                                    
                                    debug_path = f"debug_output/cropped/{category}_{img_idx}_{img_name}"
                                    cv2.imwrite(debug_path, cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
                                    
                                    debug_info.append({
                                        'category': category,
                                        'image': img_name,
                                        'original_size': (orig_w, orig_h),
                                        'crop_size': (x2-x1, y2-y1),
                                        'bbox': (x1, y1, x2, y2),
                                        'contour_area': cv2.contourArea(largest_contour),
                                        'threshold_used': threshold
                                    })
                                    
                                    debug_composite = self.create_debug_composite(
                                        image, mask, mask_cleaned, cropped, 
                                        (x1, y1, x2, y2), category, img_name
                                    )
                                    composite_path = f"debug_output/segmentation/{category}_{img_idx}_composite.png"
                                    cv2.imwrite(composite_path, debug_composite)
                            else:
                                logger.debug(f"Crop too small for {img_path}: {x2-x1}x{y2-y1}")
                        else:
                            logger.debug(f"No valid contours found for {img_path}")
                    else:
                        logger.debug(f"No contours found for {img_path}")
                
                except Exception as e:
                    logger.warning(f"Error processing {img_path}: {e}")
                    continue
        
        debug_df = pd.DataFrame(debug_info)
        debug_df.to_csv("debug_output/extraction_debug.csv", index=False)
        
        logger.info(f'Extracted {len(cropped_images)} cropped regions with DeepLab')
        logger.info(f'Class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}')
        
        return cropped_images, labels
    
    def create_debug_composite(self, original, mask, cleaned_mask, cropped, bbox, category, img_name):
        x1, y1, x2, y2 = bbox
        
        composite = np.zeros((original.shape[0], original.shape[1] * 3, 3), dtype=np.uint8)
        
        img_with_bbox = original.copy()
        cv2.rectangle(img_with_bbox, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(img_with_bbox, category, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        composite[:, :original.shape[1]] = img_with_bbox
        composite[:, original.shape[1]:original.shape[1]*2] = cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2RGB)
        composite[:, original.shape[1]*2:] = cv2.cvtColor(cleaned_mask * 255, cv2.COLOR_GRAY2RGB)
        
        return cv2.cvtColor(composite, cv2.COLOR_RGB2BGR)
    
    def train_vit_classification(self, cropped_images, labels):
        if len(cropped_images) == 0:
            logger.error("No images to train classification model!")
            return
        
        unique, counts = np.unique(labels, return_counts=True)
        class_distribution = dict(zip(unique, counts))
        logger.info(f"Class distribution: {class_distribution}")
        
        self.save_classification_examples(cropped_images, labels)
        
        train_images, val_images, train_labels, val_labels = train_test_split(
            cropped_images, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((224, 224)),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        train_dataset = ClassificationDataset(train_images, train_labels, train_transform)
        val_dataset = ClassificationDataset(val_images, val_labels, val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
        
        class_counts = np.bincount(train_labels)
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum() * len(class_weights)
        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
        
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.AdamW(self.classification_model.parameters(), lr=1e-4, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)
        
        best_acc = 0
        patience = 500
        patience_counter = 0
        
        for epoch in range(500):
            self.logger.current_epoch = epoch
            
            self.classification_model.train()
            train_loss = 0
            correct = 0
            total = 0
            
            for images, labels_batch in tqdm(train_loader, desc=f'ViT Epoch {epoch+1}/100'):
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
            
            metrics = {
                'cls_train_loss': train_loss/len(train_loader),
                'cls_val_loss': val_loss/len(val_loader),
                'cls_train_acc': train_acc,
                'cls_val_acc': val_acc,
                'cls_lr': optimizer.param_groups[0]['lr']
            }
            self.logger.log(metrics)
            
            logger.info(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
            
            if val_acc > best_acc:
                best_acc = val_acc
                patience_counter = 0
                torch.save(self.classification_model.state_dict(), 'best_vit_classification_model4.pth')
                
                cm = confusion_matrix(all_labels, all_preds)
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                           xticklabels=['cancer', 'no_cancer', 'other_illness'],
                           yticklabels=['cancer', 'no_cancer', 'other_illness'])
                plt.title('Confusion Matrix - DeepLab → ViT')
                plt.savefig('confusion_matrix_model4.png', dpi=300, bbox_inches='tight')
                plt.close()
                self.logger.save_image('confusion_matrix_model4.png', 'confusion_matrix.png')
                
                report = classification_report(all_labels, all_preds, 
                                             target_names=['cancer', 'no_cancer', 'other_illness'],
                                             output_dict=True)
                
                with open('model4_metrics.json', 'w') as f:
                    json.dump(report, f, indent=4)
                
                logger.info("Classification Report:")
                logger.info(classification_report(all_labels, all_preds,
                                                target_names=['cancer', 'no_cancer', 'other_illness']))
                
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f'Early stopping at epoch {epoch+1}')
                    break
        
        logger.info(f'Best ViT classification accuracy: {best_acc:.2f}%')
        
        self.generate_final_report(all_labels, all_preds)
        
        if len(val_images) > 0:
            try:
                self.generate_attention_maps(val_images[:12], val_labels[:12])
            except Exception as e:
                logger.warning(f"Error generating attention maps: {e}")
    
    def save_classification_examples(self, images, labels, samples_per_class=5):
        categories = ['cancer', 'no_cancer', 'other_illness']
        
        for class_idx in range(3):
            class_indices = [i for i, label in enumerate(labels) if label == class_idx]
            
            if len(class_indices) == 0:
                continue
                
            sample_indices = class_indices[:samples_per_class]
            
            fig, axes = plt.subplots(1, len(sample_indices), figsize=(15, 3))
            if len(sample_indices) == 1:
                axes = [axes]
            
            for i, idx in enumerate(sample_indices):
                image = images[idx]
                if isinstance(image, np.ndarray):
                    axes[i].imshow(image)
                axes[i].set_title(f'{categories[class_idx]} #{i+1}')
                axes[i].axis('off')
            
            plt.tight_layout()
            examples_path = f'debug_output/classification_examples_{categories[class_idx]}.png'
            plt.savefig(examples_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            self.logger.save_image(examples_path, f'examples_{categories[class_idx]}.png')
    
    def calculate_iou(self, pred_masks, true_masks):
        ious = []
        for pred, true in zip(pred_masks, true_masks):
            pred_np = pred.cpu().numpy()
            true_np = true.cpu().numpy()
            
            intersection = np.logical_and(pred_np == 1, true_np == 1).sum()
            union = np.logical_or(pred_np == 1, true_np == 1).sum()
            
            if union > 0:
                iou = intersection / union
            else:
                iou = 1.0 if intersection == 0 else 0.0
            ious.append(iou)
        
        return ious
    
    def generate_attention_maps(self, val_images, val_labels):
        self.classification_model.eval()
        
        def preprocess_image(image):
            if isinstance(image, np.ndarray):
                if image.dtype != np.uint8:
                    if image.max() <= 1.0:
                        image = (image * 255).astype(np.uint8)
                    else:
                        image = image.astype(np.uint8)
                pil_img = Image.fromarray(image)
            else:
                pil_img = image
            
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            return transform(pil_img), pil_img
        
        num_samples = min(12, len(val_images))
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        axes = axes.flatten()
        
        for i in range(num_samples):
            try:
                input_tensor, orig_pil = preprocess_image(val_images[i])
                input_tensor = input_tensor.unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    outputs = self.classification_model.vit.vit(input_tensor, output_attentions=True)
                    attentions = outputs.attentions
                    
                    last_attention = attentions[-1]
                    attention_weights = last_attention[0, :, 0, 1:].mean(dim=0)
                    
                    grid_size = int(np.sqrt(attention_weights.shape[0]))
                    attention_map = attention_weights.reshape(grid_size, grid_size).cpu().numpy()
                    attention_map = cv2.resize(attention_map, (224, 224))
                    attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
                
                orig_resized = np.array(orig_pil.resize((224, 224)))
                
                overlay = orig_resized.copy()
                heatmap = plt.cm.jet(attention_map)[:, :, :3]
                heatmap = (heatmap * 255).astype(np.uint8)
                overlay = cv2.addWeighted(orig_resized, 0.6, heatmap, 0.4, 0)
                
                axes[i].imshow(overlay)
                axes[i].set_title(f'{["cancer", "no_cancer", "other"][val_labels[i]]}', fontsize=10)
                axes[i].axis('off')
                
            except Exception as e:
                logger.warning(f"Error processing image {i}: {e}")
                axes[i].axis('off')
        
        plt.tight_layout()
        attention_path = 'model4_attention_maps.png'
        plt.savefig(attention_path, dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.save_image(attention_path, 'attention_maps.png')
    
    def generate_final_report(self, true_labels, pred_labels):
        report = classification_report(true_labels, pred_labels,
                                     target_names=['cancer', 'no_cancer', 'other_illness'],
                                     output_dict=True)
        
        logger.info("Final DeepLab → ViT Classification Report:")
        logger.info(classification_report(true_labels, pred_labels,
                                        target_names=['cancer', 'no_cancer', 'other_illness']))
        
        with open('model4_final_metrics.json', 'w') as f:
            json.dump(report, f, indent=4)
        
        final_metrics = {
            'final_precision': report['weighted avg']['precision'],
            'final_recall': report['weighted avg']['recall'],
            'final_f1': report['weighted avg']['f1-score'],
            'final_accuracy': report['accuracy']
        }
        self.logger.log(final_metrics)

def main():
    try:
        config = {
            'train_images': 'train/images',
            'train_labels': 'train/labels',
            'val_images': 'val/images',
            'val_labels': 'val/labels',
            'data_dir': '.'
        }
        
        for key, path in config.items():
            if not os.path.exists(path):
                logger.warning(f"Path does not exist: {path}")
        
        pipeline = Model4Pipeline(config)
        
        logger.info("Starting DeepLab segmentation training...")
        pipeline.train_deeplab_segmentation()
        
        logger.info("Extracting cropped regions with DeepLab...")
        cropped_images, labels = pipeline.extract_cropped_regions_deeplab()
        
        if len(cropped_images) > 0:
            logger.info(f"Successfully extracted {len(cropped_images)} images")
            
            unique, counts = np.unique(labels, return_counts=True)
            logger.info(f"Class distribution: {dict(zip(['cancer', 'no_cancer', 'other_illness'], [counts[unique == i][0] if i in unique else 0 for i in range(3)]))}")
            
            logger.info("Starting ViT classification training...")
            pipeline.train_vit_classification(cropped_images, labels)
        else:
            logger.error("No cropped images extracted, cannot proceed with classification")
        
        pipeline.logger.finish()
        logger.info("Training completed successfully!")
            
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise

if __name__ == "__main__":
    main()