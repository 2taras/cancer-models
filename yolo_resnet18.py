import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet18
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
import yaml
import shutil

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

class ResNetClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.resnet = resnet18(pretrained=True)
        
        for param in self.resnet.parameters():
            param.requires_grad = False
        
        for param in self.resnet.layer4.parameters():
            param.requires_grad = True
        for param in self.resnet.fc.parameters():
            param.requires_grad = True
        
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.resnet.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)

class Model2Pipeline:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        wandb.init(project="tongue-analysis", name="yolo-resnet18-fixed")
        
        self.yolo_model = YOLO('yolo11n-seg.pt')
        self.classification_model = ResNetClassifier(num_classes=3).to(self.device)
        
        self.yolo_dir = 'yolo_model2_dataset'
        self.weights_dir = 'model2_weights'
        os.makedirs(self.weights_dir, exist_ok=True)
        
        self.find_data_paths()
        
    def find_data_paths(self):
        self.class_dirs = {}
        possible_classes = ['cancer', 'no_cancer', 'other_illness']
        
        for class_name in possible_classes:
            class_path = os.path.join(self.config.get('data_dir', '.'), class_name)
            if os.path.exists(class_path):
                self.class_dirs[class_name] = class_path
                logger.info(f"Found class directory: {class_path}")
        
        if not self.class_dirs:
            logger.error("No class directories found!")
            raise FileNotFoundError("No class directories found")
        
        logger.info(f"Found {len(self.class_dirs)} class directories")
    
    def convert_bbox_to_polygon(self, bbox_coords):
        if len(bbox_coords) < 4:
            return None
        
        x_center, y_center, width, height = bbox_coords
        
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
        
        return [x1, y1, x2, y2, x3, y3, x4, y4]
    
    def prepare_yolo_dataset(self):
        if os.path.exists(self.yolo_dir):
            shutil.rmtree(self.yolo_dir)
        
        os.makedirs(f'{self.yolo_dir}/train/images', exist_ok=True)
        os.makedirs(f'{self.yolo_dir}/train/labels', exist_ok=True)
        os.makedirs(f'{self.yolo_dir}/val/images', exist_ok=True)
        os.makedirs(f'{self.yolo_dir}/val/labels', exist_ok=True)
        
        all_images = []
        for class_name, class_dir in self.class_dirs.items():
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    all_images.append(os.path.join(class_dir, img_name))
        
        if not all_images:
            logger.error("No images found in class directories")
            raise FileNotFoundError("No images found")
        
        train_imgs, val_imgs = train_test_split(all_images, test_size=0.2, random_state=42)
        
        for img_list, split in [(train_imgs, 'train'), (val_imgs, 'val')]:
            for img_path in img_list:
                img_name = os.path.basename(img_path)
                dst_img = f'{self.yolo_dir}/{split}/images/{img_name}'
                shutil.copy2(img_path, dst_img)
                
                label_name = os.path.splitext(img_name)[0] + '.txt'
                dst_label = f'{self.yolo_dir}/{split}/labels/{label_name}'
                
                bbox_coords = [0.5, 0.5, 0.85, 0.85]
                polygon = self.convert_bbox_to_polygon(bbox_coords)
                
                if polygon:
                    with open(dst_label, 'w') as f:
                        polygon_str = ' '.join([f'{coord:.6f}' for coord in polygon])
                        f.write(f'0 {polygon_str}\n')
        
        yaml_config = {
            'path': os.path.abspath(self.yolo_dir),
            'train': 'train/images',
            'val': 'val/images',
            'nc': 1,
            'names': ['tongue']
        }
        
        config_path = f'{self.yolo_dir}/config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(yaml_config, f)
        
        logger.info(f"YOLO dataset prepared: {len(train_imgs)} train, {len(val_imgs)} val images")
        
        sample_labels = os.listdir(f'{self.yolo_dir}/train/labels')[:3]
        logger.info("Sample polygon labels:")
        for label_file in sample_labels:
            with open(os.path.join(f'{self.yolo_dir}/train/labels', label_file), 'r') as f:
                logger.info(f"  {label_file}: {f.read().strip()}")
        
        return config_path
    
    def train_yolo_segmentation(self):
        try:
            config_path = self.prepare_yolo_dataset()
            
            results = self.yolo_model.train(
                data=config_path,
                epochs=500,
                imgsz=640,
                batch=self.config.get('batch_size', 8),
                name='yolo_model2_seg',
                patience=500,
                save=True,
                plots=True,
                device=self.device,
                verbose=True,
                val=True,
                augment=True,
                cos_lr=True,
                close_mosaic=50
            )
            
            possible_paths = [
                'runs/segment/yolo_model2_seg/weights/best.pt',
                'runs/segment/yolo_model2_seg/weights/last.pt',
                'runs/segment/yolo_model2_seg2/weights/best.pt',
                'runs/segment/yolo_model2_seg3/weights/best.pt'
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    self.yolo_model = YOLO(path)
                    self.yolo_weights_path = path
                    logger.info(f"YOLO model loaded from: {path}")
                    return True
            
            logger.error("No trained YOLO weights found!")
            return False
            
        except Exception as e:
            logger.error(f"YOLO training failed: {e}")
            return False
    
    def extract_cropped_regions_yolo(self):
        cropped_images = []
        labels = []
        
        categories = ['cancer', 'no_cancer', 'other_illness']
        
        for cat_idx, category in enumerate(categories):
            if category not in self.class_dirs:
                continue
                
            cat_dir = self.class_dirs[category]
            
            for img_name in tqdm(os.listdir(cat_dir), desc=f'Processing {category}'):
                if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                    
                img_path = os.path.join(cat_dir, img_name)
                
                try:
                    image = cv2.imread(img_path)
                    if image is None:
                        continue
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    results = self.yolo_model(img_path, conf=0.25, verbose=False)
                    
                    cropped = None
                    for result in results:
                        if result.masks is not None and len(result.masks.data) > 0:
                            mask = result.masks.data[0].cpu().numpy()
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
                                break
                        elif result.boxes is not None and len(result.boxes) > 0:
                            box = result.boxes[0]
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            
                            padding = 20
                            x1 = max(0, x1 - padding)
                            y1 = max(0, y1 - padding)
                            x2 = min(image.shape[1], x2 + padding)
                            y2 = min(image.shape[0], y2 + padding)
                            
                            cropped = image[y1:y2, x1:x2]
                            break
                    
                    if cropped is None or cropped.size == 0:
                        h, w = image.shape[:2]
                        crop_size = min(h, w) // 2
                        center_x, center_y = w // 2, h // 2
                        x1 = max(0, center_x - crop_size // 2)
                        y1 = max(0, center_y - crop_size // 2)
                        x2 = min(w, center_x + crop_size // 2)
                        y2 = min(h, center_y + crop_size // 2)
                        cropped = image[y1:y2, x1:x2]
                    
                    if cropped is not None and cropped.size > 0 and min(cropped.shape[:2]) > 32:
                        cropped_images.append(cropped)
                        labels.append(cat_idx)
                        
                except Exception as e:
                    logger.warning(f"Error processing {img_path}: {e}")
                    continue
        
        logger.info(f'Extracted {len(cropped_images)} cropped regions')
        return cropped_images, labels
    
    def generate_attention_maps(self, val_images, val_labels):
        self.classification_model.eval()
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        gradients = []
        activations = []
        
        def save_gradient(module, grad_input, grad_output):
            gradients.append(grad_output[0])
        
        def save_activation(module, input, output):
            activations.append(output)
        
        target_layer = self.classification_model.resnet.layer4[-1].conv2
        target_layer.register_forward_hook(save_activation)
        target_layer.register_backward_hook(save_gradient)
        
        num_samples = min(8, len(val_images))
        fig, axes = plt.subplots(2, num_samples, figsize=(20, 10))
        
        for i in range(num_samples):
            gradients.clear()
            activations.clear()
            
            if isinstance(val_images[i], np.ndarray):
                orig_img = val_images[i]
                if orig_img.max() <= 1.0:
                    orig_img = (orig_img * 255).astype(np.uint8)
                pil_img = Image.fromarray(orig_img)
            else:
                pil_img = val_images[i]
                orig_img = np.array(pil_img)
            
            input_tensor = transform(pil_img).unsqueeze(0).to(self.device)
            input_tensor.requires_grad_()
            
            output = self.classification_model(input_tensor)
            predicted_class = output.argmax(dim=1).item()
            
            self.classification_model.zero_grad()
            output[0, predicted_class].backward(retain_graph=True)
            
            if gradients and activations:
                grad = gradients[0]
                act = activations[0]
                
                weights = torch.mean(grad, dim=(2, 3), keepdim=True)
                
                cam = torch.sum(weights * act, dim=1, keepdim=True)
                cam = torch.relu(cam)
                
                cam = cam.squeeze().cpu().detach().numpy()
                cam = cv2.resize(cam, (224, 224))
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            else:
                cam = np.zeros((224, 224))
            
            orig_resized = cv2.resize(orig_img, (224, 224))
            axes[0, i].imshow(orig_resized)
            axes[0, i].set_title(f'Original - {["cancer", "no_cancer", "other"][val_labels[i]]}')
            axes[0, i].axis('off')
            
            axes[1, i].imshow(orig_resized)
            axes[1, i].imshow(cam, alpha=0.6, cmap='jet')
            axes[1, i].set_title(f'Grad-CAM - Pred: {["cancer", "no_cancer", "other"][predicted_class]}')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{self.weights_dir}/model2_attention_maps.png', dpi=300, bbox_inches='tight')
        wandb.log({"attention_maps": wandb.Image(f'{self.weights_dir}/model2_attention_maps.png')})
        plt.close()
        
        logger.info("Grad-CAM attention maps generated and saved")
    
    def train_classification(self, cropped_images, labels):
        if len(cropped_images) == 0:
            logger.error("No cropped images available for classification training")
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
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        train_dataset = ClassificationDataset(train_images, train_labels, train_transform)
        val_dataset = ClassificationDataset(val_images, val_labels, val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
        
        resnet_params = []
        fc_params = []
        
        for name, param in self.classification_model.named_parameters():
            if 'fc' in name:
                fc_params.append(param)
            else:
                resnet_params.append(param)
        
        optimizer = optim.AdamW([
            {'params': resnet_params, 'lr': 1e-5},
            {'params': fc_params, 'lr': 1e-4}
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
            
            logger.info(f'Classification Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
            
            if val_acc > best_acc:
                best_acc = val_acc
                patience_counter = 0
                
                torch.save(self.classification_model.state_dict(), 
                          f'{self.weights_dir}/best_classification_model2.pth')
                
                cm = confusion_matrix(all_labels, all_preds)
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                           xticklabels=['cancer', 'no_cancer', 'other_illness'],
                           yticklabels=['cancer', 'no_cancer', 'other_illness'])
                plt.title('Confusion Matrix - YOLO → ResNet18')
                plt.savefig(f'{self.weights_dir}/confusion_matrix_model2.png', dpi=300, bbox_inches='tight')
                wandb.log({"confusion_matrix": wandb.Image(f'{self.weights_dir}/confusion_matrix_model2.png')})
                plt.close()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f'Early stopping at epoch {epoch+1}')
                    break
        
        logger.info(f'Best classification accuracy: {best_acc:.2f}%')
        
        self.generate_attention_maps(val_images, val_labels)
        
        self.generate_final_report(all_labels, all_preds)
    
    def generate_final_report(self, true_labels, pred_labels):
        report = classification_report(true_labels, pred_labels,
                                     target_names=['cancer', 'no_cancer', 'other_illness'],
                                     output_dict=True)
        
        logger.info("Final Classification Report:")
        logger.info(classification_report(true_labels, pred_labels,
                                        target_names=['cancer', 'no_cancer', 'other_illness']))
        
        with open(f'{self.weights_dir}/model2_metrics.json', 'w') as f:
            json.dump(report, f, indent=4)
        
        wandb.log({
            'final_precision': report['weighted avg']['precision'],
            'final_recall': report['weighted avg']['recall'],
            'final_f1': report['weighted avg']['f1-score']
        })

def main():
    config = {
        'data_dir': '/home/taras/hdd/taras/models',
        'yolo_epochs': 25,
        'batch_size': 8
    }
    
    pipeline = Model2Pipeline(config)
    
    try:
        logger.info("Starting YOLO segmentation training...")
        if not pipeline.train_yolo_segmentation():
            logger.error("YOLO training failed")
            return
        
        logger.info("Extracting cropped regions with YOLO...")
        cropped_images, labels = pipeline.extract_cropped_regions_yolo()
        
        if len(cropped_images) == 0:
            logger.error("No cropped images extracted")
            return
        
        logger.info("Starting ResNet18 classification training...")
        pipeline.train_classification(cropped_images, labels)
        
        logger.info("Model 2 training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in Model 2 training: {e}")
        raise
    finally:
        wandb.finish()

if __name__ == "__main__":
    main()