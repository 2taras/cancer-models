import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet18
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
import logging
import wandb
from tqdm import tqdm
import json
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class DeepLabSegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = smp.DeepLabV3Plus(
            encoder_name="efficientnet-b5",
            encoder_weights="imagenet",
            in_channels=3,
            classes=2
        )
    
    def forward(self, x):
        return self.model(x)

class ResNetClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.resnet = resnet18(pretrained=True)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
    
    def forward(self, x):
        return self.resnet(x)

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        def forward_hook(module, input, output):
            self.activations = output
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor, class_idx):
        self.model.eval()
        output = self.model(input_tensor)
        
        self.model.zero_grad()
        class_loss = output[0, class_idx]
        class_loss.backward(retain_graph=True)
        
        gradients = self.gradients[0]
        activations = self.activations[0]
        
        weights = torch.mean(gradients, dim=(1, 2))
        cam = torch.sum(weights.unsqueeze(1).unsqueeze(2) * activations, dim=0)
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam

class Model1Pipeline:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        wandb.init(project="tongue-analysis", name="deeplabv3-efficientnet-resnet18")
        
        self.segmentation_model = DeepLabSegmentationModel().to(self.device)
        self.classification_model = ResNetClassifier(num_classes=3).to(self.device)
        
        self.grad_cam = None
    
    def setup_gradcam(self):
        target_layer = self.classification_model.resnet.layer4[-1].conv2
        self.grad_cam = GradCAM(self.classification_model, target_layer)
    
    def generate_attention_maps(self, val_images, val_labels):
        if self.grad_cam is None:
            self.setup_gradcam()
        
        self.classification_model.eval()
        
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        num_samples = min(8, len(val_images))
        fig, axes = plt.subplots(2, num_samples, figsize=(20, 10))
        
        class_names = ['cancer', 'no_cancer', 'other_illness']
        
        for i in range(num_samples):
            if isinstance(val_images[i], np.ndarray):
                orig_img = val_images[i]
                if orig_img.max() <= 1.0:
                    orig_img = (orig_img * 255).astype(np.uint8)
            else:
                orig_img = np.array(val_images[i])
            
            input_tensor = transform(orig_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.classification_model(input_tensor)
                predicted_class = torch.argmax(output, dim=1).item()
                confidence = torch.softmax(output, dim=1).max().item()
            
            cam = self.grad_cam.generate_cam(input_tensor, predicted_class)
            cam_resized = cv2.resize(cam, (224, 224))
            
            orig_resized = cv2.resize(orig_img, (224, 224))
            axes[0, i].imshow(orig_resized)
            axes[0, i].set_title(f'Original - True: {class_names[val_labels[i]]}\nPred: {class_names[predicted_class]} ({confidence:.2f})')
            axes[0, i].axis('off')
            
            axes[1, i].imshow(orig_resized)
            axes[1, i].imshow(cam_resized, alpha=0.6, cmap='jet')
            axes[1, i].set_title('Grad-CAM Attention')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.savefig('model1_attention_maps.png', dpi=300, bbox_inches='tight')
        wandb.log({"attention_maps": wandb.Image('model1_attention_maps.png')})
        plt.close()
    
    def train_segmentation(self):
        train_transform = A.Compose([
            A.Resize(512, 512),
            A.RandomRotate90(),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(),
            ToTensorV2()
        ])
        
        val_transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(),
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
        
        train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=2, pin_memory=False)
        val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=2, pin_memory=False)
        
        optimizer = optim.AdamW(self.segmentation_model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
        
        best_iou = 0
        for epoch in range(500):
            self.segmentation_model.train()
            train_loss = 0
            for images, masks in tqdm(train_loader, desc=f'Epoch {epoch+1}/500'):
                images, masks = images.to(self.device), masks.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.segmentation_model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            self.segmentation_model.eval()
            val_loss = 0
            iou_scores = []
            
            with torch.no_grad():
                for images, masks in val_loader:
                    images, masks = images.to(self.device), masks.to(self.device)
                    outputs = self.segmentation_model(images)
                    loss = criterion(outputs, masks)
                    val_loss += loss.item()
                    
                    pred_masks = torch.argmax(outputs, dim=1)
                    iou = self.calculate_iou(pred_masks, masks)
                    iou_scores.extend(iou)
            
            avg_iou = np.mean(iou_scores)
            scheduler.step(val_loss)
            
            wandb.log({
                'seg_train_loss': train_loss/len(train_loader),
                'seg_val_loss': val_loss/len(val_loader),
                'seg_iou': avg_iou,
                'seg_lr': optimizer.param_groups[0]['lr']
            })
            
            logger.info(f'Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, '
                       f'Val Loss: {val_loss/len(val_loader):.4f}, IoU: {avg_iou:.4f}')
            
            if avg_iou > best_iou:
                best_iou = avg_iou
                torch.save(self.segmentation_model.state_dict(), 'best_segmentation_model1.pth')
        
        logger.info(f'Best segmentation IoU: {best_iou:.4f}')
    
    def extract_cropped_regions(self):
        self.segmentation_model.load_state_dict(torch.load('best_segmentation_model1.pth'))
        self.segmentation_model.eval()
        
        cropped_images = []
        labels = []
        
        categories = ['cancer', 'no_cancer', 'other_illness']
        for cat_idx, category in enumerate(categories):
            cat_dir = os.path.join(self.config['data_dir'], category)
            if not os.path.exists(cat_dir):
                continue
                
            for img_name in os.listdir(cat_dir):
                if not img_name.endswith(('.jpg', '.png', '.jpeg')):
                    continue
                    
                img_path = os.path.join(cat_dir, img_name)
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                transform = A.Compose([
                    A.Resize(512, 512),
                    A.Normalize(),
                    ToTensorV2()
                ])
                
                augmented = transform(image=image)
                input_tensor = augmented['image'].unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    output = self.segmentation_model(input_tensor)
                    mask = torch.argmax(output, dim=1).cpu().numpy()[0]
                
                if np.sum(mask) > 0:
                    y_indices, x_indices = np.where(mask == 1)
                    if len(y_indices) > 0 and len(x_indices) > 0:
                        y_min, y_max = y_indices.min(), y_indices.max()
                        x_min, x_max = x_indices.min(), x_indices.max()
                        
                        orig_h, orig_w = image.shape[:2]
                        y_min = int(y_min * orig_h / 512)
                        y_max = int(y_max * orig_h / 512)
                        x_min = int(x_min * orig_w / 512)
                        x_max = int(x_max * orig_w / 512)
                        
                        cropped = image[y_min:y_max, x_min:x_max]
                        if cropped.size > 0:
                            cropped_images.append(cropped)
                            labels.append(cat_idx)
        
        logger.info(f'Extracted {len(cropped_images)} cropped regions')
        return cropped_images, labels
    
    def train_classification(self, cropped_images, labels):
        from sklearn.model_selection import train_test_split
        train_images, val_images, train_labels, val_labels = train_test_split(
            cropped_images, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        train_dataset = ClassificationDataset(train_images, train_labels, train_transform)
        val_dataset = ClassificationDataset(val_images, val_labels, val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        optimizer = optim.AdamW(self.classification_model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
        
        best_acc = 0
        for epoch in range(500):
            self.classification_model.train()
            train_loss = 0
            correct = 0
            total = 0
            
            for images, labels_batch in tqdm(train_loader, desc=f'Classification Epoch {epoch+1}/500'):
                images, labels_batch = images.to(self.device), labels_batch.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.classification_model(images)
                loss = criterion(outputs, labels_batch)
                loss.backward()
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
            scheduler.step(val_loss)
            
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
                torch.save(self.classification_model.state_dict(), 'best_classification_model1.pth')
                
                cm = confusion_matrix(all_labels, all_preds)
                plt.figure(figsize=(8, 6))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=['cancer', 'no_cancer', 'other_illness'],
                           yticklabels=['cancer', 'no_cancer', 'other_illness'])
                plt.title('Confusion Matrix - DeepLabV3Plus+EfficientNet-B5 → ResNet18')
                plt.savefig('confusion_matrix_model1.png')
                wandb.log({"confusion_matrix": wandb.Image('confusion_matrix_model1.png')})
                plt.close()
        
        logger.info(f'Best classification accuracy: {best_acc:.2f}%')
        
        self.generate_attention_maps(val_images, val_labels)
        
        self.generate_final_report(all_labels, all_preds)
    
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
    
    def generate_final_report(self, true_labels, pred_labels):
        report = classification_report(true_labels, pred_labels, 
                                     target_names=['cancer', 'no_cancer', 'other_illness'],
                                     output_dict=True)
        
        logger.info("Final Classification Report:")
        logger.info(classification_report(true_labels, pred_labels, 
                                        target_names=['cancer', 'no_cancer', 'other_illness']))
        
        with open('model1_metrics.json', 'w') as f:
            json.dump(report, f, indent=4)
        
        wandb.log({
            'final_precision': report['weighted avg']['precision'],
            'final_recall': report['weighted avg']['recall'],
            'final_f1': report['weighted avg']['f1-score']
        })

def main():
    from config import get_config
    config = get_config('model1')
    
    pipeline = Model1Pipeline(config)
    
    logger.info("Starting segmentation training...")
    pipeline.train_segmentation()
    
    logger.info("Extracting cropped regions...")
    cropped_images, labels = pipeline.extract_cropped_regions()
    
    logger.info("Starting classification training...")
    pipeline.train_classification(cropped_images, labels)
    
    wandb.finish()

if __name__ == "__main__":
    main()