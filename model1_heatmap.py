import torch
import torch.nn as nn
import torch.nn.functional as F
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
import matplotlib.cm as cm
from tqdm import tqdm
import argparse

class DeepLabSegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = smp.DeepLabV3Plus(
            encoder_name="efficientnet-b5",
            encoder_weights="imagenet",
            in_channels=3,
            classes=2  # background + tongue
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

class HeatmapGenerator:
    def __init__(self, seg_model_path, cls_model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.segmentation_model = DeepLabSegmentationModel().to(self.device)
        self.classification_model = ResNetClassifier(num_classes=3).to(self.device)
        
        self.segmentation_model.load_state_dict(torch.load(seg_model_path, map_location=self.device))
        self.classification_model.load_state_dict(torch.load(cls_model_path, map_location=self.device))
        
        self.segmentation_model.eval()
        self.classification_model.eval()
        
        target_layer = self.classification_model.resnet.layer4[-1].conv2
        self.grad_cam = GradCAM(self.classification_model, target_layer)
        
        self.seg_transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(),
            ToTensorV2()
        ])
        
        self.cls_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        self.class_names = ['cancer', 'no_cancer', 'other_illness']
    
    def get_tongue_region(self, image):
        orig_h, orig_w = image.shape[:2]
        
        augmented = self.seg_transform(image=image)
        input_tensor = augmented['image'].unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.segmentation_model(input_tensor)
            mask = torch.argmax(output, dim=1).cpu().numpy()[0]
        
        if np.sum(mask) > 0:
            y_indices, x_indices = np.where(mask == 1)
            if len(y_indices) > 0 and len(x_indices) > 0:
                y_min_512, y_max_512 = y_indices.min(), y_indices.max()
                x_min_512, x_max_512 = x_indices.min(), x_indices.max()
                
                y_min = int(y_min_512 * orig_h / 512)
                y_max = int(y_max_512 * orig_h / 512)
                x_min = int(x_min_512 * orig_w / 512)
                x_max = int(x_max_512 * orig_w / 512)
                
                padding = 10
                y_min = max(0, y_min - padding)
                y_max = min(orig_h, y_max + padding)
                x_min = max(0, x_min - padding)
                x_max = min(orig_w, x_max + padding)
                
                return (y_min, y_max, x_min, x_max), mask
        
        return None, mask
    
    def generate_heatmap_overlay(self, image_path, save_path):
        image = cv2.imread(image_path)
        if image is None:
            print(f"Cannot load image: {image_path}")
            return None, None
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]
        
        coords, seg_mask = self.get_tongue_region(image)
        
        if coords is None:
            print(f"No tongue region found in: {image_path}")
            return None, None
        
        y_min, y_max, x_min, x_max = coords
        
        cropped = image[y_min:y_max, x_min:x_max]
        
        if cropped.size == 0:
            print(f"Empty crop for: {image_path}")
            return None, None
        
        input_tensor = self.cls_transform(cropped).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.classification_model(input_tensor)
            predicted_class = torch.argmax(output, dim=1).item()
            confidence = torch.softmax(output, dim=1).max().item()
        
        cam = self.grad_cam.generate_cam(input_tensor, predicted_class)
        
        crop_h, crop_w = cropped.shape[:2]
        cam_resized = cv2.resize(cam, (crop_w, crop_h))
        
        full_heatmap = np.zeros((orig_h, orig_w), dtype=np.float32)
        full_heatmap[y_min:y_max, x_min:x_max] = cam_resized
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        axes[0, 0].imshow(image)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(image)
        seg_mask_resized = cv2.resize(seg_mask.astype(np.float32), (orig_w, orig_h))
        axes[0, 1].imshow(seg_mask_resized, alpha=0.3, cmap='jet')
        axes[0, 1].set_title('Segmentation Mask')
        axes[0, 1].axis('off')
        
        axes[1, 0].imshow(cropped)
        axes[1, 0].imshow(cam_resized, alpha=0.6, cmap='jet')
        axes[1, 0].set_title(f'Cropped + Local Heatmap\nPred: {self.class_names[predicted_class]} ({confidence:.3f})')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(image)
        axes[1, 1].imshow(full_heatmap, alpha=0.6, cmap='jet')
        axes[1, 1].set_title(f'Full Image + Heatmap\nPred: {self.class_names[predicted_class]} ({confidence:.3f})')
        axes[1, 1].axis('off')
        
        from matplotlib.patches import Rectangle
        rect = Rectangle((x_min, y_min), x_max-x_min, y_max-y_min, 
                        linewidth=2, edgecolor='red', facecolor='none')
        axes[1, 1].add_patch(rect)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return predicted_class, confidence
    
    def process_directory(self, data_dir, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
        for class_name in self.class_names:
            os.makedirs(os.path.join(output_dir, class_name), exist_ok=True)
        
        results = []
        
        for true_class_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(data_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Directory not found: {class_dir}")
                continue
            
            print(f"\nProcessing {class_name} images...")
            
            image_files = [f for f in os.listdir(class_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            for img_file in tqdm(image_files, desc=f"Processing {class_name}"):
                img_path = os.path.join(class_dir, img_file)
                
                save_filename = f"{os.path.splitext(img_file)[0]}_heatmap.png"
                save_path = os.path.join(output_dir, class_name, save_filename)
                
                pred_class, confidence = self.generate_heatmap_overlay(img_path, save_path)
                
                if pred_class is not None:
                    results.append({
                        'image': img_file,
                        'true_class': class_name,
                        'true_class_idx': true_class_idx,
                        'predicted_class': self.class_names[pred_class],
                        'predicted_class_idx': pred_class,
                        'confidence': confidence,
                        'correct': true_class_idx == pred_class
                    })
        
        import pandas as pd
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(output_dir, 'heatmap_results.csv'), index=False)
        
        if len(results) > 0:
            accuracy = df['correct'].mean()
            print(f"\nOverall Accuracy: {accuracy:.3f}")
            print("\nPer-class accuracy:")
            for class_name in self.class_names:
                class_df = df[df['true_class'] == class_name]
                if len(class_df) > 0:
                    class_acc = class_df['correct'].mean()
                    print(f"  {class_name}: {class_acc:.3f} ({len(class_df)} images)")
        
        print(f"\nHeatmaps saved to: {output_dir}")
        return results

def main():
    parser = argparse.ArgumentParser(description='Generate heatmaps for Model 1')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing class subdirectories with images')
    parser.add_argument('--seg_model', type=str, default='best_segmentation_model1.pth',
                       help='Path to segmentation model')
    parser.add_argument('--cls_model', type=str, default='best_classification_model1.pth',
                       help='Path to classification model')
    parser.add_argument('--output_dir', type=str, default='heatmap_model1',
                       help='Output directory for heatmaps')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.seg_model):
        print(f"Segmentation model not found: {args.seg_model}")
        return
    
    if not os.path.exists(args.cls_model):
        print(f"Classification model not found: {args.cls_model}")
        return
    
    generator = HeatmapGenerator(
        seg_model_path=args.seg_model,
        cls_model_path=args.cls_model,
        device=args.device
    )
    
    results = generator.process_directory(args.data_dir, args.output_dir)
    
    print("Done!")

if __name__ == "__main__":
    main()