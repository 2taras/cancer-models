import torch
import torch.nn as nn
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
import argparse
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

class Model4HeatmapGenerator:
    def __init__(self, seg_model_path, cls_model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.segmentation_model = DeepLabSegmentationModel(encoder_name='resnet50').to(self.device)
        self.classification_model = ViTClassifier(num_classes=3).to(self.device)
        
        if os.path.exists(seg_model_path):
            self.segmentation_model.load_state_dict(torch.load(seg_model_path, map_location=self.device))
            logger.info(f"Loaded segmentation model from {seg_model_path}")
        else:
            logger.error(f"Segmentation model not found: {seg_model_path}")
            raise FileNotFoundError(f"Segmentation model not found: {seg_model_path}")
        
        if os.path.exists(cls_model_path):
            self.classification_model.load_state_dict(torch.load(cls_model_path, map_location=self.device))
            logger.info(f"Loaded classification model from {cls_model_path}")
        else:
            logger.error(f"Classification model not found: {cls_model_path}")
            raise FileNotFoundError(f"Classification model not found: {cls_model_path}")
        
        self.segmentation_model.eval()
        self.classification_model.eval()
        
        self.seg_transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        self.cls_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def extract_roi_with_deeplab(self, image):
        orig_h, orig_w = image.shape[:2]
        
        augmented = self.seg_transform(image=image)
        input_tensor = augmented['image'].unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.segmentation_model(input_tensor)
            prob_mask = torch.softmax(output, dim=1)[0, 1].cpu().numpy()
            
            percentile_threshold = np.percentile(prob_mask, 70)
            fixed_threshold = 0.3
            threshold = min(fixed_threshold, percentile_threshold) if percentile_threshold > 0.1 else fixed_threshold
            
            mask = (prob_mask > threshold).astype(np.uint8)
            
            if np.sum(mask) < 50:
                threshold = np.percentile(prob_mask, 60)
                mask = (prob_mask > threshold).astype(np.uint8)
                
                if np.sum(mask) < 50:
                    threshold = np.percentile(prob_mask, 50)
                    mask = (prob_mask > threshold).astype(np.uint8)
                    
                    if np.sum(mask) < 50:
                        threshold = 0.2
                        mask = (prob_mask > threshold).astype(np.uint8)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            min_area = 50
            valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]
            
            if valid_contours:
                largest_contour = max(valid_contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                x = int(x * orig_w / 512)
                y = int(y * orig_h / 512)
                w = int(w * orig_w / 512)
                h = int(h * orig_h / 512)
                
                padding_x = max(10, w // 8)
                padding_y = max(10, h // 8)
                
                x1 = max(0, x - padding_x)
                y1 = max(0, y - padding_y)
                x2 = min(orig_w, x + w + padding_x)
                y2 = min(orig_h, y + h + padding_y)
                
                if (x2 - x1) > 15 and (y2 - y1) > 15:
                    cropped = image[y1:y2, x1:x2]
                    bbox = (x1, y1, x2, y2)
                    return cropped, bbox, mask_cleaned
        
        logger.warning("No ROI found with segmentation, using center crop as fallback")
        center_x, center_y = orig_w // 2, orig_h // 2
        crop_size = min(orig_w, orig_h) // 2
        
        x1 = max(0, center_x - crop_size // 2)
        y1 = max(0, center_y - crop_size // 2)
        x2 = min(orig_w, center_x + crop_size // 2)
        y2 = min(orig_h, center_y + crop_size // 2)
        
        cropped = image[y1:y2, x1:x2]
        bbox = (x1, y1, x2, y2)
        fallback_mask = np.zeros((512, 512), dtype=np.uint8)
        
        return cropped, bbox, fallback_mask
    
    def generate_vit_attention_map(self, cropped_image):
        if isinstance(cropped_image, np.ndarray):
            pil_image = Image.fromarray(cropped_image)
        else:
            pil_image = cropped_image
        
        input_tensor = self.cls_transform(pil_image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.classification_model.vit.vit(input_tensor, output_attentions=True)
            attentions = outputs.attentions
            
            last_attention = attentions[-1]  # [batch, heads, tokens, tokens]
            
            attention_weights = last_attention[0, :, 0, 1:].mean(dim=0)  # [num_patches]
            
            grid_size = int(np.sqrt(attention_weights.shape[0]))
            attention_map = attention_weights.reshape(grid_size, grid_size).cpu().numpy()
            
            attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
            
            logits = self.classification_model(input_tensor)
            predicted_class = torch.softmax(logits, dim=1)[0]
            predicted_idx = torch.argmax(predicted_class).item()
            confidence = predicted_class[predicted_idx].item()
        
        return attention_map, predicted_idx, confidence
    
    def scale_attention_to_original(self, attention_map, bbox, original_shape, cropped_shape):
        x1, y1, x2, y2 = bbox
        orig_h, orig_w = original_shape[:2]
        crop_h, crop_w = cropped_shape[:2]
        
        attention_resized = cv2.resize(attention_map, (crop_w, crop_h))
        
        full_attention_map = np.zeros((orig_h, orig_w), dtype=np.float32)
        
        full_attention_map[y1:y2, x1:x2] = attention_resized
        
        return full_attention_map
    
    def create_heatmap_overlay(self, original_image, attention_map, predicted_class, confidence):
        attention_normalized = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
        
        heatmap = plt.cm.jet(attention_normalized)[:, :, :3]
        heatmap = (heatmap * 255).astype(np.uint8)
        
        overlay = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)
        
        class_names = ['cancer', 'no_cancer', 'other_illness']
        text = f'{class_names[predicted_class]}: {confidence:.3f}'
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        color = (255, 255, 255)
        thickness = 2
        
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x, text_y = 10, 30
        
        cv2.rectangle(overlay, (text_x - 5, text_y - text_size[1] - 5), 
                     (text_x + text_size[0] + 5, text_y + 5), (0, 0, 0), -1)
        
        cv2.putText(overlay, text, (text_x, text_y), font, font_scale, color, thickness)
        
        return overlay, heatmap
    
    def process_single_image(self, image_path, output_dir, true_class):
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.warning(f"Could not read image: {image_path}")
                return False
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            cropped_image, bbox, seg_mask = self.extract_roi_with_deeplab(image_rgb)
            
            if cropped_image is None:
                logger.warning(f"Could not extract ROI from: {image_path}")
                return False
            
            attention_map, predicted_class, confidence = self.generate_vit_attention_map(cropped_image)
            
            full_attention_map = self.scale_attention_to_original(
                attention_map, bbox, image_rgb.shape, cropped_image.shape
            )
            
            overlay, heatmap = self.create_heatmap_overlay(
                image_rgb, full_attention_map, predicted_class, confidence
            )
            
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            
            composite = self.create_composite_visualization(
                image_rgb, cropped_image, seg_mask, attention_map, 
                full_attention_map, overlay, bbox, predicted_class, confidence, true_class
            )
            
            class_names = ['cancer', 'no_cancer', 'other_illness']
            output_path = os.path.join(output_dir, class_names[true_class], f"{base_name}_heatmap.png")
            cv2.imwrite(output_path, cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
            
            return True
            
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            return False
    
    def create_composite_visualization(self, original, cropped, seg_mask, attention_map, 
                                     full_attention_map, overlay, bbox, pred_class, confidence, true_class):
        h, w = original.shape[:2]
        
        composite = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
        
        img_with_bbox = original.copy()
        x1, y1, x2, y2 = bbox
        cv2.rectangle(img_with_bbox, (x1, y1), (x2, y2), (255, 0, 0), 2)
        composite[:h, :w] = img_with_bbox
        
        seg_mask_resized = cv2.resize(seg_mask, (w, h))
        seg_mask_colored = cv2.cvtColor(seg_mask_resized * 255, cv2.COLOR_GRAY2RGB)
        composite[:h, w:2*w] = seg_mask_colored
        
        cropped_resized = cv2.resize(cropped, (w, h))
        composite[:h, 2*w:] = cropped_resized
        
        attention_colored = plt.cm.jet(attention_map)[:, :, :3] * 255
        attention_resized = cv2.resize(attention_colored.astype(np.uint8), (w, h))
        composite[h:, :w] = attention_resized
        
        full_attention_colored = plt.cm.jet(full_attention_map)[:, :, :3] * 255
        composite[h:, w:2*w] = full_attention_colored.astype(np.uint8)
        
        composite[h:, 2*w:] = overlay
        
        class_names = ['cancer', 'no_cancer', 'other_illness']
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        color = (255, 255, 255)
        thickness = 2
        
        labels = [
            f"Original (True: {class_names[true_class]})",
            "Segmentation Mask",
            "Cropped ROI",
            "Attention on Crop",
            "Attention Full",
            f"Final (Pred: {class_names[pred_class]}, {confidence:.3f})"
        ]
        
        positions = [(10, 25), (w+10, 25), (2*w+10, 25), (10, h+25), (w+10, h+25), (2*w+10, h+25)]
        
        for label, pos in zip(labels, positions):
            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
            cv2.rectangle(composite, (pos[0]-2, pos[1]-text_size[1]-2), 
                         (pos[0]+text_size[0]+2, pos[1]+2), (0, 0, 0), -1)
            cv2.putText(composite, label, pos, font, font_scale, color, thickness)
        
        return composite

def main():
    parser = argparse.ArgumentParser(description='Generate heatmaps for Model 4 (DeepLab + ViT)')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing class subdirectories with images')
    parser.add_argument('--seg_model', type=str, default='best_deeplab_model4.pth',
                       help='Path to DeepLab segmentation model')
    parser.add_argument('--cls_model', type=str, default='best_vit_classification_model4.pth',
                       help='Path to ViT classification model')
    parser.add_argument('--output_dir', type=str, default='heatmap_model4',
                       help='Output directory for heatmaps')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    class_names = ['cancer', 'no_cancer', 'other_illness']
    for class_name in class_names:
        os.makedirs(os.path.join(args.output_dir, class_name), exist_ok=True)
    
    try:
        heatmap_generator = Model4HeatmapGenerator(
            args.seg_model, args.cls_model, args.device
        )
    except Exception as e:
        logger.error(f"Failed to initialize heatmap generator: {e}")
        return
    
    total_processed = 0
    total_success = 0
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(args.data_dir, class_name)
        
        if not os.path.exists(class_dir):
            logger.warning(f"Class directory not found: {class_dir}")
            continue
        
        image_files = [f for f in os.listdir(class_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        logger.info(f"Processing {len(image_files)} images from {class_name}")
        
        for img_file in tqdm(image_files, desc=f'Processing {class_name}'):
            img_path = os.path.join(class_dir, img_file)
            total_processed += 1
            
            success = heatmap_generator.process_single_image(
                img_path, args.output_dir, class_idx
            )
            
            if success:
                total_success += 1
    
    logger.info(f"Processing completed: {total_success}/{total_processed} images successfully processed")
    logger.info(f"Heatmaps saved to: {args.output_dir}")

if __name__ == "__main__":
    main()