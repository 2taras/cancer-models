import torch
import torch.nn as nn
import torchvision.transforms as transforms
from transformers import ViTForImageClassification
from ultralytics import YOLO
import cv2
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
import argparse
import logging
from tqdm import tqdm
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

class Model3HeatmapGenerator:
    def __init__(self, yolo_model_path, vit_model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        try:
            self.yolo_model = YOLO(yolo_model_path)
            logger.info(f"YOLO model loaded from: {yolo_model_path}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise
        
        try:
            self.vit_model = ViTClassifier(num_classes=3).to(self.device)
            
            if os.path.exists(vit_model_path):
                checkpoint = torch.load(vit_model_path, map_location=self.device)
                self.vit_model.load_state_dict(checkpoint)
                self.vit_model.eval()
                logger.info(f"ViT model loaded from: {vit_model_path}")
            else:
                logger.error(f"ViT model file not found: {vit_model_path}")
                raise FileNotFoundError(f"ViT model file not found: {vit_model_path}")
                
        except Exception as e:
            logger.error(f"Failed to load ViT model: {e}")
            raise
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.class_names = ['cancer', 'no_cancer', 'other_illness']
    
    def get_yolo_segmentation(self, image_path):
        try:
            results = self.yolo_model(image_path, conf=0.25, verbose=False)
            
            image = cv2.imread(image_path)
            if image is None:
                return None, None, None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            for result in results:
                if result.masks is not None and len(result.masks.data) > 0:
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
                        
                        crop_coords = (x_min, y_min, x_max, y_max)
                        return image, cropped, crop_coords
            
            return image, image, (0, 0, image.shape[1], image.shape[0])
            
        except Exception as e:
            logger.warning(f"Error in YOLO segmentation for {image_path}: {e}")
            image = cv2.imread(image_path)
            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                return image, image, (0, 0, image.shape[1], image.shape[0])
            return None, None, None
    
    def get_vit_attention_map(self, cropped_image):
        try:
            if isinstance(cropped_image, np.ndarray):
                if cropped_image.max() <= 1.0:
                    cropped_image = (cropped_image * 255).astype(np.uint8)
                pil_img = Image.fromarray(cropped_image)
            else:
                pil_img = cropped_image
            
            input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.vit_model.vit.vit(input_tensor, output_attentions=True)
                attentions = outputs.attentions
                
                last_attention = attentions[-1]  # [batch_size, num_heads, seq_len, seq_len]
                
                attention_weights = last_attention[0, :, 0, 1:].mean(dim=0)  # [num_patches]
                
                grid_size = int(np.sqrt(attention_weights.shape[0]))
                attention_map = attention_weights.reshape(grid_size, grid_size).cpu().numpy()
                
                attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
                
                prediction_outputs = self.vit_model(input_tensor)
                predicted_class = torch.argmax(prediction_outputs, dim=1).item()
                confidence = torch.softmax(prediction_outputs, dim=1).max().item()
                
                return attention_map, predicted_class, confidence
                
        except Exception as e:
            logger.error(f"Error in ViT attention map generation: {e}")
            return None, None, None
    
    def scale_attention_to_original(self, attention_map, cropped_shape, original_shape, crop_coords):
        x_min, y_min, x_max, y_max = crop_coords
        crop_h, crop_w = cropped_shape[:2]
        orig_h, orig_w = original_shape[:2]
        
        attention_resized = cv2.resize(attention_map, (crop_w, crop_h))
        
        full_attention = np.zeros((orig_h, orig_w), dtype=np.float32)
        
        full_attention[y_min:y_max, x_min:x_max] = attention_resized
        
        return full_attention
    
    def generate_heatmap_visualization(self, original_image, attention_map, predicted_class, confidence, save_path):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        im1 = axes[1].imshow(attention_map, cmap='jet')
        axes[1].set_title('Attention Map')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        
        axes[2].imshow(original_image)
        axes[2].imshow(attention_map, alpha=0.6, cmap='jet')
        axes[2].set_title(f'Overlay\nPred: {self.class_names[predicted_class]}\nConf: {confidence:.3f}')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def process_single_image(self, image_path, output_dir, true_class_idx):
        try:
            original_image, cropped_image, crop_coords = self.get_yolo_segmentation(image_path)
            
            if original_image is None or cropped_image is None:
                logger.warning(f"Failed to process image: {image_path}")
                return None
            
            attention_map, predicted_class, confidence = self.get_vit_attention_map(cropped_image)
            
            if attention_map is None:
                logger.warning(f"Failed to get attention map for: {image_path}")
                return None
            
            full_attention_map = self.scale_attention_to_original(
                attention_map, cropped_image.shape, original_image.shape, crop_coords
            )
            
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            true_class_name = self.class_names[true_class_idx]
            pred_class_name = self.class_names[predicted_class]
            
            filename = f"{base_name}_true-{true_class_name}_pred-{pred_class_name}_conf-{confidence:.3f}.png"
            save_path = os.path.join(output_dir, true_class_name, filename)
            
            self.generate_heatmap_visualization(
                original_image, full_attention_map, predicted_class, confidence, save_path
            )
            
            logger.info(f"Processed: {image_path} -> {save_path}")
            
            return {
                'image_path': image_path,
                'true_class': true_class_name,
                'predicted_class': pred_class_name,
                'confidence': confidence,
                'save_path': save_path
            }
            
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            return None
    
    def generate_heatmaps_for_dataset(self, data_dir, output_dir):
        results = []
        
        for class_name in self.class_names:
            os.makedirs(os.path.join(output_dir, class_name), exist_ok=True)
        
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(data_dir, class_name)
            
            if not os.path.exists(class_dir):
                logger.warning(f"Class directory not found: {class_dir}")
                continue
            
            image_files = [f for f in os.listdir(class_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            logger.info(f"Processing {len(image_files)} images in class '{class_name}'")
            
            for img_file in tqdm(image_files, desc=f"Processing {class_name}"):
                img_path = os.path.join(class_dir, img_file)
                result = self.process_single_image(img_path, output_dir, class_idx)
                
                if result:
                    results.append(result)
        
        self.save_statistics(results, output_dir)
        
        return results
    
    def save_statistics(self, results, output_dir):
        if not results:
            logger.warning("No results to save statistics")
            return
        
        stats = {
            'total_processed': len(results),
            'by_true_class': {},
            'by_predicted_class': {},
            'accuracy_by_class': {},
            'overall_accuracy': 0
        }
        
        correct_predictions = 0
        
        for class_name in self.class_names:
            stats['by_true_class'][class_name] = 0
            stats['by_predicted_class'][class_name] = 0
            stats['accuracy_by_class'][class_name] = {'correct': 0, 'total': 0}
        
        for result in results:
            true_class = result['true_class']
            pred_class = result['predicted_class']
            
            stats['by_true_class'][true_class] += 1
            stats['by_predicted_class'][pred_class] += 1
            
            stats['accuracy_by_class'][true_class]['total'] += 1
            
            if true_class == pred_class:
                correct_predictions += 1
                stats['accuracy_by_class'][true_class]['correct'] += 1
        
        stats['overall_accuracy'] = correct_predictions / len(results) if results else 0
        
        for class_name in self.class_names:
            total = stats['accuracy_by_class'][class_name]['total']
            correct = stats['accuracy_by_class'][class_name]['correct']
            stats['accuracy_by_class'][class_name]['accuracy'] = correct / total if total > 0 else 0
        
        stats_path = os.path.join(output_dir, 'heatmap_statistics.json')
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=4)
        
        results_path = os.path.join(output_dir, 'detailed_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        logger.info("=== Heatmap Generation Statistics ===")
        logger.info(f"Total images processed: {stats['total_processed']}")
        logger.info(f"Overall accuracy: {stats['overall_accuracy']:.3f}")
        
        for class_name in self.class_names:
            acc = stats['accuracy_by_class'][class_name]['accuracy']
            total = stats['accuracy_by_class'][class_name]['total']
            logger.info(f"{class_name}: {acc:.3f} ({total} images)")

def main():
    parser = argparse.ArgumentParser(description='Generate heatmaps for Model 3 (YOLO + ViT)')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing class subdirectories with images')
    parser.add_argument('--yolo_model', type=str, default='runs/segment/yolo_seg_final/weights/best.pt',
                       help='Path to YOLO segmentation model')
    parser.add_argument('--vit_model', type=str, default='best_vit_model3.pth',
                       help='Path to ViT classification model')
    parser.add_argument('--output_dir', type=str, default='heatmap_model3',
                       help='Output directory for heatmaps')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.yolo_model):
        logger.error(f"YOLO model file not found: {args.yolo_model}")
        return
    
    if not os.path.exists(args.vit_model):
        logger.error(f"ViT model file not found: {args.vit_model}")
        return
    
    if not os.path.exists(args.data_dir):
        logger.error(f"Data directory not found: {args.data_dir}")
        return
    
    try:
        heatmap_generator = Model3HeatmapGenerator(
            yolo_model_path=args.yolo_model,
            vit_model_path=args.vit_model,
            device=args.device
        )
    except Exception as e:
        logger.error(f"Failed to initialize heatmap generator: {e}")
        return
    
    logger.info("Starting heatmap generation...")
    results = heatmap_generator.generate_heatmaps_for_dataset(args.data_dir, args.output_dir)
    
    logger.info(f"Heatmap generation completed. Results saved to: {args.output_dir}")
    logger.info(f"Total images processed: {len(results)}")

if __name__ == "__main__":
    main()