import argparse
import torch
import cv2
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
from ultralytics import YOLO
import logging
from tqdm import tqdm
from pathlib import Path
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Model5HeatmapGenerator:
    def __init__(self, seg_model_path, cls_model_path, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        try:
            self.segmentation_model = YOLO(seg_model_path)
            self.classification_model = YOLO(cls_model_path)
            logger.info(f"Loaded segmentation model from {seg_model_path}")
            logger.info(f"Loaded classification model from {cls_model_path}")
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
        
        self.categories = ['cancer', 'no_cancer', 'other_illness']
    
    def extract_region_from_mask(self, image, mask):
        try:
            mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
            mask_binary = (mask_resized > 0.5).astype(np.uint8) * 255
            
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None, None
            
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) < 500:
                return None, None
            
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            padding = 20
            x_orig, y_orig = x, y
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image.shape[1] - x, w + 2 * padding)
            h = min(image.shape[0] - y, h + 2 * padding)
            
            cropped = image[y:y+h, x:x+w]
            bbox = (x, y, w, h)
            
            return cropped if cropped.size > 0 and min(cropped.shape[:2]) > 64 else None, bbox
        except:
            return None, None
    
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
            bbox = (x1, y1, x2-x1, y2-y1)
            
            return cropped if cropped.size > 0 and min(cropped.shape[:2]) > 64 else None, bbox
        except:
            return None, None
    
    def create_classification_heatmap(self, cropped_image, prediction_confidence):
        try:
            hsv = cv2.cvtColor(cropped_image, cv2.COLOR_RGB2HSV)
            
            lower_pink = np.array([0, 30, 50])
            upper_pink = np.array([20, 255, 255])
            lower_red = np.array([160, 30, 50])
            upper_red = np.array([180, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower_pink, upper_pink)
            mask2 = cv2.inRange(hsv, lower_red, upper_red)
            color_mask = cv2.bitwise_or(mask1, mask2)
            
            attention_map = color_mask.astype(np.float32) / 255.0
            
            attention_map = cv2.GaussianBlur(attention_map, (15, 15), 0)
            
            attention_map = attention_map * prediction_confidence
            
            h, w = attention_map.shape
            y, x = np.ogrid[:h, :w]
            center_mask = np.exp(-((x - w/2)**2 + (y - h/2)**2) / (min(h, w)/3)**2)
            attention_map = attention_map * 0.7 + center_mask * 0.3 * prediction_confidence
            
            if attention_map.max() > 0:
                attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
            
            return attention_map
            
        except Exception as e:
            logger.warning(f"Error creating classification heatmap: {e}")
            h, w = cropped_image.shape[:2]
            y, x = np.ogrid[:h, :w]
            center_y, center_x = h // 2, w // 2
            attention_map = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (min(h, w)/3)**2)
            return attention_map * prediction_confidence
    
    def map_heatmap_to_original(self, original_image, heatmap, bbox):
        try:
            x, y, w, h = bbox
            original_heatmap = np.zeros(original_image.shape[:2], dtype=np.float32)
            
            heatmap_resized = cv2.resize(heatmap, (w, h))
            
            original_heatmap[y:y+h, x:x+w] = heatmap_resized
            
            return original_heatmap
            
        except Exception as e:
            logger.warning(f"Error mapping heatmap to original: {e}")
            return np.zeros(original_image.shape[:2], dtype=np.float32)
    
    def generate_heatmap_for_image(self, image_path):
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.warning(f"Could not load image: {image_path}")
                return None, None, None
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            original_image = image_rgb.copy()
            
            seg_results = self.segmentation_model(image_path, conf=0.1, verbose=False)
            
            cropped_region = None
            bbox = None
            
            if seg_results and len(seg_results) > 0:
                result = seg_results[0]
                if hasattr(result, 'masks') and result.masks is not None:
                    masks = result.masks.data.cpu().numpy()
                    for mask in masks:
                        cropped, bbox = self.extract_region_from_mask(image_rgb, mask)
                        if cropped is not None:
                            cropped_region = cropped
                            break
            
            if cropped_region is None:
                cropped_region, bbox = self.extract_region_simple(image_rgb)
            
            if cropped_region is None:
                logger.warning(f"Could not extract region from {image_path}")
                return None, None, None
            
            temp_path = "temp_cropped.jpg"
            cv2.imwrite(temp_path, cv2.cvtColor(cropped_region, cv2.COLOR_RGB2BGR))
            
            cls_results = self.classification_model(temp_path, verbose=False)
            
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            if not cls_results or len(cls_results) == 0:
                logger.warning(f"No classification results for {image_path}")
                return None, None, None
            
            result = cls_results[0]
            if not hasattr(result, 'probs') or result.probs is None:
                logger.warning(f"No probabilities in classification results for {image_path}")
                return None, None, None
            
            pred_label = result.probs.top1
            confidence = result.probs.top1conf.item()
            pred_name = self.categories[pred_label]
            
            cropped_heatmap = self.create_classification_heatmap(cropped_region, confidence)
            
            original_heatmap = self.map_heatmap_to_original(original_image, cropped_heatmap, bbox)
            
            prediction_info = {
                'predicted_class': pred_name,
                'confidence': confidence,
                'predicted_index': pred_label
            }
            
            return original_image, original_heatmap, prediction_info
            
        except Exception as e:
            logger.error(f"Error generating heatmap for {image_path}: {e}")
            return None, None, None
    
    def save_heatmap_visualization(self, original_image, heatmap, prediction_info, output_path):
        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(original_image)
            axes[0].set_title('Original Image', fontsize=12)
            axes[0].axis('off')
            
            axes[1].imshow(heatmap, cmap='jet')
            axes[1].set_title(f'Heatmap\n{prediction_info["predicted_class"]}\nConf: {prediction_info["confidence"]:.3f}', fontsize=12)
            axes[1].axis('off')
            
            axes[2].imshow(original_image)
            axes[2].imshow(heatmap, alpha=0.6, cmap='jet')
            axes[2].set_title(f'Overlay\n{prediction_info["predicted_class"]}\nConf: {prediction_info["confidence"]:.3f}', fontsize=12)
            axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.debug(f"Saved heatmap visualization to {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving heatmap visualization: {e}")
    
    def generate_heatmaps_for_dataset(self, data_dir, output_dir):
        logger.info(f"Generating heatmaps for dataset in {data_dir}")
        
        for category in self.categories:
            os.makedirs(os.path.join(output_dir, category), exist_ok=True)
        
        total_processed = 0
        total_success = 0
        results_summary = {category: {'total': 0, 'success': 0, 'failed': 0} for category in self.categories}
        
        for category in self.categories:
            category_dir = os.path.join(data_dir, category)
            
            if not os.path.exists(category_dir):
                logger.warning(f"Category directory not found: {category_dir}")
                continue
            
            image_files = [f for f in os.listdir(category_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            logger.info(f"Processing {len(image_files)} images in category: {category}")
            
            for image_file in tqdm(image_files, desc=f"Processing {category}"):
                image_path = os.path.join(category_dir, image_file)
                output_path = os.path.join(output_dir, category, f"heatmap_{image_file}")
                
                total_processed += 1
                results_summary[category]['total'] += 1
                
                original_image, heatmap, prediction_info = self.generate_heatmap_for_image(image_path)
                
                if original_image is not None and heatmap is not None and prediction_info is not None:
                    self.save_heatmap_visualization(original_image, heatmap, prediction_info, output_path)
                    total_success += 1
                    results_summary[category]['success'] += 1
                else:
                    results_summary[category]['failed'] += 1
                    logger.warning(f"Failed to process {image_path}")
        
        summary_path = os.path.join(output_dir, 'generation_summary.json')
        summary_data = {
            'total_processed': total_processed,
            'total_success': total_success,
            'success_rate': total_success / total_processed if total_processed > 0 else 0,
            'by_category': results_summary
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary_data, f, indent=4)
        
        logger.info(f"Heatmap generation completed!")
        logger.info(f"Total processed: {total_processed}")
        logger.info(f"Total success: {total_success}")
        logger.info(f"Success rate: {summary_data['success_rate']:.2%}")
        logger.info(f"Results saved to: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Generate heatmaps for Model 5 (YOLO → YOLO)')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing class subdirectories with images')
    parser.add_argument('--seg_model', type=str, default='runs/segment/yolo_seg_final/weights/best.pt',
                       help='Path to segmentation YOLO model (.pt file)')
    parser.add_argument('--cls_model', type=str, default='runs/classify/yolo_cls_final/weights/best.pt',
                       help='Path to classification YOLO model (.pt file)')
    parser.add_argument('--output_dir', type=str, default='heatmap_model5',
                       help='Output directory for heatmaps')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        logger.error(f"Data directory not found: {args.data_dir}")
        return
    
    if not os.path.exists(args.seg_model):
        logger.error(f"Segmentation model not found: {args.seg_model}")
        return
    
    if not os.path.exists(args.cls_model):
        logger.error(f"Classification model not found: {args.cls_model}")
        return
    
    categories = ['cancer', 'no_cancer', 'other_illness']
    found_categories = []
    
    for category in categories:
        category_dir = os.path.join(args.data_dir, category)
        if os.path.exists(category_dir):
            image_count = len([f for f in os.listdir(category_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            if image_count > 0:
                found_categories.append(category)
                logger.info(f"Found {image_count} images in {category}")
    
    if not found_categories:
        logger.error("No valid category directories with images found!")
        logger.error("Expected structure: data_dir/cancer/, data_dir/no_cancer/, data_dir/other_illness/")
        return
    
    try:
        heatmap_generator = Model5HeatmapGenerator(
            seg_model_path=args.seg_model,
            cls_model_path=args.cls_model,
            device=args.device
        )
        
        heatmap_generator.generate_heatmaps_for_dataset(
            data_dir=args.data_dir,
            output_dir=args.output_dir
        )
        
        logger.info("Heatmap generation completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during heatmap generation: {e}")
        raise

if __name__ == "__main__":
    main()