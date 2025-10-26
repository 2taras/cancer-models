import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet18
from ultralytics import YOLO
import cv2
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
import argparse
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

class Model2HeatmapGenerator:
    def __init__(self, yolo_model_path, cls_model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.yolo_model = YOLO(yolo_model_path)
        logger.info(f"YOLO model loaded from: {yolo_model_path}")
        
        self.classification_model = ResNetClassifier(num_classes=3).to(self.device)
        self.classification_model.load_state_dict(torch.load(cls_model_path, map_location=self.device))
        self.classification_model.eval()
        
        for param in self.classification_model.parameters():
            if param.requires_grad:
                param.requires_grad_(True)
        
        logger.info(f"Classification model loaded from: {cls_model_path}")
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        self.class_names = ['cancer', 'no_cancer', 'other_illness']
        
    def extract_tongue_region(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            return None, None, None
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        results = self.yolo_model(image_path, conf=0.25, verbose=False)
        
        cropped = None
        crop_coords = None
        
        for result in results:
            if result.masks is not None and len(result.masks.data) > 0:
                mask = result.masks.data[0].cpu().numpy()
                mask_resized = cv2.resize(mask, (image_rgb.shape[1], image_rgb.shape[0]))
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                
                y_indices, x_indices = np.where(mask_binary == 1)
                if len(y_indices) > 0 and len(x_indices) > 0:
                    y_min, y_max = y_indices.min(), y_indices.max()
                    x_min, x_max = x_indices.min(), x_indices.max()
                    
                    h, w = image_rgb.shape[:2]
                    padding = 20
                    y_min = max(0, y_min - padding)
                    y_max = min(h, y_max + padding)
                    x_min = max(0, x_min - padding)
                    x_max = min(w, x_max + padding)
                    
                    cropped = image_rgb[y_min:y_max, x_min:x_max]
                    crop_coords = (x_min, y_min, x_max, y_max)
                    break
            elif result.boxes is not None and len(result.boxes) > 0:
                box = result.boxes[0]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                
                padding = 20
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(image_rgb.shape[1], x2 + padding)
                y2 = min(image_rgb.shape[0], y2 + padding)
                
                cropped = image_rgb[y1:y2, x1:x2]
                crop_coords = (x1, y1, x2, y2)
                break
        
        if cropped is None or cropped.size == 0:
            h, w = image_rgb.shape[:2]
            crop_size = min(h, w) // 2
            center_x, center_y = w // 2, h // 2
            x1 = max(0, center_x - crop_size // 2)
            y1 = max(0, center_y - crop_size // 2)
            x2 = min(w, center_x + crop_size // 2)
            y2 = min(h, center_y + crop_size // 2)
            cropped = image_rgb[y1:y2, x1:x2]
            crop_coords = (x1, y1, x2, y2)
        
        return image_rgb, cropped, crop_coords
    
    def generate_gradcam(self, cropped_image):
        if cropped_image is None or cropped_image.size == 0:
            return None, None
        
        if isinstance(cropped_image, np.ndarray):
            cropped_pil = Image.fromarray(cropped_image)
        else:
            cropped_pil = cropped_image
        
        input_tensor = self.transform(cropped_pil).unsqueeze(0).to(self.device)
        input_tensor.requires_grad_(True)
        
        gradients = None
        activations = None
        
        def save_gradient(grad):
            nonlocal gradients
            gradients = grad
        
        def save_activation(module, input, output):
            nonlocal activations
            activations = output
        
        target_layer = self.classification_model.resnet.layer4
        handle_forward = target_layer.register_forward_hook(save_activation)
        
        try:
            with torch.set_grad_enabled(True):
                output = self.classification_model(input_tensor)
                predicted_class = output.argmax(dim=1).item()
                confidence = torch.softmax(output, dim=1)[0, predicted_class].item()
                
                if activations is not None:
                    activations.register_hook(save_gradient)
                
                self.classification_model.zero_grad()
                score = output[0, predicted_class]
                score.backward()
                
                if gradients is not None and activations is not None:
                    grads = gradients.detach()
                    acts = activations.detach()
                    
                    weights = torch.mean(grads, dim=(2, 3), keepdim=True)
                    
                    cam = torch.sum(weights * acts, dim=1, keepdim=True)
                    cam = torch.relu(cam)
                    
                    cam = cam.squeeze().cpu().numpy()
                    
                    if cam.size == 0:
                        logger.warning("Empty CAM generated")
                        return None, (predicted_class, confidence)
                    
                    if cam.max() > cam.min():
                        cam = (cam - cam.min()) / (cam.max() - cam.min())
                    else:
                        cam = np.ones_like(cam) * 0.5
                    
                    if cam.ndim == 2:
                        cam_resized = cv2.resize(cam, (cropped_image.shape[1], cropped_image.shape[0]))
                    else:
                        logger.warning(f"Unexpected CAM dimensions: {cam.shape}")
                        return None, (predicted_class, confidence)
                    
                    return cam_resized, (predicted_class, confidence)
                else:
                    logger.warning("No gradients or activations captured")
                    return None, (predicted_class, confidence)
                    
        except Exception as e:
            logger.error(f"Error in Grad-CAM generation: {e}")
            return None, None
        finally:
            handle_forward.remove()
    
    def scale_heatmap_to_original(self, heatmap, crop_coords, original_shape):
        if heatmap is None:
            return np.zeros(original_shape[:2])
        
        x1, y1, x2, y2 = crop_coords
        h_orig, w_orig = original_shape[:2]
        
        full_heatmap = np.zeros((h_orig, w_orig))
        
        crop_h, crop_w = y2 - y1, x2 - x1
        if crop_h > 0 and crop_w > 0:
            heatmap_resized = cv2.resize(heatmap, (crop_w, crop_h))
            full_heatmap[y1:y2, x1:x2] = heatmap_resized
        
        return full_heatmap
    
    def create_overlay_image(self, original_image, heatmap, alpha=0.6):
        if original_image.max() > 1:
            original_normalized = original_image.astype(np.float32) / 255.0
        else:
            original_normalized = original_image.astype(np.float32)
        
        heatmap_colored = plt.cm.jet(heatmap)[:, :, :3]
        
        blended = (1 - alpha) * original_normalized + alpha * heatmap_colored
        blended = np.clip(blended, 0, 1)
        
        return (blended * 255).astype(np.uint8)
    
    def process_single_image(self, image_path, output_dir):
        try:
            original_image, cropped_image, crop_coords = self.extract_tongue_region(image_path)
            
            if original_image is None:
                logger.warning(f"Could not load image: {image_path}")
                return None
            
            if cropped_image is None or min(cropped_image.shape[:2]) < 32:
                logger.warning(f"Could not extract valid tongue region: {image_path}")
                return None
            
            heatmap, prediction = self.generate_gradcam(cropped_image)
            
            if prediction is None:
                logger.warning(f"Could not generate prediction for: {image_path}")
                return None
            
            predicted_class, confidence = prediction
            class_name = self.class_names[predicted_class]
            
            if heatmap is not None:
                full_heatmap = self.scale_heatmap_to_original(heatmap, crop_coords, original_image.shape)
            else:
                full_heatmap = np.zeros(original_image.shape[:2])
                logger.warning(f"No heatmap generated for {image_path}, using empty heatmap")
            
            class_output_dir = os.path.join(output_dir, class_name)
            os.makedirs(class_output_dir, exist_ok=True)
            
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            
            axes[0].imshow(original_image)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            axes[1].imshow(cropped_image)
            axes[1].set_title('Detected Tongue Region')
            axes[1].axis('off')
            
            if heatmap is not None:
                axes[2].imshow(cropped_image)
                axes[2].imshow(heatmap, alpha=0.6, cmap='jet')
                axes[2].set_title('Grad-CAM on Cropped Region')
            else:
                axes[2].imshow(cropped_image)
                axes[2].set_title('Cropped Region (No Heatmap)')
            axes[2].axis('off')
            
            overlay_image = self.create_overlay_image(original_image, full_heatmap)
            axes[3].imshow(overlay_image)
            axes[3].set_title(f'Full Overlay\nPred: {class_name} ({confidence:.3f})')
            axes[3].axis('off')
            
            plt.tight_layout()
            
            combined_path = os.path.join(class_output_dir, f"{image_name}_combined.png")
            plt.savefig(combined_path, dpi=200, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Processed {image_path} -> {class_name} ({confidence:.3f})")
            return {
                'image_path': image_path,
                'predicted_class': class_name,
                'confidence': confidence,
                'output_path': combined_path
            }
            
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            return None
    
    def process_directory(self, data_dir, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
        class_dirs = {}
        for class_name in self.class_names:
            class_path = os.path.join(data_dir, class_name)
            if os.path.exists(class_path):
                class_dirs[class_name] = class_path
                logger.info(f"Found class directory: {class_path}")
        
        if not class_dirs:
            logger.error("No class directories found!")
            return
        
        results = []
        total_images = 0
        
        for class_dir in class_dirs.values():
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    total_images += 1
        
        progress_bar = tqdm(total=total_images, desc="Processing images")
        
        for true_class, class_dir in class_dirs.items():
            for img_name in os.listdir(class_dir):
                if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                
                img_path = os.path.join(class_dir, img_name)
                result = self.process_single_image(img_path, output_dir)
                
                if result:
                    result['true_class'] = true_class
                    results.append(result)
                
                progress_bar.update(1)
        
        progress_bar.close()
        
        self.generate_summary(results, output_dir)
        
        logger.info(f"Processing completed. Results saved in: {output_dir}")
    
    def generate_summary(self, results, output_dir):
        if not results:
            return
        
        prediction_counts = {}
        correct_predictions = 0
        
        for result in results:
            pred_class = result['predicted_class']
            true_class = result['true_class']
            
            if pred_class not in prediction_counts:
                prediction_counts[pred_class] = 0
            prediction_counts[pred_class] += 1
            
            if pred_class == true_class:
                correct_predictions += 1
        
        accuracy = correct_predictions / len(results) if results else 0
        
        summary = {
            'total_images': len(results),
            'accuracy': accuracy,
            'prediction_counts': prediction_counts,
            'class_names': self.class_names
        }
        
        import json
        with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=4)
        
        logger.info(f"Summary: {len(results)} images processed, accuracy: {accuracy:.3f}")
        logger.info(f"Predictions: {prediction_counts}")

def main():
    parser = argparse.ArgumentParser(description='Generate heatmaps for Model 2')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing class subdirectories with images')
    parser.add_argument('--yolo_model', type=str, default='runs/segment/yolo_model2_seg/weights/best.pt',
                       help='Path to YOLO segmentation model')
    parser.add_argument('--cls_model', type=str, default='model2_weights/best_classification_model2.pth',
                       help='Path to ResNet18 classification model')
    parser.add_argument('--output_dir', type=str, default='heatmap_model2',
                       help='Output directory for heatmaps')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.yolo_model):
        logger.error(f"YOLO model not found: {args.yolo_model}")
        return
    
    if not os.path.exists(args.cls_model):
        logger.error(f"Classification model not found: {args.cls_model}")
        return
    
    if not os.path.exists(args.data_dir):
        logger.error(f"Data directory not found: {args.data_dir}")
        return
    
    generator = Model2HeatmapGenerator(
        yolo_model_path=args.yolo_model,
        cls_model_path=args.cls_model,
        device=args.device
    )
    
    generator.process_directory(args.data_dir, args.output_dir)

if __name__ == "__main__":
    main()