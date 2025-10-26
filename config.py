import os
import torch


BASE_CONFIG = {
    
    'train_images': '/home/taras/hdd/taras/models/train/images',  
    'train_labels': '/home/taras/hdd/taras/models/train/labels',  
    'val_images': '/home/taras/hdd/taras/models/val/images',      
    'val_labels': '/home/taras/hdd/taras/models/val/labels',      
    'data_dir': '/home/taras/hdd/taras/models',                   
    
    'batch_size': 16,
    'num_epochs': 100,
    'learning_rate': 1e-4,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    
    'num_classes': 3,  # cancer, no_cancer, other_illness
    'image_size': 224,
    
    'wandb_project': 'tongue-analysis',
    'wandb_entity': None,
}

MODEL_CONFIGS = {
    'model1': {
        **BASE_CONFIG,
        'model_name': 'DeepLabV3Plus + EfficientNet-B5 → ResNet18',
        'wandb_run_name': 'deeplab-efficientnet-resnet18',
        'segmentation_epochs': 80,
        'classification_epochs': 60,
    },
    
    'model2': {
        **BASE_CONFIG,
        'model_name': 'YOLO → ResNet18',
        'wandb_run_name': 'yolo-resnet18',
        'yolo_epochs': 100,
        'classification_epochs': 50,
    },
    
    'model3': {
        **BASE_CONFIG,
        'model_name': 'YOLO → ViT',
        'wandb_run_name': 'yolo-vit',
        'yolo_epochs': 100,
        'classification_epochs': 60,
    },
    
    'model4': {
        **BASE_CONFIG,
        'model_name': 'DeepLab → ViT',
        'wandb_run_name': 'deeplab-vit',
        'segmentation_epochs': 80,
        'classification_epochs': 70,
    },
    
    'model5': {
        **BASE_CONFIG,
        'model_name': 'YOLO → YOLO',
        'wandb_run_name': 'yolo-yolo',
        'yolo_epochs': 120,
    }
}

def get_config(model_name):
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Model {model_name} not found. Available models: {list(MODEL_CONFIGS.keys())}")
    return MODEL_CONFIGS[model_name]

def update_data_paths(base_path):
    for model_config in MODEL_CONFIGS.values():
        model_config['train_images'] = os.path.join(base_path, 'train', 'images')
        model_config['train_labels'] = os.path.join(base_path, 'train', 'labels')
        model_config['val_images'] = os.path.join(base_path, 'val', 'images')
        model_config['val_labels'] = os.path.join(base_path, 'val', 'labels')
        model_config['data_dir'] = base_path

REAL_DATA_CONFIG = {
    'segmentation_train_images': '/home/taras/hdd/taras/models/segmentation_data/train/images',
    'segmentation_train_labels': '/home/taras/hdd/taras/models/segmentation_data/train/labels',
    'segmentation_val_images': '/home/taras/hdd/taras/models/segmentation_data/val/images',
    'segmentation_val_labels': '/home/taras/hdd/taras/models/segmentation_data/val/labels',
    'classification_data_dir': '/home/taras/hdd/taras/models',
}

for model_name, config in MODEL_CONFIGS.items():
    if model_name in ['model1', 'model2', 'model4']:
        config['train_images'] = REAL_DATA_CONFIG['segmentation_train_images']
        config['train_labels'] = REAL_DATA_CONFIG['segmentation_train_labels']
        config['val_images'] = REAL_DATA_CONFIG['segmentation_val_images']
        config['val_labels'] = REAL_DATA_CONFIG['segmentation_val_labels']
    
    config['data_dir'] = REAL_DATA_CONFIG['classification_data_dir']

FIXED_CONFIG = {
    'batch_size': 2,
    'num_workers': 1,
    'pin_memory': False,
    
    'use_offline_models': True,
    
    'segmentation_train_images': '/home/taras/hdd/taras/models/segmentation_data/train/images',
    'segmentation_train_labels': '/home/taras/hdd/taras/models/segmentation_data/train/labels',
    'segmentation_val_images': '/home/taras/hdd/taras/models/segmentation_data/val/images',
    'segmentation_val_labels': '/home/taras/hdd/taras/models/segmentation_data/val/labels',
    
    'classification_data_dir': '/home/taras/hdd/taras/models',
}

for model_name, config in MODEL_CONFIGS.items():
    config.update(FIXED_CONFIG)
    
    if model_name in ['model1', 'model2', 'model4']:
        config['train_images'] = FIXED_CONFIG['segmentation_train_images']
        config['train_labels'] = FIXED_CONFIG['segmentation_train_labels']
        config['val_images'] = FIXED_CONFIG['segmentation_val_images']
        config['val_labels'] = FIXED_CONFIG['segmentation_val_labels']

REAL_DATA_CONFIG = {
    'segmentation_train_images': '/home/taras/hdd/taras/models/segmentation_data/train/images',
    'segmentation_train_labels': '/home/taras/hdd/taras/models/segmentation_data/train/labels',
    'segmentation_val_images': '/home/taras/hdd/taras/models/segmentation_data/val/images',
    'segmentation_val_labels': '/home/taras/hdd/taras/models/segmentation_data/val/labels',
    
    'classification_data_dir': '/home/taras/hdd/taras/models',
}

for model_name, config in MODEL_CONFIGS.items():
    if model_name in ['model1', 'model2', 'model4']:
        config['train_images'] = REAL_DATA_CONFIG['segmentation_train_images']
        config['train_labels'] = REAL_DATA_CONFIG['segmentation_train_labels']
        config['val_images'] = REAL_DATA_CONFIG['segmentation_val_images']
        config['val_labels'] = REAL_DATA_CONFIG['segmentation_val_labels']
    
    config['data_dir'] = REAL_DATA_CONFIG['classification_data_dir']
