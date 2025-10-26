#!/usr/bin/env python3
import argparse
import sys
import os
import logging
from datetime import datetime
from config import get_config, update_data_paths

def setup_logging(log_file=None):
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    logger.handlers.clear()
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"training_log_{timestamp}.log"
    
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger, log_file

def train_model1(config):
    logger = logging.getLogger(__name__)
    logger.info("Starting Model 1: DeepLabV3Plus + EfficientNet-B5 → ResNet18")
    
    try:
        from deeplabv3_efficientnet_resnet18 import main as model1_main
        model1_main()
        logger.info("Model 1 training completed successfully")
    except Exception as e:
        logger.error(f"Model 1 training failed: {e}")
        logger.exception("Full traceback:")
        raise

def train_model2(config):
    logger = logging.getLogger(__name__)
    logger.info("Starting Model 2: YOLO → ResNet18")
    
    try:
        from yolo_resnet18 import main as model2_main
        model2_main()
        logger.info("Model 2 training completed successfully")
    except Exception as e:
        logger.error(f"Model 2 training failed: {e}")
        logger.exception("Full traceback:")
        raise

def train_model3(config):
    logger = logging.getLogger(__name__)
    logger.info("Starting Model 3: YOLO → ViT")
    
    try:
        from yolo_vit import main as model3_main
        model3_main()
        logger.info("Model 3 training completed successfully")
    except Exception as e:
        logger.error(f"Model 3 training failed: {e}")
        logger.exception("Full traceback:")
        raise

def train_model4(config):
    logger = logging.getLogger(__name__)
    logger.info("Starting Model 4: DeepLab → ViT")
    
    try:
        from deeplab_vit import main as model4_main
        model4_main()
        logger.info("Model 4 training completed successfully")
    except Exception as e:
        logger.error(f"Model 4 training failed: {e}")
        logger.exception("Full traceback:")
        raise

def train_model5(config):
    logger = logging.getLogger(__name__)
    logger.info("Starting Model 5: YOLO → YOLO")
    
    try:
        from yolo_yolo import main as model5_main
        model5_main()
        logger.info("Model 5 training completed successfully")
    except Exception as e:
        logger.error(f"Model 5 training failed: {e}")
        logger.exception("Full traceback:")
        raise

def main():
    parser = argparse.ArgumentParser(description='Train tongue analysis models')
    parser.add_argument('model', nargs='?', choices=['model1', 'model2', 'model3', 'model4', 'model5', 'all'], 
                       default='all', help='Model to train (default: all)')
    parser.add_argument('--data_path', type=str, default='/home/taras/hdd/taras/models',
                       help='Base path to data directory')
    parser.add_argument('--wandb_project', type=str, default='tongue-analysis',
                       help='Wandb project name')
    parser.add_argument('--log_file', type=str, default=None,
                       help='Path to log file (default: auto-generated with timestamp)')
    parser.add_argument('--log_dir', type=str, default='logs',
                       help='Directory to store log files (default: logs)')
    
    args = parser.parse_args()
    
    if args.log_file is None and args.log_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.log_file = os.path.join(args.log_dir, f"training_log_{timestamp}.log")
    
    logger, log_file_path = setup_logging(args.log_file)
    
    logger.info("=" * 80)
    logger.info("TONGUE ANALYSIS MODELS TRAINING STARTED")
    logger.info("=" * 80)
    logger.info(f"Log file: {log_file_path}")
    logger.info(f"Model to train: {args.model}")
    logger.info(f"Data path: {args.data_path}")
    logger.info(f"Wandb project: {args.wandb_project}")
    
    if args.data_path:
        update_data_paths(args.data_path)
        logger.info(f"Updated data paths to: {args.data_path}")
    
    config = get_config('model1')
    required_dirs = [
        config['data_dir'],
        os.path.join(config['data_dir'], 'cancer'),
        os.path.join(config['data_dir'], 'no_cancer')
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_path)
            logger.warning(f"Directory not found: {dir_path}")
    
    if missing_dirs:
        logger.error(f"Missing {len(missing_dirs)} required directories. Please check data paths.")
    
    training_functions = {
        'model1': train_model1,
        'model2': train_model2,
        'model3': train_model3,
        'model4': train_model4,
        'model5': train_model5
    }
    
    results = {
        'successful': [],
        'failed': []
    }
    
    if args.model == 'all':
        logger.info("Training all models sequentially...")
        logger.info("-" * 60)
        
        for model_name in ['model1', 'model2', 'model3', 'model4', 'model5']:
            logger.info(f"\nStarting {model_name}...")
            try:
                config = get_config(model_name)
                training_functions[model_name](config)
                results['successful'].append(model_name)
                logger.info(f"{model_name} training completed successfully")
            except Exception as e:
                results['failed'].append((model_name, str(e)))
                logger.error(f"{model_name} training failed: {e}")
                logger.info(f"Continuing with next model...")
                continue
    else:
        logger.info(f"Training {args.model}...")
        logger.info("-" * 60)
        
        try:
            config = get_config(args.model)
            training_functions[args.model](config)
            results['successful'].append(args.model)
            logger.info(f"{args.model} training completed successfully")
        except Exception as e:
            results['failed'].append((args.model, str(e)))
            logger.error(f"{args.model} training failed: {e}")
            sys.exit(1)
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING SUMMARY")
    logger.info("=" * 80)
    
    if results['successful']:
        logger.info(f"Successfully trained models: {', '.join(results['successful'])}")
    
    if results['failed']:
        logger.info(f"Failed models:")
        for model_name, error in results['failed']:
            logger.info(f"   - {model_name}: {error}")
    
    logger.info(f"\nFull logs saved to: {log_file_path}")
    logger.info("Training process completed!")
    
    if results['failed']:
        sys.exit(1)

if __name__ == "__main__":
    main()