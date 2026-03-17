# A Deep Learning Algorithm for Early Tongue Cancer Diagnosis

## Description

This repository accompanies the manuscript *A Deep Learning Algorithm for Early Tongue Cancer Diagnosis*. It contains experimental Python pipelines for tongue image analysis with two-stage deep learning models. Each pipeline combines a segmentation or detection stage that isolates the tongue region with a classification stage that predicts one of three classes:

- `cancer`
- `no_cancer`
- `other_illness`

The codebase also includes dataset preparation utilities, model profiling scripts, and heatmap generation scripts for visual inspection of trained models.

## Manuscript Information

- Title: *A Deep Learning Algorithm for Early Tongue Cancer Diagnosis*
- Status: PeerJ manuscript under revision
- Section: Artificial Intelligence, Computer Vision and Natural Language Processing
- Corresponding author: Sergey Vartanov (`svartanov@hse.ru`)

Authors:

- Sergey Vartanov
- Maxim Shkurnikov
- Taras Epifantsev
- Artem Fatkulin
- Alexander Chekmarev
- Anton Zhiyanov
- Ivan Semenov
- Larisa Bolotina
- Anna Gishyan
- Vsevolod Galkin
- Sergey Kravtsov
- Alexander Tonevitsky

## Repository Contents

### Training and orchestration

- `train_all_models.py`: top-level runner for training one model or all models sequentially
- `deeplabv3_efficientnet_resnet18.py`: Model 1
- `yolo_resnet18.py`: Model 2
- `yolo_vit.py`: Model 3
- `deeplab_vit.py`: Model 4
- `yolo_yolo.py`: Model 5

### Dataset preparation

- `organize_real_data.py`: prepares segmentation train/validation folders from raw `images/` and `labels/`
- `make_flat_dataset.py`: exports a flatter dataset package
- `restore_from_flat_dataset.py`: reconstructs a dataset from a flat package
- `config.py`: shared configuration and default paths

### Profiling and analysis

- `infer_params_model1.py` to `infer_params_model5.py`: parameter count, memory, FLOPs, and inference-time reporting
- `model1_heatmap.py` to `model5_heatmap.py`: heatmap generation for trained models
- `mem_graph.py`: memory/performance graph utility

## Dataset Information

The study dataset described in the manuscript contains 1,487 retrospective clinical tongue photographs collected at the Branch of the Oncology Center No. 1 of the S.S. Yudin City Clinical Hospital, Moscow Department of Health.

Class distribution used in the study:

- `cancer`: 662 images
- `no_cancer` / healthy tongue: 675 images
- `other_illness`: 150 images

Dataset notes:

- all images were stored in JPG format
- image quality control excluded blurry, duplicated, intraoperative, stained, and black-and-white photographs
- malignant cases were biopsy-confirmed
- tongue regions for the segmentation/detection stage were manually annotated by oncologists

Ethics statement:

- all patients or their legal representatives provided written informed consent
- the study protocol was approved by the Commission for Ethical Assessment of Empirical Research Projects, Faculty of Biology and Biotechnology, HSE University
- approval identifier: Protocol `#2.19-09/140125-1`
- approval date: January 14, 2025

The repository expects two related data organizations.

### 1. Raw segmentation annotations

For preparing segmentation training data, place the raw files in:

```text
images/
labels/
```

- `images/` should contain input tongue photographs in `.jpg`, `.jpeg`, or `.png`
- `labels/` should contain YOLO-format `.txt` annotation files with matching basenames

Running `organize_real_data.py` creates:

```text
segmentation_data/
  train/
    images/
    labels/
  val/
    images/
    labels/
```

### 2. Classification folders

For the classification stage, the repository expects class folders at the dataset root:

```text
cancer/
no_cancer/
other_illness/
```

These directories should contain the classification images for the corresponding classes.

## Code Information

The repository implements five model variants:

1. Model 1: DeepLabV3Plus with EfficientNet-B5 encoder, followed by ResNet18 classification
2. Model 2: YOLO segmentation, followed by ResNet18 classification
3. Model 3: YOLO segmentation, followed by ViT classification
4. Model 4: DeepLabV3Plus segmentation, followed by ViT classification
5. Model 5: YOLO segmentation, followed by YOLO classification

The profiling scripts do not perform clinical inference on user images. They estimate or measure computational properties such as parameter counts, memory usage, FLOPs, and inference speed for each model family.

## Requirements

- Python 3
- PyTorch and Torchvision
- Ultralytics YOLO
- `segmentation-models-pytorch`
- Hugging Face `transformers`
- OpenCV
- Albumentations
- scikit-learn
- NumPy, pandas
- matplotlib, seaborn
- Weights & Biases
- `fvcore`

Install the dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage Instructions

### 1. Prepare the dataset

If you have raw segmentation annotations in `images/` and `labels/`, run:

```bash
python organize_real_data.py
```

This script:

- finds matching image/label pairs
- creates `segmentation_data/train/...` and `segmentation_data/val/...`
- checks the classification folders
- creates `yolo_segmentation_config.yaml`

### 2. Configure data paths

The repository currently contains hard-coded default paths in `config.py`. Before training, update the paths for your machine or pass a custom base directory when using `train_all_models.py`.

Example:

```bash
python train_all_models.py model1 --data_path /path/to/dataset
python train_all_models.py all --data_path /path/to/dataset
```

### 3. Train the models

Train a single model:

```bash
python train_all_models.py model3 --data_path /path/to/dataset
```

Train all models sequentially:

```bash
python train_all_models.py all --data_path /path/to/dataset
```

Available model names:

- `model1`
- `model2`
- `model3`
- `model4`
- `model5`
- `all`

### 4. Run computational profiling

Example:

```bash
python infer_params_model1.py --device cuda --output model1_report.json
python infer_params_model5.py --device cpu --benchmark-runs 20
```

### 5. Generate heatmaps

Each heatmap script requires a data directory and trained model weights.

Examples:

```bash
python model1_heatmap.py --data_dir /path/to/dataset
python model3_heatmap.py --data_dir /path/to/dataset
python model5_heatmap.py --data_dir /path/to/dataset
```

The scripts expose additional arguments for custom model-weight paths and output directories.

### 6. Export or restore a flat dataset package

```bash
python make_flat_dataset.py --input /path/to/dataset --output flat_dataset
python restore_from_flat_dataset.py --input flat_dataset --output restored_dataset
```

## Methodology

The overall workflow is:

1. Build or load a segmentation model
2. Train the segmentation stage using annotated tongue images
3. Extract the tongue region from the predicted or annotated mask
4. Train a classification model on the cropped tongue region
5. Evaluate model size, memory usage, FLOPs, and inference speed
6. Generate heatmaps for qualitative inspection of trained models

Study-level training and modeling details reported in the manuscript:

- five two-stage pipelines were compared
- tongue localization used either DeepLabV3Plus-based segmentation or YOLO-based detection/segmentation
- classification used either ResNet18, ViT, or YOLO classification heads depending on the pipeline
- segmentation/localization inputs were resized to `512x512` or `640x640` depending on the model family
- classification inputs were resized to `224x224`
- transfer learning was used for the backbone models
- data augmentation included random rotations, flips, brightness/contrast adjustment, color jitter, and ImageNet normalization
- optimization was based on AdamW
- the manuscript reports use of CosineAnnealingWarmRestarts and ReduceLROnPlateau for learning-rate scheduling
- classification used cross-entropy with label smoothing
- segmentation used a combined cross-entropy and Dice loss

This repository is intended as a research code snapshot for comparative experiments across five tongue-localization and classification model combinations.

## Notes for Reproducibility

- Several scripts rely on pretrained weights that may be downloaded automatically, including `yolo11n-seg.pt`, `yolo11n-cls.pt`, torchvision pretrained models, and Hugging Face ViT weights.
- Some configuration defaults in `config.py` still point to author-specific absolute paths and should be adapted before use on another system.
- The repository does not currently include unit tests or a continuous integration workflow.

## Citations

If you use this repository in academic work, please cite the associated manuscript.

```text
Vartanov S, Shkurnikov M, Epifantsev T, Fatkulin A, Chekmarev A,
Zhiyanov A, Semenov I, Bolotina L, Gishyan A, Galkin V, Kravtsov S,
Tonevitsky A. A Deep Learning Algorithm for Early Tongue Cancer
Diagnosis. PeerJ. Manuscript under revision.
```

Repository URL:

- [https://github.com/2taras/cancer-models](https://github.com/2taras/cancer-models)

## License

The source code in this repository is released under the MIT License. See [LICENSE](LICENSE).

The MIT License applies to the code only. It does not automatically grant rights to reuse:

- clinical images or derived datasets
- consent forms or ethics documents
- manuscript text, figures, or tables
- third-party pretrained weights or external resources

## Contribution Guidelines

This repository is primarily a research artifact accompanying a manuscript. If contributions are needed, coordinate changes with the maintainers and document any updates to:

- dataset assumptions
- training configuration
- pretrained weight dependencies
- evaluation and profiling settings
