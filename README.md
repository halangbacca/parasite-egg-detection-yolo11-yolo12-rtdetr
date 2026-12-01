# Parasite Egg Detection with YOLO11, YOLO12, YOLO26 and RT-DETR

Research materials for a master's study on the automatic detection and classification of intestinal parasite eggs using deep learning. The study compares the predictive performance of 17 object detection models on the Chula-ParasiteEgg-11 dataset and investigates the internal stability of the YOLO11 family through five-fold cross-validation.

This repository contains documented experimental notebooks, recorded training and evaluation configurations, environment metadata and archived numerical results. The focus is the experimental object detection workflow, rather than the web or mobile application implementations. The materials are intended to support transparency, traceability and reproduction of the research procedures.

## Dataset

The study uses the public **Chula-ParasiteEgg-11** dataset:

- Dataset DOI: [10.21227/vyh8-4h71](https://doi.org/10.21227/vyh8-4h71).
- 11 object classes.
- 11,000 training images and 2,200 validation images (13,200 total).
- Bounding-box annotations in YOLO format for the experimental workflow.

Download the dataset from its original repository and follow its applicable terms of use. The images and trained model weights are not distributed in this Git repository. The extracted dataset must follow the structure expected by the notebooks:

```text
dataset/
├── dataset.yaml        # Created or updated by the training notebook
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

Keep the original training and validation partitions for the main experiments. Class IDs and their order must remain unchanged. The following table shows the intended scientific labels; the archived configuration and currently published notebooks retain some original dataset spellings. Renaming a display label must not change its numeric class ID or imply a new annotation or taxonomic validation.

| Class ID | Class |
| ---: | --- |
| 0 | *Ascaris lumbricoides* |
| 1 | *Capillaria philippinensis* |
| 2 | *Enterobius vermicularis* |
| 3 | *Fasciolopsis buski* |
| 4 | *Hookworm* egg |
| 5 | *Hymenolepis diminuta* |
| 6 | *Hymenolepis nana* |
| 7 | *Opisthorchis viverrini* |
| 8 | *Paragonimus* spp|
| 9 | *Taenia* spp|
| 10 | *Trichuris trichiura* |

## Evaluated Models

| Architecture | Variants | Number of models |
| --- | --- | ---: |
| YOLO11 | n, s, m, l, x | 5 |
| YOLO12 | n, s, m, l, x | 5 |
| YOLO26 | n, s, m, l, x | 5 |
| RT-DETR | l, x | 2 |
| **Total** | | **17** |

The main training experiments used 50 epochs, a batch size of 16 and an input image size of 640 × 640 pixels. Five-fold cross-validation was performed for the five YOLO11 variants (25 fold-level training runs). The available model-specific YAML files record additional training settings from the original experiments; absolute paths, GPU identifiers and output paths are environment-specific.

## Repository Structure

The following structure reflects the published research files at the time this README was prepared. Local IDE files are omitted.

```text
.
├── configs/
│   ├── evaluation_config.yaml
│   ├── rt-detr/
│   ├── yolo12/
│   └── yolo26/
├── environment/
│   ├── evaluation_environment.json
│   └── evaluation_requirements.txt
├── notebooks/
│   ├── init.ipynb
│   ├── train.ipynb
│   ├── kfold.ipynb
│   └── model_evaluation.ipynb
└── results/
    ├── training/
    │   ├── yolo11/
    │   ├── yolo12/
    │   ├── yolo26/
    │   └── rt-detr/
    └── cross_validation/
        └── yolo11/
            ├── yolo11n/
            ├── yolo11s/
            ├── yolo11m/
            ├── yolo11l/
            └── yolo11x/
```

| Path | Contents |
| --- | --- |
| [`configs/`](configs/) | Archived evaluation configuration and available model-specific training parameters. |
| [`environment/`](environment/) | Software and hardware metadata for the standardized evaluation. |
| [`notebooks/`](notebooks/) | Documented experimental procedures. |
| [`results/training/`](results/training/) | Per-epoch training and validation logs for all 17 model variants. |
| [`results/cross_validation/`](results/cross_validation/) | Five fold-level CSV logs per YOLO11 variant. |

## Computational Environment

The original experiments were conducted using NVIDIA GPU infrastructure. The standardized evaluation used the following recorded environment:

| Component | Version or specification |
| --- | --- |
| GPU | NVIDIA H100 80 GB HBM3 |
| Python | 3.11.10 |
| Ultralytics | 8.4.107 |
| PyTorch | 2.5.1+cu124 |
| CUDA (PyTorch build) | 12.4 |
| TorchVision | 0.20.1 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| OpenPyXL | 3.1.5 |
| PyYAML | 6.0.2 |

The five-fold notebook records Ultralytics 8.3.33 for its original procedure. The evaluation environment is not a universal training environment or a complete dependency lockfile. Use the version appropriate to the experiment and checkpoint; do not upgrade packages indiscriminately.

The original evaluation records are available in [`evaluation_environment.json`](environment/evaluation_environment.json), [`evaluation_requirements.txt`](environment/evaluation_requirements.txt) and [`evaluation_config.yaml`](configs/evaluation_config.yaml). These files are historical records, not automatically applied runtime configuration files.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/halangbacca/parasite-egg-detection-yolo11-yolo12-rtdetr.git
cd parasite-egg-detection-yolo11-yolo12-rtdetr
```

Create a Python 3.11 environment with JupyterLab, and select it as your notebook kernel. Install the appropriate PyTorch/CUDA build using the official [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) and the dependencies for the procedure being reproduced. In addition to the evaluation dependencies, the notebooks use packages such as scikit-learn, Matplotlib and Pillow. The optional Google Drive download step uses `gdown`.

```bash
python -m pip install jupyterlab scikit-learn matplotlib pillow gdown
jupyter lab
```

These commands install notebook utilities only; they do not recreate the recorded experimental environment. Consult the environment metadata and install compatible framework versions separately. GPU IDs and paths must be adjusted before execution.

### 1. Dataset Preparation

Open [`init.ipynb`](notebooks/init.ipynb). Download the dataset from its DOI landing page, set `zip_path` and `extract_to`, and extract the archive. Skip the optional Google Drive download cell if the archive is already available locally. Verify the image and label directories before proceeding.

### 2. Model Training

Open [`train.ipynb`](notebooks/train.ipynb). Set `dataset_root`, select the pretrained checkpoint and the available GPU IDs, and configure the appropriate framework version. The example demonstrates the YOLO11 training workflow; use the `RTDETR` class for RT-DETR and consult the archived configuration for the intended variant. The notebook does not automatically load the model-specific YAML files. In the prediction cell, use `test_images = os.path.join(dataset_root, "val/images")` (without quotes around the Python expression).

Use a separate training output directory for each model. The prediction example uses validation images rather than an independent test partition. Adapt the plot and checkpoint paths to the actual generated outputs.

### 3. Five-Fold Cross-Validation

Open [`kfold.ipynb`](notebooks/kfold.ipynb). The notebook combines the original training and validation image partitions, sorts filenames and generates five folds using `KFold(n_splits=5, shuffle=True, random_state=42)`. Select the desired YOLO11 variant, configure GPU IDs and use a clean results directory for each variant.

The summary cell calculates the mean and sample standard deviation of selected final-epoch metrics. Verify that exactly five intended run directories are included before aggregation. The archived fold CSVs are stored separately; the summary cell reads the Ultralytics run layout rather than the archived flat CSV layout.

### 4. Standardized Model Evaluation

[`model_evaluation.ipynb`](notebooks/model_evaluation.ipynb) documents the evaluation of the 17 trained checkpoints on the original validation partition. It requires `evaluation/model_evaluation.py` and all 17 trained `.pt` checkpoints. These prerequisites are not yet present in the published repository. Once available, configure the dataset YAML, checkpoint directory, evaluation output directory and GPU device in the script. The notebook's relative script path assumes a working directory of `notebooks/`.

The archived evaluation protocol specifies:

| Parameter | Value |
| --- | ---: |
| Image size | 640 × 640 |
| Batch size | 16 |
| Workers | 8 |
| Maximum detections | 300 |
| Standard validation confidence threshold | 0.001 |
| NMS IoU (where applicable) | 0.70 |
| Fixed confusion matrix confidence threshold | 0.25 |
| Expected confusion matrix matching IoU | 0.45 |

The standard validation pass provides precision, recall, F1 and AP metrics. A separate pass produces a fixed-confidence confusion matrix and derived detection counts and metrics. The two sets of metrics should not be conflated. The expected confusion matrix matching IoU is checked against the installed Ultralytics default.

Use a dedicated new output directory. The notebook warns that the evaluation script can remove an existing output directory when `CLEAN_OUTPUT_DIR` is enabled. Never point it at the archived research results.

The documented evaluation outputs include `global_metrics.csv`, `per_class_metrics.csv`, `fixed_confidence_metrics.csv`, `multiclass_metrics.xlsx`, environment and configuration metadata, validation plots and individual model tables.

## Archived Results

The published training logs comprise 17 CSV files, one for each model. The cross-validation logs comprise 25 CSV files, five per YOLO11 variant. They are provided for inspection and subsequent analysis without repeating the training runs. Do not overwrite these records with newly generated outputs.

Publication of the consolidated validation metrics, evaluation script and results visualization notebook is pending. Until those components and the trained checkpoints are available, the complete evaluation and visualization workflow cannot be reproduced from this repository alone. Model-specific YOLO11 training configuration files are also not yet included.

## Limitations

The results describe performance on the selected public dataset. No independent external clinical validation is established by these experiments. The cross-validation procedure uses image-level splits without grouping by acquisition, so correlated images may appear across folds. The models are limited to the 11 dataset classes. The research does not establish clinical diagnostic performance or suitability for autonomous diagnostic use. Further external and prospective validation and expert review are required before clinical adoption.

## Citation and Licensing

If you use the dataset, cite its original publication and DOI: [10.21227/vyh8-4h71](https://doi.org/10.21227/vyh8-4h71). If you use the research materials, reference this repository and the specific commit used. A formal dissertation citation may be added when its bibliographic details and permanent link are available.

No repository-wide license is currently specified. The availability of the code on GitHub does not itself grant a license for reuse or redistribution. The dataset, pretrained models and third-party libraries are subject to their respective terms.
