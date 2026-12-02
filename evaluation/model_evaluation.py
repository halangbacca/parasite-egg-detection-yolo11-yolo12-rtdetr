from pathlib import Path
import gc
import inspect
import importlib.util
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
import math
import re
import shutil
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

try:
    import ultralytics
    from ultralytics import YOLO

    try:
        from ultralytics import RTDETR
    except ImportError:
        RTDETR = None

    from ultralytics.utils.metrics import ConfusionMatrix
except ImportError as error:
    raise ImportError(
        "The ultralytics package is not installed in this environment. "
        "Install the same version used for training before running."
    ) from error


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path("/path/to/dataset")  # Set to your local dataset root.
WEIGHTS_DIR = BASE_DIR / "weights"
DATA_PATH = BASE_DIR / "dataset.yaml"
OUTPUT_DIR = BASE_DIR / "evaluation_results"
RUNS_DIR = OUTPUT_DIR / "runs"
TABLES_DIR = OUTPUT_DIR  # Architecture/model/tables directories are created below.

TRAIN_IMAGES = BASE_DIR / "train" / "images"
TRAIN_LABELS = BASE_DIR / "train" / "labels"
VAL_IMAGES = BASE_DIR / "val" / "images"
VAL_LABELS = BASE_DIR / "val" / "labels"

# Parameters recorded in the training args.yaml.
IMAGE_SIZE = 640
BATCH_SIZE = 16
WORKERS = 8
MAX_DETECTIONS = 300

# Standard Ultralytics validation.
STANDARD_CONFIDENCE = 0.001
NMS_IOU = 0.7

# Fixed-confidence confusion matrix.
# The second validation makes the threshold explicit and avoids relying
# on internal conversions between Ultralytics versions.
MATRIX_CONFIDENCE = 0.25

# In the Ultralytics implementation, matching predictions to
# ground truth in the matrix typically uses IoU=0.45. The script checks
# the installed version's default and records it in the results.
EXPECTED_MATRIX_MATCHING_IOU = 0.45

# First visible GPU in the notebook. Change to 3, for example,
# only if the environment exposes GPUs without remapping.
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Keep True to produce standard metrics with conf=0.001
# and a confusion matrix explicitly with conf=0.25.
RUN_SEPARATE_MATRIX_VALIDATION = True

# Recalculates all 12 models by default.
PROCESS_ONLY_MODELS = None

# Does not reuse previous results.
SKIP_COMPLETED_MODELS = False
LOAD_ALL_SAVED_RESULTS_FOR_CONSOLIDATION = False

# Deletes only the dedicated output directory before processing.
# The archived research results are not the output directory.
CLEAN_OUTPUT_DIR = True

# Raises an error at the end if any model fails.
FAIL_IF_ANY_MODEL_ERROR = True

EXPECTED_MODELS = {
    "yolo11n",
    "yolo11s",
    "yolo11m",
    "yolo11l",
    "yolo11x",
    "yolo12n",
    "yolo12s",
    "yolo12m",
    "yolo12l",
    "yolo12x",
    "rtdetrl",
    "rtdetrx",
}



# ============================================================
# 2. CONFIGURATION AND VALIDATION FUNCTIONS
# ============================================================

def normalize_model_name(model_path: Path) -> str:
    """Normalizes the name to recognize hyphens and underscores."""
    return re.sub(r"[^a-z0-9]", "", model_path.stem.lower())


def is_rtdetr_model(model_path: Path) -> bool:
    return "rtdetr" in normalize_model_name(model_path)


def model_sort_key(model_path: Path) -> Tuple[int, str]:
    normalized_name = normalize_model_name(model_path)

    preferred_order = [
        "yolo11n",
        "yolo11s",
        "yolo11m",
        "yolo11l",
        "yolo11x",
        "yolo12n",
        "yolo12s",
        "yolo12m",
        "yolo12l",
        "yolo12x",
        "rtdetrl",
        "rtdetrx",
    ]

    try:
        position = preferred_order.index(normalized_name)
    except ValueError:
        position = len(preferred_order)

    return position, normalized_name


def load_dataset_config(data_path: Path) -> Tuple[Dict[str, Any], List[str]]:
    if not data_path.exists():
        raise FileNotFoundError(
            f"dataset.yaml not found at: {data_path}"
        )

    with data_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("dataset.yaml does not contain a valid YAML object.")

    names_config = config.get("names")

    if isinstance(names_config, dict):
        indexed_names = sorted(
            [(int(index), str(name)) for index, name in names_config.items()],
            key=lambda item: item[0],
        )

        expected_indexes = list(range(len(indexed_names)))
        actual_indexes = [index for index, _ in indexed_names]

        if actual_indexes != expected_indexes:
            raise ValueError(
                "The indices in 'names' must be consecutive and start at zero. "
                f"Indices found: {actual_indexes}"
            )

        class_names = [name for _, name in indexed_names]

    elif isinstance(names_config, list):
        class_names = [str(name) for name in names_config]

    else:
        raise ValueError(
            "The 'names' field must be a list or dictionary."
        )

    declared_nc = int(config.get("nc", len(class_names)))

    if declared_nc != len(class_names):
        raise ValueError(
            f"dataset.yaml declares nc={declared_nc}, but contains "
            f"{len(class_names)} names."
        )

    return config, class_names


def validate_paths() -> None:
    required_paths = [
        WEIGHTS_DIR,
        DATA_PATH,
        TRAIN_IMAGES,
        TRAIN_LABELS,
        VAL_IMAGES,
        VAL_LABELS,
    ]

    missing_paths = [path for path in required_paths if not path.exists()]

    if missing_paths:
        formatted = "\n".join(f"  - {path}" for path in missing_paths)
        raise FileNotFoundError(
            "The following paths were not found:\n"
            f"{formatted}"
        )


def load_model(model_path: Path):
    if is_rtdetr_model(model_path):
        if RTDETR is None:
            raise ImportError(
                "The installed Ultralytics version does not provide "
                "the RTDETR class."
            )

        return RTDETR(str(model_path))

    return YOLO(str(model_path))


def get_checkpoint_version(model: Any) -> str:
    checkpoint = getattr(model, "ckpt", None)

    if isinstance(checkpoint, dict):
        version = checkpoint.get("version")

        if version is not None:
            return str(version)

    return ""


def scalar_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()

        return value.detach().cpu().numpy().tolist()

    if isinstance(value, np.generic):
        return value.item()

    return value


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")

    return numerator / denominator


def inspect_confusion_matrix_defaults() -> Tuple[Optional[float], Optional[float]]:
    """Reads the process_batch() defaults in the installed version."""
    try:
        signature = inspect.signature(ConfusionMatrix.process_batch)
        conf_default = signature.parameters["conf"].default
        iou_default = signature.parameters["iou_thres"].default

        return float(conf_default), float(iou_default)
    except (KeyError, TypeError, ValueError):
        return None, None


def get_matrix_array(confusion_matrix: Any) -> np.ndarray:
    matrix_object = getattr(confusion_matrix, "matrix", None)

    if matrix_object is None:
        raise RuntimeError(
            "The ConfusionMatrix object has no 'matrix' attribute."
        )

    matrix_value = matrix_object() if callable(matrix_object) else matrix_object
    matrix = np.asarray(matrix_value, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"The returned matrix is invalid: shape={matrix.shape}"
        )

    return matrix



def installed_version(distribution_name: str) -> str:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def to_serializable_value(value: Any) -> Any:
    """
    Converts objects from external libraries into native Python types,
    compatible with JSON and yaml.safe_dump().

    Supported examples:
    - torch.torch_version.TorchVersion
    - numpy scalar
    - pathlib.Path
    - tuples, lists, sets and nested dictionaries
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        # Subclasses of str, such as TorchVersion, must also be
        # explicitly converted to plain str.
        if isinstance(value, str):
            return str(value)

        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return to_serializable_value(value.item())

        return [
            to_serializable_value(item)
            for item in value.detach().cpu().tolist()
        ]

    if isinstance(value, dict):
        return {
            str(key): to_serializable_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [
            to_serializable_value(item)
            for item in value
        ]

    return str(value)


def build_environment_record() -> Dict[str, Any]:
    gpu_name = ""

    if torch.cuda.is_available():
        gpu_name = str(torch.cuda.get_device_name(DEVICE))

    record = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": str(sys.executable),
        "python_version": str(platform.python_version()),
        "platform": str(platform.platform()),
        "ultralytics": str(ultralytics.__version__),
        "torch": str(torch.__version__),
        "torchvision": str(installed_version("torchvision")),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "openpyxl": str(installed_version("openpyxl")),
        "pyyaml": str(installed_version("PyYAML")),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda": (
            str(torch.version.cuda)
            if torch.version.cuda is not None
            else ""
        ),
        "cudnn": (
            int(torch.backends.cudnn.version())
            if (
                torch.cuda.is_available()
                and torch.backends.cudnn.version() is not None
            )
            else None
        ),
        "device": str(DEVICE),
        "gpu_name": gpu_name,
    }

    return to_serializable_value(record)


def write_reproducibility_files(
    environment: Dict[str, Any],
    class_names: List[str],
    matrix_default_conf: Optional[float],
    matrix_default_iou: Optional[float],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    safe_environment = to_serializable_value(environment)

    environment_path = OUTPUT_DIR / "evaluation_environment.json"
    environment_path.write_text(
        json.dumps(
            safe_environment,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    requirements = [
        f"ultralytics=={safe_environment['ultralytics']}",
        f"torch=={safe_environment['torch']}",
        (
            f"torchvision=={safe_environment['torchvision']}"
            if safe_environment["torchvision"]
            else ""
        ),
        f"numpy=={safe_environment['numpy']}",
        f"pandas=={safe_environment['pandas']}",
        (
            f"openpyxl=={safe_environment['openpyxl']}"
            if safe_environment["openpyxl"]
            else ""
        ),
        (
            f"PyYAML=={safe_environment['pyyaml']}"
            if safe_environment["pyyaml"]
            else ""
        ),
    ]

    requirements_path = OUTPUT_DIR / "evaluation_requirements.txt"
    requirements_path.write_text(
        "\n".join(item for item in requirements if item) + "\n",
        encoding="utf-8",
    )

    validation_config = {
        "dataset": str(DATA_PATH),
        "weights_directory": str(WEIGHTS_DIR),
        "output_directory": str(OUTPUT_DIR),
        "classes": class_names,
        "number_of_classes": len(class_names),
        "validation": {
            "split": "val",
            "imgsz": IMAGE_SIZE,
            "batch": BATCH_SIZE,
            "workers": WORKERS,
            "max_det": MAX_DETECTIONS,
            "conf_standard": STANDARD_CONFIDENCE,
            "iou_nms": NMS_IOU,
            "conf_confusion_matrix": MATRIX_CONFIDENCE,
            "confusion_matrix_internal_conf_default": (
                matrix_default_conf
            ),
            "confusion_matrix_matching_iou_default": (
                matrix_default_iou
            ),
            "plots": True,
            "half": False,
            "rect": False,
            "augment": False,
            "agnostic_nms": False,
        },
        "environment": safe_environment,
    }

    safe_validation_config = to_serializable_value(
        validation_config
    )

    config_path = OUTPUT_DIR / "evaluation_config.yaml"

    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            safe_validation_config,
            file,
            allow_unicode=True,
            sort_keys=False,
        )


# ============================================================
# 3. ULTRALYTICS METRIC EXTRACTION
# ============================================================

def extract_ultralytics_per_class_metrics(
    metrics: Any,
    class_names: List[str],
    model_name: str,
) -> pd.DataFrame:
    """
    Extracts per-class metrics directly from metrics.box.

    Precision, recall and F1 are the values obtained at the
    confidence threshold that maximizes mean F1 across classes.
    AP50 and AP50-95 are calculated from PR curves.
    """
    box = getattr(metrics, "box", None)

    if box is None:
        raise RuntimeError(
            f"Model {model_name} did not return bounding-box metrics."
        )

    class_indexes = np.asarray(
        getattr(box, "ap_class_index", []),
        dtype=int,
    )

    positions = {
        int(class_index): position
        for position, class_index in enumerate(class_indexes)
    }

    precision_values = np.asarray(getattr(box, "p", []), dtype=float)
    recall_values = np.asarray(getattr(box, "r", []), dtype=float)
    f1_values = np.asarray(getattr(box, "f1", []), dtype=float)
    ap50_values = np.asarray(getattr(box, "ap50", []), dtype=float)
    ap5095_values = np.asarray(getattr(box, "ap", []), dtype=float)

    nt_per_class = np.asarray(
        getattr(metrics, "nt_per_class", np.zeros(len(class_names))),
        dtype=float,
    )

    nt_per_image = np.asarray(
        getattr(metrics, "nt_per_image", np.zeros(len(class_names))),
        dtype=float,
    )

    rows: List[Dict[str, Any]] = []

    for class_id, class_name in enumerate(class_names):
        position = positions.get(class_id)

        if position is None:
            precision = float("nan")
            recall = float("nan")
            f1_score = float("nan")
            ap50 = float("nan")
            ap5095 = float("nan")
        else:
            precision = float(precision_values[position])
            recall = float(recall_values[position])
            f1_score = float(f1_values[position])
            ap50 = float(ap50_values[position])
            ap5095 = float(ap5095_values[position])

        instances = (
            int(nt_per_class[class_id])
            if class_id < len(nt_per_class)
            else 0
        )

        images = (
            int(nt_per_image[class_id])
            if class_id < len(nt_per_image)
            else 0
        )

        rows.append(
            {
                "model": model_name,
                "class_id": class_id,
                "class_name": class_name,
                "images_with_class": images,
                "instances": instances,
                "precision_at_max_mean_f1": precision,
                "recall_at_max_mean_f1": recall,
                "f1_at_max_mean_f1": f1_score,
                "AP50": ap50,
                "AP50_95": ap5095,
            }
        )

    return pd.DataFrame(rows)


def extract_ultralytics_summary(
    metrics: Any,
    per_class_dataframe: pd.DataFrame,
) -> Dict[str, Any]:
    box = getattr(metrics, "box", None)

    if box is None:
        raise RuntimeError("Bounding-box metrics are unavailable.")

    f1_series = per_class_dataframe["f1_at_max_mean_f1"]

    return {
        "ultralytics_macro_precision": float(getattr(box, "mp", np.nan)),
        "ultralytics_macro_recall": float(getattr(box, "mr", np.nan)),
        "ultralytics_macro_f1": float(f1_series.mean(skipna=True)),
        "mAP50": float(getattr(box, "map50", np.nan)),
        "mAP50_95": float(getattr(box, "map", np.nan)),
    }


# ============================================================
# 4. METRICS CALCULATED FROM THE CONFUSION MATRIX
# ============================================================

def calculate_metrics_from_confusion_matrix(
    matrix: np.ndarray,
    class_names: List[str],
    model_name: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Ultralytics detection matrix convention:

    rows: predicted classes
    columns: actual classes
    last row: predicted background, associated with false negatives
    last column: actual background, associated with false positives
    """
    matrix = np.asarray(matrix, dtype=float)
    number_of_classes = matrix.shape[0] - 1
    expected_shape = (len(class_names) + 1, len(class_names) + 1)

    if matrix.shape != expected_shape:
        raise ValueError(
            f"Matrix shape {matrix.shape}; expected "
            f"{expected_shape} for {len(class_names)} classes "
            "plus background."
        )

    if number_of_classes != len(class_names):
        raise ValueError(
            f"The matrix indicates {number_of_classes} classes, but "
            f"dataset.yaml contains {len(class_names)} names."
        )

    true_positives = np.diag(matrix)[:number_of_classes]

    # Row sum: all predictions assigned to the class.
    predicted_totals = matrix[:number_of_classes, :].sum(axis=1)
    false_positives = predicted_totals - true_positives

    # Column sum: all actual instances of the class.
    actual_totals = matrix[:, :number_of_classes].sum(axis=0)
    false_negatives = actual_totals - true_positives

    rows: List[Dict[str, Any]] = []
    precisions: List[float] = []
    recalls: List[float] = []
    f1_scores: List[float] = []

    for class_id, class_name in enumerate(class_names):
        tp = float(true_positives[class_id])
        fp = float(false_positives[class_id])
        fn = float(false_negatives[class_id])

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)

        if math.isnan(precision) or math.isnan(recall):
            f1_score = float("nan")
        else:
            f1_score = safe_divide(
                2.0 * precision * recall,
                precision + recall,
            )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)

        rows.append(
            {
                "model": model_name,
                "class_id": class_id,
                "class_name": class_name,
                "TP": int(round(tp)),
                "FP": int(round(fp)),
                "FN": int(round(fn)),
                "matrix_actual_instances": int(
                    round(actual_totals[class_id])
                ),
                "matrix_class_predictions": int(
                    round(predicted_totals[class_id])
                ),
                "precision_conf025": precision,
                "recall_conf025": recall,
                "f1_conf025": f1_score,
            }
        )

    total_tp = float(np.sum(true_positives))
    total_fp = float(np.sum(false_positives))
    total_fn = float(np.sum(false_negatives))

    micro_precision = safe_divide(
        total_tp,
        total_tp + total_fp,
    )

    micro_recall = safe_divide(
        total_tp,
        total_tp + total_fn,
    )

    if math.isnan(micro_precision) or math.isnan(micro_recall):
        micro_f1 = float("nan")
    else:
        micro_f1 = safe_divide(
            2.0 * micro_precision * micro_recall,
            micro_precision + micro_recall,
        )

    class_only_matrix = matrix[:number_of_classes, :number_of_classes]
    class_confusions = (
        class_only_matrix.sum() - np.trace(class_only_matrix)
    )

    unmatched_predictions = matrix[:number_of_classes, number_of_classes].sum()
    missed_ground_truths = matrix[number_of_classes, :number_of_classes].sum()

    summary = {
        "matrix_macro_precision_conf025": float(
            np.nanmean(precisions)
        ),
        "matrix_macro_recall_conf025": float(
            np.nanmean(recalls)
        ),
        "matrix_macro_f1_conf025": float(
            np.nanmean(f1_scores)
        ),
        "matrix_micro_precision_conf025": float(micro_precision),
        "matrix_micro_recall_conf025": float(micro_recall),
        "matrix_micro_f1_conf025": float(micro_f1),
        "matrix_total_TP_conf025": int(round(total_tp)),
        "matrix_total_FP_conf025": int(round(total_fp)),
        "matrix_total_FN_conf025": int(round(total_fn)),
        "matrix_interclass_confusions_conf025": int(
            round(class_confusions)
        ),
        "matrix_unmatched_predictions_conf025": int(
            round(unmatched_predictions)
        ),
        "matrix_missed_objects_conf025": int(
            round(missed_ground_truths)
        ),
    }

    return pd.DataFrame(rows), summary


def build_confusion_matrix_dataframes(
    matrix: np.ndarray,
    class_names: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    labels = [*class_names, "background"]

    raw_dataframe = pd.DataFrame(
        np.rint(matrix).astype(int),
        index=labels,
        columns=labels,
    )

    raw_dataframe.index.name = "Predicted \\ Actual"

    # Ultralytics normalizes by column, i.e., by actual class.
    column_sums = matrix.sum(axis=0, keepdims=True)

    normalized_matrix = np.divide(
        matrix,
        column_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=column_sums != 0,
    )

    normalized_dataframe = pd.DataFrame(
        normalized_matrix,
        index=labels,
        columns=labels,
    )

    normalized_dataframe.index.name = "Predicted \\ Actual"

    return raw_dataframe, normalized_dataframe



def is_selected_model(model_path: Path) -> bool:
    if PROCESS_ONLY_MODELS is None:
        return True

    allowed = {
        re.sub(r"[^a-z0-9]", "", name.lower())
        for name in PROCESS_ONLY_MODELS
    }

    return normalize_model_name(model_path) in allowed


def model_output_directory(model_name: str) -> Path:
    normalized = normalize_model_name(Path(f"{model_name}.pt"))
    architecture = "rt-detr" if "rtdetr" in normalized else normalized[:6]
    variant = f"rt-detr-{normalized[-1]}" if architecture == "rt-detr" else normalized
    return TABLES_DIR / architecture / variant / "tables"


def model_results_are_complete(model_output_dir: Path) -> bool:
    required_files = [
        model_output_dir / "model_summary.csv",
        model_output_dir / "per_class_metrics.csv",
        model_output_dir / "fixed_confidence_metrics.csv",
        model_output_dir / "confusion_matrix_raw_conf025.csv",
        model_output_dir / "confusion_matrix_normalized_conf025.csv",
    ]

    return all(path.exists() for path in required_files)


def load_saved_results_from_disk() -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, pd.DataFrame],
    Dict[str, pd.DataFrame],
]:
    """
    Consolidates all existing individual results in the output directory.

    This allows processing only YOLO12 and reusing CSV files
    previously generated for YOLO11 and RT-DETR.
    """
    summary_frames: List[pd.DataFrame] = []
    ultralytics_frames: List[pd.DataFrame] = []
    matrix_metric_frames: List[pd.DataFrame] = []

    raw_matrices: Dict[str, pd.DataFrame] = {}
    normalized_matrices: Dict[str, pd.DataFrame] = {}

    if not TABLES_DIR.exists():
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            raw_matrices,
            normalized_matrices,
        )

    model_directories = sorted(
        [path for path in TABLES_DIR.glob("*/*/tables") if path.is_dir()],
        key=lambda path: model_sort_key(Path(f"{path.parent.name}.pt")),
    )

    for model_dir in model_directories:
        model_name = model_dir.parent.name

        summary_path = model_dir / "model_summary.csv"
        ultralytics_path = (
            model_dir / "per_class_metrics.csv"
        )
        matrix_metrics_path = (
            model_dir / "fixed_confidence_metrics.csv"
        )
        raw_matrix_path = (
            model_dir / "confusion_matrix_raw_conf025.csv"
        )
        normalized_matrix_path = (
            model_dir / "confusion_matrix_normalized_conf025.csv"
        )

        if summary_path.exists():
            saved_summary = pd.read_csv(summary_path)
            summary_frames.append(saved_summary)
            if not saved_summary.empty and "model" in saved_summary.columns:
                model_name = str(saved_summary["model"].iloc[0])

        if ultralytics_path.exists():
            ultralytics_frames.append(pd.read_csv(ultralytics_path))

        if matrix_metrics_path.exists():
            matrix_metric_frames.append(pd.read_csv(matrix_metrics_path))

        if raw_matrix_path.exists():
            raw_matrices[model_name] = pd.read_csv(
                raw_matrix_path,
                index_col=0,
            )

        if normalized_matrix_path.exists():
            normalized_matrices[model_name] = pd.read_csv(
                normalized_matrix_path,
                index_col=0,
            )

    summary_dataframe = (
        pd.concat(summary_frames, ignore_index=True)
        if summary_frames
        else pd.DataFrame()
    )

    ultralytics_dataframe = (
        pd.concat(ultralytics_frames, ignore_index=True)
        if ultralytics_frames
        else pd.DataFrame()
    )

    matrix_metrics_dataframe = (
        pd.concat(matrix_metric_frames, ignore_index=True)
        if matrix_metric_frames
        else pd.DataFrame()
    )

    if (
        not summary_dataframe.empty
        and "model" in summary_dataframe.columns
    ):
        summary_dataframe = (
            summary_dataframe
            .drop_duplicates(subset=["model"], keep="last")
            .sort_values(
                by="model",
                key=lambda series: series.map(
                    lambda name: model_sort_key(
                        Path(f"{name}.pt")
                    )
                ),
            )
            .reset_index(drop=True)
        )

    for dataframe in [
        ultralytics_dataframe,
        matrix_metrics_dataframe,
    ]:
        if not dataframe.empty and "model" in dataframe.columns:
            dataframe.drop_duplicates(
                subset=["model", "class_id"],
                keep="last",
                inplace=True,
            )
            dataframe.sort_values(
                by=["model", "class_id"],
                key=lambda series: (
                    series.map(
                        lambda name: model_sort_key(
                            Path(f"{name}.pt")
                        )
                    )
                    if series.name == "model"
                    else series
                ),
                inplace=True,
            )
            dataframe.reset_index(drop=True, inplace=True)

    return (
        summary_dataframe,
        ultralytics_dataframe,
        matrix_metrics_dataframe,
        raw_matrices,
        normalized_matrices,
    )


# ============================================================
# 5. OUTPUT UTILITIES
# ============================================================

def copy_generated_plots(source_dir: Path, destination_dir: Path) -> None:
    filenames = [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
        "BoxPR_curve.png",
        "BoxF1_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
    ]

    destination_dir.mkdir(parents=True, exist_ok=True)

    for filename in filenames:
        source = source_dir / filename

        if source.exists():
            shutil.copy2(source, destination_dir / filename)


def write_excel(
    excel_path: Path,
    summary_dataframe: pd.DataFrame,
    ultralytics_classes_dataframe: pd.DataFrame,
    matrix_classes_dataframe: pd.DataFrame,
    raw_matrices: Dict[str, pd.DataFrame],
    normalized_matrices: Dict[str, pd.DataFrame],
    parameters_dataframe: pd.DataFrame,
) -> bool:
    """
    Generates the XLSX using openpyxl or xlsxwriter.

    If neither engine is installed, the CSV files remain available
    and processing does not terminate with an error.
    """
    if importlib.util.find_spec("openpyxl") is not None:
        engine = "openpyxl"
    elif importlib.util.find_spec("xlsxwriter") is not None:
        engine = "xlsxwriter"
    else:
        print(
            "WARNING: could not create the XLSX because neither "
            "'openpyxl' nor 'xlsxwriter' is installed."
        )
        print(
            "Install in the current kernel with: "
            "python -m pip install openpyxl"
        )
        return False

    with pd.ExcelWriter(excel_path, engine=engine) as writer:
        parameters_dataframe.to_excel(
            writer,
            sheet_name="parameters",
            index=False,
        )

        if not summary_dataframe.empty:
            summary_dataframe.to_excel(
                writer,
                sheet_name="global_metrics",
                index=False,
            )

        if not ultralytics_classes_dataframe.empty:
            ultralytics_classes_dataframe.to_excel(
                writer,
                sheet_name="per_class_metrics",
                index=False,
            )

        if not matrix_classes_dataframe.empty:
            matrix_classes_dataframe.to_excel(
                writer,
                sheet_name="fixed_confidence_metrics",
                index=False,
            )

        for model_name, dataframe in raw_matrices.items():
            sheet_name = f"cm_{model_name}"[:31]
            dataframe.to_excel(writer, sheet_name=sheet_name)

        for model_name, dataframe in normalized_matrices.items():
            sheet_name = f"cmn_{model_name}"[:31]
            dataframe.to_excel(writer, sheet_name=sheet_name)

    return True


# ============================================================
# 6. PROCESSING
# ============================================================

def main() -> None:
    if importlib.util.find_spec("openpyxl") is None:
        raise ModuleNotFoundError(
            "openpyxl is not installed in the current kernel. "
            "Run the installation cell and restart the kernel "
            "before starting the recalculation."
        )

    try:
        from ultralytics.nn.modules.block import A2C2f  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "The installed Ultralytics version does not contain the "
            "A2C2f block required to load YOLO12 weights. "
            "Update the package, restart the kernel and try again."
        ) from error

    output = OUTPUT_DIR.resolve()
    inputs = [BASE_DIR, WEIGHTS_DIR, DATA_PATH, TRAIN_IMAGES, TRAIN_LABELS, VAL_IMAGES, VAL_LABELS]
    if any(output == path.resolve() or output in path.resolve().parents for path in inputs):
        raise ValueError("OUTPUT_DIR must not contain the dataset or model weights.")
    if "results" in output.parts:
        raise ValueError("Use a dedicated output directory outside archived results/.")

    if CLEAN_OUTPUT_DIR and OUTPUT_DIR.exists():
        print(f"Removing previous output: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("MULTICLASS RECALCULATION FOR THE 12 MODELS")
    print("=" * 90)
    print(f"Installed Ultralytics: {ultralytics.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

    validate_paths()
    dataset_config, class_names = load_dataset_config(DATA_PATH)

    print(f"Dataset: {DATA_PATH}")
    print(f"Classes: {len(class_names)}")
    print(f"Validation images: {VAL_IMAGES}")
    print(f"Validation labels: {VAL_LABELS}")

    cm_default_conf, cm_default_iou = inspect_confusion_matrix_defaults()

    environment_record = build_environment_record()

    write_reproducibility_files(
        environment=environment_record,
        class_names=class_names,
        matrix_default_conf=cm_default_conf,
        matrix_default_iou=cm_default_iou,
    )

    print(
        "Defaults detected in ConfusionMatrix.process_batch(): "
        f"conf={cm_default_conf}, iou_thres={cm_default_iou}"
    )

    if (
        cm_default_iou is not None
        and not math.isclose(
            cm_default_iou,
            EXPECTED_MATRIX_MATCHING_IOU,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        print(
            "WARNING: the default matrix matching IoU in this version "
            f"is {cm_default_iou}, rather than "
            f"{EXPECTED_MATRIX_MATCHING_IOU}."
        )

    model_paths = sorted(
        [
            path
            for path in WEIGHTS_DIR.glob("*.pt")
            if (
                normalize_model_name(path).startswith("yolo11")
                or normalize_model_name(path).startswith("yolo12")
                or "rtdetr" in normalize_model_name(path)
            )
        ],
        key=model_sort_key,
    )

    if not model_paths:
        raise FileNotFoundError(
            f"No YOLO11, YOLO12 or RT-DETR weights found in "
            f"{WEIGHTS_DIR}"
        )

    found_models = {
        normalize_model_name(path)
        for path in model_paths
    }

    missing_models = sorted(EXPECTED_MODELS - found_models)
    unexpected_models = sorted(found_models - EXPECTED_MODELS)

    if missing_models or unexpected_models:
        details = []

        if missing_models:
            details.append(
                "Missing models: " + ", ".join(missing_models)
            )

        if unexpected_models:
            details.append(
                "Unexpected models: " + ", ".join(unexpected_models)
            )

        raise ValueError(
            "The weights directory does not contain exactly the 12 "
            "expected models. " + " | ".join(details)
        )

    print(f"Models found: {len(model_paths)}")

    for model_path in model_paths:
        print(f"  - {model_path.name}")

    all_ultralytics_class_metrics: List[pd.DataFrame] = []
    all_matrix_class_metrics: List[pd.DataFrame] = []
    all_model_summaries: List[Dict[str, Any]] = []

    raw_matrices: Dict[str, pd.DataFrame] = {}
    normalized_matrices: Dict[str, pd.DataFrame] = {}
    errors: List[str] = []

    selected_model_paths = [
        path for path in model_paths
        if is_selected_model(path)
    ]

    print(
        f"Models selected for this run: "
        f"{len(selected_model_paths)}"
    )

    for model_number, model_path in enumerate(
        selected_model_paths,
        start=1,
    ):
        model_name = model_path.stem
        model_output_dir = model_output_directory(model_name)

        if (
            SKIP_COMPLETED_MODELS
            and model_results_are_complete(model_output_dir)
        ):
            print(
                f"Skipping {model_name}: individual results "
                "are already complete."
            )
            continue

        print()
        print("=" * 90)
        print(
            f"[{model_number}/{len(model_paths)}] "
            f"Processing {model_name}"
        )
        print("=" * 90)

        model = None
        standard_metrics = None
        matrix_metrics = None

        try:
            model = load_model(model_path)
            checkpoint_version = get_checkpoint_version(model)

            print(f"Weights: {model_path}")
            print(
                "Type: "
                f"{'RT-DETR' if is_rtdetr_model(model_path) else 'YOLO'}"
            )

            if checkpoint_version:
                print(
                    "Version recorded in the checkpoint: "
                    f"{checkpoint_version}"
                )

                if checkpoint_version != ultralytics.__version__:
                    print(
                        "WARNING: the version recorded in the checkpoint differs "
                        "from the version installed in the notebook."
                    )

            # ------------------------------------------------
            # PASS 1: standard validation metrics
            # ------------------------------------------------
            standard_metrics = model.val(
                data=str(DATA_PATH),
                split="val",
                imgsz=IMAGE_SIZE,
                batch=BATCH_SIZE,
                conf=STANDARD_CONFIDENCE,
                iou=NMS_IOU,
                max_det=MAX_DETECTIONS,
                device=DEVICE,
                workers=WORKERS,
                plots=True,
                save_json=False,
                half=False,
                dnn=False,
                rect=False,
                augment=False,
                agnostic_nms=False,
                project=str(RUNS_DIR),
                name=f"{model_name}_standard_validation",
                exist_ok=True,
                verbose=True,
            )

            ultralytics_class_dataframe = (
                extract_ultralytics_per_class_metrics(
                    metrics=standard_metrics,
                    class_names=class_names,
                    model_name=model_name,
                )
            )

            all_ultralytics_class_metrics.append(
                ultralytics_class_dataframe
            )

            summary: Dict[str, Any] = {
                "model": model_name,
                "weights_file": model_path.name,
                "model_type": (
                    "RT-DETR"
                    if is_rtdetr_model(model_path)
                    else "YOLO"
                ),
                "ultralytics_installed": ultralytics.__version__,
                "ultralytics_checkpoint": checkpoint_version,
                "number_of_classes": len(class_names),
                "imgsz": IMAGE_SIZE,
                "batch": BATCH_SIZE,
                "workers": WORKERS,
                "max_det": MAX_DETECTIONS,
                "device": str(DEVICE),
                "validation_confidence": STANDARD_CONFIDENCE,
                "iou_nms": NMS_IOU,
                "matrix_confidence": MATRIX_CONFIDENCE,
                "installed_matrix_matching_iou": cm_default_iou,
            }

            summary.update(
                extract_ultralytics_summary(
                    metrics=standard_metrics,
                    per_class_dataframe=ultralytics_class_dataframe,
                )
            )

            speed = getattr(standard_metrics, "speed", {})

            if isinstance(speed, dict):
                for key, value in speed.items():
                    summary[f"time_{key}_ms"] = scalar_value(value)

            standard_save_dir = Path(standard_metrics.save_dir)

            # ------------------------------------------------
            # PASS 2: matrix with explicit conf=0.25
            # ------------------------------------------------
            if RUN_SEPARATE_MATRIX_VALIDATION:
                matrix_metrics = model.val(
                    data=str(DATA_PATH),
                    split="val",
                    imgsz=IMAGE_SIZE,
                    batch=BATCH_SIZE,
                    conf=MATRIX_CONFIDENCE,
                    iou=NMS_IOU,
                    max_det=MAX_DETECTIONS,
                    device=DEVICE,
                    workers=WORKERS,
                    plots=True,
                    save_json=False,
                    half=False,
                    dnn=False,
                    rect=False,
                    augment=False,
                    agnostic_nms=False,
                    project=str(RUNS_DIR),
                    name=f"{model_name}_fixed_confidence",
                    exist_ok=True,
                    verbose=True,
                )

                matrix_source_metrics = matrix_metrics
            else:
                matrix_source_metrics = standard_metrics

            confusion_matrix = getattr(
                matrix_source_metrics,
                "confusion_matrix",
                None,
            )

            if confusion_matrix is None:
                raise RuntimeError(
                    "Ultralytics did not return a confusion matrix."
                )

            matrix = get_matrix_array(confusion_matrix)

            print(f"Matrix shape: {matrix.shape}")
            print(f"Classes in dataset.yaml: {len(class_names)}")

            matrix_class_dataframe, matrix_summary = (
                calculate_metrics_from_confusion_matrix(
                    matrix=matrix,
                    class_names=class_names,
                    model_name=model_name,
                )
            )

            all_matrix_class_metrics.append(
                matrix_class_dataframe
            )

            raw_dataframe, normalized_dataframe = (
                build_confusion_matrix_dataframes(
                    matrix=matrix,
                    class_names=class_names,
                )
            )

            raw_matrices[model_name] = raw_dataframe
            normalized_matrices[model_name] = normalized_dataframe

            summary.update(matrix_summary)
            all_model_summaries.append(summary)

            # ------------------------------------------------
            # INDIVIDUAL FILES
            # ------------------------------------------------
            model_output_dir.mkdir(parents=True, exist_ok=True)

            ultralytics_class_dataframe.to_csv(
                model_output_dir
                / "per_class_metrics.csv",
                index=False,
                encoding="utf-8-sig",
            )

            matrix_class_dataframe.to_csv(
                model_output_dir
                / "fixed_confidence_metrics.csv",
                index=False,
                encoding="utf-8-sig",
            )

            raw_dataframe.to_csv(
                model_output_dir
                / "confusion_matrix_raw_conf025.csv",
                encoding="utf-8-sig",
            )

            normalized_dataframe.to_csv(
                model_output_dir
                / "confusion_matrix_normalized_conf025.csv",
                encoding="utf-8-sig",
            )

            pd.DataFrame([summary]).to_csv(
                model_output_dir / "model_summary.csv",
                index=False,
                encoding="utf-8-sig",
            )

            copy_generated_plots(
                standard_save_dir,
                model_output_dir.parent / "figures" / "standard_validation",
            )

            if matrix_metrics is not None:
                copy_generated_plots(
                    Path(matrix_metrics.save_dir),
                    model_output_dir.parent / "figures" / "fixed_confidence",
                )

            print(f"Completed: {model_name}")

        except Exception as error:
            error_message = (
                f"Error in {model_name}: {error}\n"
                f"{traceback.format_exc()}"
            )

            errors.append(error_message)
            print(error_message)

        finally:
            del standard_metrics
            del matrix_metrics
            del model

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ========================================================
    # 7. CONSOLIDATION
    # ========================================================

    if LOAD_ALL_SAVED_RESULTS_FOR_CONSOLIDATION:
        (
            summary_dataframe,
            ultralytics_classes_dataframe,
            matrix_classes_dataframe,
            raw_matrices,
            normalized_matrices,
        ) = load_saved_results_from_disk()
    else:
        summary_dataframe = (
            pd.DataFrame(all_model_summaries)
            if all_model_summaries
            else pd.DataFrame()
        )

        ultralytics_classes_dataframe = (
            pd.concat(
                all_ultralytics_class_metrics,
                ignore_index=True,
            )
            if all_ultralytics_class_metrics
            else pd.DataFrame()
        )

        matrix_classes_dataframe = (
            pd.concat(
                all_matrix_class_metrics,
                ignore_index=True,
            )
            if all_matrix_class_metrics
            else pd.DataFrame()
        )

    parameters_dataframe = pd.DataFrame(
        [
            {
                "parameter": "base_dir",
                "value": str(BASE_DIR),
                "description": "Root directory for the dataset and weights.",
            },
            {
                "parameter": "data_path",
                "value": str(DATA_PATH),
                "description": "Dataset configuration file.",
            },
            {
                "parameter": "imgsz",
                "value": IMAGE_SIZE,
                "description": "Image size used in validation.",
            },
            {
                "parameter": "batch",
                "value": BATCH_SIZE,
                "description": "Validation batch size.",
            },
            {
                "parameter": "validation_confidence",
                "value": STANDARD_CONFIDENCE,
                "description": (
                    "Standard threshold used to construct curves and AP."
                ),
            },
            {
                "parameter": "iou_nms",
                "value": NMS_IOU,
                "description": "IoU used for NMS.",
            },
            {
                "parameter": "matrix_confidence",
                "value": MATRIX_CONFIDENCE,
                "description": (
                    "Explicit threshold for the second validation used "
                    "for the matrix."
                ),
            },
            {
                "parameter": "matrix_matching_iou",
                "value": cm_default_iou,
                "description": (
                    "Default detected in "
                    "ConfusionMatrix.process_batch()."
                ),
            },
            {
                "parameter": "matrix_orientation",
                "value": "rows=predicted; columns=actual",
                "description": (
                    "The last row and column represent "
                    "background."
                ),
            },
            {
                "parameter": "ultralytics_installed",
                "value": ultralytics.__version__,
                "description": (
                    "Single version used to recalculate the 12 models."
                ),
            },
            {
                "parameter": "python",
                "value": environment_record["python_version"],
                "description": "Python version used for recalculation.",
            },
            {
                "parameter": "torch",
                "value": environment_record["torch"],
                "description": "PyTorch version used for recalculation.",
            },
            {
                "parameter": "torch_cuda",
                "value": environment_record["torch_cuda"],
                "description": "CUDA version reported by PyTorch.",
            },
            {
                "parameter": "gpu",
                "value": environment_record["gpu_name"],
                "description": "GPU used in validation.",
            },
        ]
    )

    if not summary_dataframe.empty:
        summary_dataframe.to_csv(
            OUTPUT_DIR / "global_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if not ultralytics_classes_dataframe.empty:
        ultralytics_classes_dataframe.to_csv(
            OUTPUT_DIR
            / "per_class_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if not matrix_classes_dataframe.empty:
        matrix_classes_dataframe.to_csv(
            OUTPUT_DIR
            / "fixed_confidence_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )

    excel_path = OUTPUT_DIR / "multiclass_metrics.xlsx"

    excel_created = write_excel(
        excel_path=excel_path,
        summary_dataframe=summary_dataframe,
        ultralytics_classes_dataframe=(
            ultralytics_classes_dataframe
        ),
        matrix_classes_dataframe=matrix_classes_dataframe,
        raw_matrices=raw_matrices,
        normalized_matrices=normalized_matrices,
        parameters_dataframe=parameters_dataframe,
    )

    if errors:
        error_log_path = OUTPUT_DIR / "errors.log"
        error_log_path.write_text(
            "\n\n".join(errors),
            encoding="utf-8",
        )

        print(f"Error log: {error_log_path}")

    print()
    print("=" * 90)
    print("PROCESSING FINISHED")
    print("=" * 90)
    total_consolidated = (
        int(summary_dataframe["model"].nunique())
        if (
            not summary_dataframe.empty
            and "model" in summary_dataframe.columns
        )
        else 0
    )

    print(f"Models found: {len(model_paths)}")
    print(
        f"Models selected in this run: "
        f"{len(selected_model_paths)}"
    )
    print(
        f"Models processed in this run: "
        f"{len(all_model_summaries)}"
    )
    print(f"Consolidated models: {total_consolidated}")
    print(f"Models with errors in this run: {len(errors)}")

    if excel_created:
        print(f"Consolidated workbook: {excel_path}")
    else:
        print(
            "XLSX workbook not created; CSV files were "
            "preserved."
        )

    print(f"Results: {OUTPUT_DIR}")

    completed_models = (
        set(summary_dataframe["model"].map(
            lambda name: normalize_model_name(Path(f"{name}.pt"))
        ))
        if (
            not summary_dataframe.empty
            and "model" in summary_dataframe.columns
        )
        else set()
    )

    missing_after_run = sorted(EXPECTED_MODELS - completed_models)

    if FAIL_IF_ANY_MODEL_ERROR and (errors or missing_after_run):
        details = []

        if errors:
            details.append(f"{len(errors)} model(s) with errors")

        if missing_after_run:
            details.append(
                "missing results: " + ", ".join(missing_after_run)
            )

        raise RuntimeError(
            "Recalculation was not fully completed: "
            + " | ".join(details)
            + f". See {OUTPUT_DIR / 'errors.log'}."
        )

    print(
        "Full recalculation completed: all 12 models were "
        "evaluated using the same Ultralytics version."
    )


if __name__ == "__main__":
    main()
