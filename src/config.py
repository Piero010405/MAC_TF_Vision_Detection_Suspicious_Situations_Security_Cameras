"""
Configuración centralizada para el proyecto de clasificación de imágenes médicas.
"""
from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yml"


def load_yaml_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {config_path}")

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config is None:
        raise ValueError("El archivo config.yml está vacío o tiene formato inválido.")

    return config


CONFIG = load_yaml_config()


# ============================================================
# Dataset
# ============================================================

KAGGLE_DATASET = CONFIG["dataset"]["kaggle_dataset"]

DATASET_LOCAL_PATH_RAW = CONFIG["dataset"].get("local_path", "")

if DATASET_LOCAL_PATH_RAW:
    DATASET_LOCAL_PATH = Path(DATASET_LOCAL_PATH_RAW)
else:
    DATASET_LOCAL_PATH = None

DATA_DIR = ROOT_DIR / "data"

SELECTED_DATA_DIR = ROOT_DIR / CONFIG["dataset"]["selected_dir"]
SELECTED_METADATA_PATH = SELECTED_DATA_DIR / CONFIG["dataset"]["selected_metadata_file"]

NORMAL_DIR = SELECTED_DATA_DIR / CONFIG["dataset"]["folders"]["normal"]
REVISION_DIR = SELECTED_DATA_DIR / CONFIG["dataset"]["folders"]["revision"]

N_NORMAL_IMAGES = int(CONFIG["dataset"]["sample"]["n_normal_images"])
N_REVISION_IMAGES = int(CONFIG["dataset"]["sample"]["n_revision_images"])

LABEL_NORMAL = int(CONFIG["dataset"]["labels"]["normal"])
LABEL_REVISION = int(CONFIG["dataset"]["labels"]["revision"])

CLASS_NAMES = {
    LABEL_NORMAL: CONFIG["dataset"]["class_names"]["normal"],
    LABEL_REVISION: CONFIG["dataset"]["class_names"]["revision"],
}

REVISION_SOURCE_CLASSES = [
    class_name.lower()
    for class_name in CONFIG["dataset"]["revision_source_classes"]
]

VALID_IMAGE_EXTENSIONS = {
    extension.lower()
    for extension in CONFIG["dataset"]["valid_image_extensions"]
}


# ============================================================
# Preprocesamiento
# ============================================================

IMAGE_WIDTH = int(CONFIG["preprocessing"]["image_size"]["width"])
IMAGE_HEIGHT = int(CONFIG["preprocessing"]["image_size"]["height"])
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)

GAUSSIAN_BLUR_ENABLED = bool(CONFIG["preprocessing"]["gaussian_blur"]["enabled"])
GAUSSIAN_KERNEL_SIZE = int(CONFIG["preprocessing"]["gaussian_blur"]["kernel_size"])
GAUSSIAN_SIGMA = float(CONFIG["preprocessing"]["gaussian_blur"]["sigma"])

if GAUSSIAN_KERNEL_SIZE % 2 == 0:
    raise ValueError("gaussian_blur.kernel_size debe ser impar: 3, 5, 7, etc.")


# ============================================================
# Extracción de características
# ============================================================

GRADIENT_OPERATOR = CONFIG["features"]["gradient_operator"].lower()

SOBEL_KERNEL_SIZE = int(CONFIG["features"]["sobel"]["kernel_size"])
SOBEL_NORMALIZE = bool(CONFIG["features"]["sobel"]["normalize"])

if SOBEL_KERNEL_SIZE % 2 == 0:
    raise ValueError("sobel.kernel_size debe ser impar: 3, 5, 7, etc.")


# ============================================================
# Entrenamiento
# ============================================================

TEST_SIZE = float(CONFIG["training"]["test_size"])
RANDOM_STATE = int(CONFIG["training"]["random_state"])

SCALER_ENABLED = bool(CONFIG["training"]["scaler"]["enabled"])

N_COMPONENTS = int(CONFIG["training"]["pca"]["n_components"])
PCA_RANDOM_STATE = int(CONFIG["training"]["pca"]["random_state"])

CLASSIFIER_TYPE = CONFIG["training"]["classifier"]["type"].lower()
K_NEIGHBORS = int(CONFIG["training"]["classifier"]["k_neighbors"])

SUPPORTED_CLASSIFIERS = {"average_distance", "knn"}

if CLASSIFIER_TYPE not in SUPPORTED_CLASSIFIERS:
    raise ValueError(
        f"Clasificador no soportado: {CLASSIFIER_TYPE}. "
        f"Opciones válidas: {SUPPORTED_CLASSIFIERS}"
    )


# ============================================================
# Experimentos
# ============================================================

EXPERIMENTS_CONFIG = CONFIG.get("experiments", {})
EXPERIMENT_RUNS = EXPERIMENTS_CONFIG.get("runs", [])
EXPERIMENT_SELECTION_METRIC = EXPERIMENTS_CONFIG.get("selection_metric", "recall_revision")


# ============================================================
# Archivos de salida
# ============================================================

MODELS_DIR = ROOT_DIR / CONFIG["paths"]["models_dir"]
OUTPUTS_DIR = ROOT_DIR / CONFIG["paths"]["outputs_dir"]

MODEL_PATH = MODELS_DIR / CONFIG["paths"]["model_file"]
METRICS_PATH = OUTPUTS_DIR / CONFIG["paths"]["metrics_file"]
RESULTS_PATH = OUTPUTS_DIR / CONFIG["paths"]["results_file"]
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / CONFIG["paths"]["confusion_matrix_file"]

EXPERIMENTS_DIR = OUTPUTS_DIR / "experiments"
EXPERIMENTS_SUMMARY_PATH = EXPERIMENTS_DIR / "experiments_summary.csv"
BEST_EXPERIMENT_PATH = EXPERIMENTS_DIR / "best_experiment.json"
