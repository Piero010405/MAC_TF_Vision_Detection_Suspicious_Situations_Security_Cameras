"""
Persistence module for saving and loading the model bundle.
"""
from pathlib import Path

import joblib


def save_model_bundle(model_bundle: dict, model_path: Path) -> None:
    """
    Guarda el paquete completo del prototipo.

    Incluye:
        - PCA entrenado.
        - Scaler entrenado.
        - Vectores PCA de referencia.
        - Etiquetas de referencia.
        - Parámetros del pipeline.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, model_path)


def load_model_bundle(model_path: Path) -> dict:
    """
    Carga el paquete del modelo desde disco.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo: {model_path}")

    return joblib.load(model_path)
