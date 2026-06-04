"""
Dataset handling module.
"""
import random
import shutil
from pathlib import Path

import pandas as pd

from src.config import (
    VALID_IMAGE_EXTENSIONS,
    REVISION_SOURCE_CLASSES,
    LABEL_NORMAL,
    LABEL_REVISION,
    CLASS_NAMES,
)


def find_images_recursively(base_path: str | Path) -> list[Path]:
    """
    Busca imágenes de forma recursiva dentro de una carpeta.

    Esto permite encontrar imágenes aunque el dataset tenga subcarpetas.
    """

    base_path = Path(base_path)

    image_paths = [
        path
        for path in base_path.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ]

    return image_paths


def infer_binary_label_from_path(image_path: Path) -> int | None:
    """
    Infere la etiqueta binaria desde la ruta de la imagen.

    Reglas:
        - Si la ruta contiene 'normal', etiqueta Normal.
        - Si la ruta contiene alguna clase configurada como anomalía,
          etiqueta Requiere revisión humana.
        - Si no coincide, se ignora.
    """

    parts_text = " ".join(part.lower() for part in image_path.parts)

    if "normal" in parts_text:
        return LABEL_NORMAL

    for class_name in REVISION_SOURCE_CLASSES:
        if class_name in parts_text:
            return LABEL_REVISION

    return None


def build_image_index(dataset_path: str | Path) -> pd.DataFrame:
    """
    Construye un índice de imágenes válidas.

    Retorna columnas:
        - image_path
        - label
        - class_name
    """

    image_paths = find_images_recursively(dataset_path)
    records = []

    for image_path in image_paths:
        label = infer_binary_label_from_path(image_path)

        if label is None:
            continue

        records.append(
            {
                "image_path": str(image_path),
                "label": label,
                "class_name": CLASS_NAMES[label],
            }
        )

    return pd.DataFrame(records)


def select_balanced_sample(
    df: pd.DataFrame,
    n_normal: int,
    n_revision: int,
    random_state: int,
) -> pd.DataFrame:
    """
    Selecciona una muestra balanceada.

    Si no hay suficientes imágenes para una clase, usa las disponibles.
    """

    random.seed(random_state)

    df_normal = df[df["label"] == LABEL_NORMAL].copy()
    df_revision = df[df["label"] == LABEL_REVISION].copy()

    if df_normal.empty:
        raise ValueError("No se encontraron imágenes normales en el dataset.")

    if df_revision.empty:
        raise ValueError("No se encontraron imágenes de revisión en el dataset.")

    n_normal_real = min(n_normal, len(df_normal))
    n_revision_real = min(n_revision, len(df_revision))

    sample_normal = df_normal.sample(n=n_normal_real, random_state=random_state)
    sample_revision = df_revision.sample(n=n_revision_real, random_state=random_state)

    sample = pd.concat([sample_normal, sample_revision], ignore_index=True)
    sample = sample.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return sample


def copy_selected_images(sample_df: pd.DataFrame, normal_dir: Path, revision_dir: Path) -> None:
    """
    Copia la muestra seleccionada a:

        data/selected/Normal
        data/selected/Revision
    """

    normal_dir.mkdir(parents=True, exist_ok=True)
    revision_dir.mkdir(parents=True, exist_ok=True)

    for folder in [normal_dir, revision_dir]:
        for file in folder.glob("*"):
            if file.is_file():
                file.unlink()

    counters = {
        LABEL_NORMAL: 0,
        LABEL_REVISION: 0,
    }

    for _, row in sample_df.iterrows():
        source_path = Path(row["image_path"])
        label = int(row["label"])

        counters[label] += 1

        if label == LABEL_NORMAL:
            target_dir = normal_dir
            prefix = "normal"
        else:
            target_dir = revision_dir
            prefix = "revision"

        target_path = target_dir / f"{prefix}_{counters[label]:04d}{source_path.suffix.lower()}"

        shutil.copy2(source_path, target_path)


def load_selected_dataset(selected_data_dir: Path) -> pd.DataFrame:
    """
    Carga el dataset ya preparado desde data/selected.
    """

    records = []

    normal_dir = selected_data_dir / "Normal"
    revision_dir = selected_data_dir / "Revision"

    for image_path in normal_dir.glob("*"):
        if image_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
            records.append(
                {
                    "image_path": str(image_path),
                    "label": LABEL_NORMAL,
                    "class_name": CLASS_NAMES[LABEL_NORMAL],
                }
            )

    for image_path in revision_dir.glob("*"):
        if image_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
            records.append(
                {
                    "image_path": str(image_path),
                    "label": LABEL_REVISION,
                    "class_name": CLASS_NAMES[LABEL_REVISION],
                }
            )

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No se encontraron imágenes en data/selected.")

    return df
