"""
Dataset handling module.
"""
import re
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
    SELECTED_METADATA_PATH,
)


def find_images_recursively(base_path: str | Path) -> list[Path]:
    base_path = Path(base_path)

    image_paths = [
        path
        for path in base_path.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ]

    return image_paths


def infer_source_class_from_path(image_path: Path) -> str | None:
    parts_text = " ".join(part.lower() for part in image_path.parts)

    if "normal" in parts_text:
        return "normal"

    for class_name in REVISION_SOURCE_CLASSES:
        if class_name in parts_text:
            return class_name

    return None


def infer_binary_label_from_path(image_path: Path) -> int | None:
    source_class = infer_source_class_from_path(image_path)

    if source_class is None:
        return None

    if source_class == "normal":
        return LABEL_NORMAL

    return LABEL_REVISION


def infer_group_id_from_path(image_path: Path) -> str:
    """
    Intenta obtener un identificador de grupo/video desde la ruta.

    Como el dataset proviene de frames extraídos de videos, muchas imágenes
    pueden ser muy parecidas si pertenecen al mismo video. Este group_id
    permite hacer splits más estrictos para evitar que frames del mismo video
    caigan simultáneamente en train y test.

    Estrategia:
        1. Se usa el nombre del archivo sin extensión.
        2. Se eliminan sufijos numéricos típicos de frames.
        3. Se combina con la carpeta padre para reducir ambigüedad.
    """

    parent = image_path.parent.name.lower()
    stem = image_path.stem.lower()

    # Remueve patrones finales tipo _0001, -0001, frame_0001, etc.
    cleaned = re.sub(r"([_\- ]?frame)?[_\- ]?\d+$", "", stem)
    cleaned = re.sub(r"[_\- ]+$", "", cleaned)

    if not cleaned:
        cleaned = stem

    return f"{parent}__{cleaned}"


def build_image_index(dataset_path: str | Path) -> pd.DataFrame:
    image_paths = find_images_recursively(dataset_path)
    records = []

    for image_path in image_paths:
        label = infer_binary_label_from_path(image_path)

        if label is None:
            continue

        source_class = infer_source_class_from_path(image_path)
        group_id = infer_group_id_from_path(image_path)

        records.append(
            {
                "original_path": str(image_path),
                "image_path": str(image_path),
                "label": label,
                "class_name": CLASS_NAMES[label],
                "source_class": source_class,
                "group_id": group_id,
            }
        )

    return pd.DataFrame(records)


def select_balanced_sample(
    df: pd.DataFrame,
    n_normal: int,
    n_revision: int,
    random_state: int,
) -> pd.DataFrame:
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
    Copia imágenes seleccionadas y guarda metadata trazable.

    Genera:
        data/selected/Normal
        data/selected/Revision
        data/selected/selected_metadata.csv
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

    metadata_records = []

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

        metadata_records.append(
            {
                "image_path": str(target_path),
                "original_path": row.get("original_path", str(source_path)),
                "label": label,
                "class_name": CLASS_NAMES[label],
                "source_class": row.get("source_class", None),
                "group_id": row.get("group_id", infer_group_id_from_path(source_path)),
            }
        )

    metadata_df = pd.DataFrame(metadata_records)
    SELECTED_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    metadata_df.to_csv(SELECTED_METADATA_PATH, index=False, encoding="utf-8-sig")


def load_selected_dataset(selected_data_dir: Path) -> pd.DataFrame:
    """
    Carga el dataset seleccionado.

    Prioridad:
        1. Si existe selected_metadata.csv, lo usa.
        2. Si no existe, reconstruye información básica desde carpetas.
    """

    if SELECTED_METADATA_PATH.exists():
        df = pd.read_csv(SELECTED_METADATA_PATH)

        required = {"image_path", "label", "class_name"}

        if not required.issubset(set(df.columns)):
            raise ValueError(
                f"El archivo {SELECTED_METADATA_PATH} no tiene las columnas requeridas: {required}"
            )

        if "group_id" not in df.columns:
            df["group_id"] = df["image_path"].apply(lambda x: Path(x).stem)

        return df

    records = []

    normal_dir = selected_data_dir / "Normal"
    revision_dir = selected_data_dir / "Revision"

    for image_path in normal_dir.glob("*"):
        if image_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
            records.append(
                {
                    "image_path": str(image_path),
                    "original_path": str(image_path),
                    "label": LABEL_NORMAL,
                    "class_name": CLASS_NAMES[LABEL_NORMAL],
                    "source_class": "normal",
                    "group_id": image_path.stem,
                }
            )

    for image_path in revision_dir.glob("*"):
        if image_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
            records.append(
                {
                    "image_path": str(image_path),
                    "original_path": str(image_path),
                    "label": LABEL_REVISION,
                    "class_name": CLASS_NAMES[LABEL_REVISION],
                    "source_class": "revision",
                    "group_id": image_path.stem,
                }
            )

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No se encontraron imágenes en data/selected.")

    return df
