"""
01_prepare_dataset.py - Script para preparar una muestra balanceada del dataset UCF Crime.
"""
from pathlib import Path

import kagglehub

from src.config import (
    KAGGLE_DATASET,
    DATASET_LOCAL_PATH,
    N_NORMAL_IMAGES,
    N_REVISION_IMAGES,
    RANDOM_STATE,
    NORMAL_DIR,
    REVISION_DIR,
    SELECTED_METADATA_PATH,
)
from src.dataset import (
    build_image_index,
    select_balanced_sample,
    copy_selected_images,
)


def resolve_dataset_path() -> Path:
    if DATASET_LOCAL_PATH is not None:
        dataset_path = Path(DATASET_LOCAL_PATH)

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"La ruta configurada en dataset.local_path no existe: {dataset_path}"
            )

        print("Usando dataset local configurado en config.yml.")
        print(f"Ruta del dataset local: {dataset_path}")

        return dataset_path

    print("Descargando o localizando dataset desde KaggleHub...")
    print(f"Dataset configurado: {KAGGLE_DATASET}")

    dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)

    print(f"Ruta del dataset KaggleHub: {dataset_path}")

    return Path(dataset_path)


def main() -> None:
    dataset_path = resolve_dataset_path()

    print("\nIndexando imágenes...")

    df = build_image_index(dataset_path)

    if df.empty:
        raise ValueError(
            "No se encontraron imágenes compatibles con las clases definidas en config.yml."
        )

    print("\nResumen de imágenes encontradas:")
    print(df["class_name"].value_counts())

    print("\nResumen por clase fuente:")
    print(df["source_class"].value_counts())

    print("\nSeleccionando muestra balanceada...")

    sample_df = select_balanced_sample(
        df=df,
        n_normal=N_NORMAL_IMAGES,
        n_revision=N_REVISION_IMAGES,
        random_state=RANDOM_STATE,
    )

    print("\nMuestra seleccionada:")
    print(sample_df["class_name"].value_counts())

    print("\nMuestra por clase fuente:")
    print(sample_df["source_class"].value_counts())

    print("\nCopiando imágenes a data/selected y guardando metadata...")

    copy_selected_images(
        sample_df=sample_df,
        normal_dir=NORMAL_DIR,
        revision_dir=REVISION_DIR,
    )

    print("\nProceso terminado correctamente.")
    print(f"Imágenes normales copiadas en: {NORMAL_DIR}")
    print(f"Imágenes de revisión copiadas en: {REVISION_DIR}")
    print(f"Metadata guardada en: {SELECTED_METADATA_PATH}")


if __name__ == "__main__":
    main()
