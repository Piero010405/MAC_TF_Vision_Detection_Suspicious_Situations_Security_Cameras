"""
01_prepare_dataset.py - Script para preparar una muestra balanceada del dataset UCF Crime.
"""
import kagglehub

from src.config import (
    KAGGLE_DATASET,
    N_NORMAL_IMAGES,
    N_REVISION_IMAGES,
    RANDOM_STATE,
    NORMAL_DIR,
    REVISION_DIR,
)
from src.dataset import (
    build_image_index,
    select_balanced_sample,
    copy_selected_images,
)


def main() -> None:
    """
    Prepara una muestra balanceada del dataset UCF Crime.

    Resultado:
        data/selected/Normal
        data/selected/Revision
    """

    print("Descargando o localizando dataset desde KaggleHub...")
    print(f"Dataset configurado: {KAGGLE_DATASET}")

    dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)

    print(f"Ruta del dataset: {dataset_path}")
    print("Indexando imágenes...")

    df = build_image_index(dataset_path)

    if df.empty:
        raise ValueError(
            "No se encontraron imágenes compatibles con las clases definidas en config.yml."
        )

    print("\nResumen de imágenes encontradas:")
    print(df["class_name"].value_counts())

    print("\nSeleccionando muestra balanceada...")

    sample_df = select_balanced_sample(
        df=df,
        n_normal=N_NORMAL_IMAGES,
        n_revision=N_REVISION_IMAGES,
        random_state=RANDOM_STATE,
    )

    print("\nMuestra seleccionada:")
    print(sample_df["class_name"].value_counts())

    print("\nCopiando imágenes a data/selected...")

    copy_selected_images(
        sample_df=sample_df,
        normal_dir=NORMAL_DIR,
        revision_dir=REVISION_DIR,
    )

    print("\nProceso terminado correctamente.")
    print(f"Imágenes normales copiadas en: {NORMAL_DIR}")
    print(f"Imágenes de revisión copiadas en: {REVISION_DIR}")


if __name__ == "__main__":
    main()
