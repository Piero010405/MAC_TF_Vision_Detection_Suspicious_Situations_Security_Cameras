"""
02_train_model.py - Script para entrenar el modelo prototipo con el dataset seleccionado.
"""
import pandas as pd
import numpy as np

from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    CONFIG,
    SELECTED_DATA_DIR,
    MODEL_PATH,
    METRICS_PATH,
    RESULTS_PATH,
    CONFUSION_MATRIX_PATH,
    IMAGE_SIZE,
    N_COMPONENTS,
    TEST_SIZE,
    RANDOM_STATE,
    PCA_RANDOM_STATE,
    SCALER_ENABLED,
    CLASSIFIER_TYPE,
    K_NEIGHBORS,
    CLASS_NAMES,
)
from src.dataset import load_selected_dataset
from src.preprocessing import load_image_from_path, preprocess_image
from src.features import extract_features
from src.classifier import predict_batch
from src.evaluation import compute_metrics, save_metrics, plot_confusion_matrix
from src.persistence import save_model_bundle


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Convierte imágenes en una matriz de características.

    Pipeline por imagen:
        1. Cargar imagen desde disco.
        2. Convertir a escala de grises.
        3. Redimensionar según config.yml.
        4. Aplicar filtro gaussiano.
        5. Extraer características con el operador configurado.
        6. Aplanar la matriz de gradientes en un vector.

    Retorna:
        X:
            Matriz de características con forma:
            número de imágenes x número de características.

        y:
            Vector de etiquetas.

        paths:
            Lista de rutas de imágenes procesadas.
    """

    features_list = []
    labels = []
    paths = []

    total = len(df)

    for index, (_, row) in enumerate(df.iterrows(), start=1):
        image_path = row["image_path"]
        label = int(row["label"])

        image = load_image_from_path(image_path)
        gray_processed = preprocess_image(image)
        features, _ = extract_features(gray_processed)

        features_list.append(features)
        labels.append(label)
        paths.append(image_path)

        if index % 500 == 0 or index == total:
            print(f"  Imágenes procesadas: {index}/{total}")

    X = np.vstack(features_list)
    y = np.array(labels)

    return X, y, paths


def main() -> None:
    """
    Entrena y evalúa el prototipo:

        Imagen
          ↓
        Preprocesamiento
          ↓
        Gradiente Sobel
          ↓
        Vector de características
          ↓
        StandardScaler
          ↓
        PCA
          ↓
        Clasificador configurado:
            - average_distance
            - knn

    El modelo exportado incluye todos los objetos necesarios para inferencia:
        - configuración,
        - scaler,
        - PCA,
        - vectores PCA de referencia,
        - etiquetas de referencia.
    """

    print("Cargando dataset seleccionado...")

    df = load_selected_dataset(SELECTED_DATA_DIR)

    print("\nImágenes disponibles:")
    print(df["class_name"].value_counts())

    print("\nExtrayendo características...")

    X, y, paths = build_feature_matrix(df)

    print(f"\nMatriz X generada: {X.shape}")
    print(f"Vector y generado: {y.shape}")

    print("\nDividiendo train/test...")

    X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
        X,
        y,
        paths,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Train: {X_train.shape}")
    print(f"Test: {X_test.shape}")

    if SCALER_ENABLED:
        print("\nNormalizando características con StandardScaler...")

        scaler = StandardScaler()
        X_train_processed = scaler.fit_transform(X_train)
        X_test_processed = scaler.transform(X_test)
    else:
        print("\nNormalización desactivada desde config.yml.")

        scaler = None
        X_train_processed = X_train
        X_test_processed = X_test

    n_components_real = min(
        N_COMPONENTS,
        X_train_processed.shape[0],
        X_train_processed.shape[1],
    )

    print(f"\nAplicando PCA con {n_components_real} componentes...")

    pca = PCA(
        n_components=n_components_real,
        random_state=PCA_RANDOM_STATE,
    )

    X_train_pca = pca.fit_transform(X_train_processed)
    X_test_pca = pca.transform(X_test_processed)

    explained_variance = float(np.sum(pca.explained_variance_ratio_))

    print(f"Varianza explicada acumulada: {explained_variance:.4f}")

    print("\nClasificando con el método configurado...")
    print(f"Clasificador: {CLASSIFIER_TYPE}")

    if CLASSIFIER_TYPE == "knn":
        print(f"k vecinos: {K_NEIGHBORS}")

    y_pred, prediction_details = predict_batch(
        x_test_pca=X_test_pca,
        x_train_pca=X_train_pca,
        y_train=y_train,
    )

    print("\nCalculando métricas...")

    metrics = compute_metrics(y_test, y_pred)

    metrics["n_images_total"] = int(len(df))
    metrics["n_train"] = int(len(y_train))
    metrics["n_test"] = int(len(y_test))
    metrics["image_size"] = IMAGE_SIZE
    metrics["original_feature_dim"] = int(X.shape[1])
    metrics["n_components_pca"] = int(n_components_real)
    metrics["explained_variance_ratio_sum"] = explained_variance
    metrics["scaler_enabled"] = SCALER_ENABLED
    metrics["classifier_type"] = CLASSIFIER_TYPE
    metrics["k_neighbors"] = K_NEIGHBORS if CLASSIFIER_TYPE == "knn" else None
    metrics["config_snapshot"] = CONFIG

    save_metrics(metrics, METRICS_PATH)
    plot_confusion_matrix(metrics, CONFUSION_MATRIX_PATH)

    print("\nGuardando resultados de prueba...")

    results_records = []

    for path, real, pred, detail in zip(paths_test, y_test, y_pred, prediction_details):
        results_records.append(
            {
                "image_path": path,
                "real_label": int(real),
                "real_class": CLASS_NAMES[int(real)],
                "predicted_label": int(pred),
                "predicted_class": CLASS_NAMES[int(pred)],
                "distance_normal": detail.get("distance_normal"),
                "distance_revision": detail.get("distance_revision"),
                "classifier": detail.get("classifier"),
                "knn_normal_votes": detail.get("knn_normal_votes"),
                "knn_revision_votes": detail.get("knn_revision_votes"),
                "k_neighbors": detail.get("k_neighbors"),
                "correct": int(real) == int(pred),
            }
        )

    results_df = pd.DataFrame(results_records)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")

    print("\nExportando modelo...")

    model_bundle = {
        "config": CONFIG,
        "scaler": scaler,
        "scaler_enabled": SCALER_ENABLED,
        "pca": pca,
        "x_train_pca": X_train_pca,
        "y_train": y_train,
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "n_components": n_components_real,
        "original_feature_dim": int(X.shape[1]),
        "explained_variance_ratio_sum": explained_variance,
        "classifier_type": CLASSIFIER_TYPE,
        "k_neighbors": K_NEIGHBORS if CLASSIFIER_TYPE == "knn" else None,
    }

    save_model_bundle(model_bundle, MODEL_PATH)

    print("\nEntrenamiento finalizado correctamente.")
    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"Métricas guardadas en: {METRICS_PATH}")
    print(f"Resultados guardados en: {RESULTS_PATH}")
    print(f"Matriz de confusión guardada en: {CONFUSION_MATRIX_PATH}")

    print("\nResumen de métricas:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precisión revisión: {metrics['precision_revision']:.4f}")
    print(f"Sensibilidad revisión: {metrics['recall_revision']:.4f}")
    print(f"Clasificador: {metrics['classifier_type']}")

    if metrics["classifier_type"] == "knn":
        print(f"k vecinos: {metrics['k_neighbors']}")


if __name__ == "__main__":
    main()
