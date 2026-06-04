"""
Clasificador basado en distancia euclidiana promedio.
"""
import numpy as np

from src.config import LABEL_NORMAL, LABEL_REVISION, CLASS_NAMES


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calcula la distancia euclidiana entre dos vectores.
    """
    return float(np.linalg.norm(a - b))


def predict_by_average_distance(
    z: np.ndarray,
    x_train_pca: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """
    Clasifica una imagen usando distancia euclidiana promedio.

    z:
        Vector PCA de la imagen evaluada.

    x_train_pca:
        Vectores PCA del conjunto de referencia.

    y_train:
        Etiquetas del conjunto de referencia.

    Regla:
        Se calcula la distancia promedio de z al grupo Normal y al grupo Revisión.
        La imagen se asigna al grupo con menor distancia promedio.

    Retorna:
        Diccionario con etiqueta, nombre de clase y distancias.
    """

    normal_vectors = x_train_pca[y_train == LABEL_NORMAL]
    revision_vectors = x_train_pca[y_train == LABEL_REVISION]

    if len(normal_vectors) == 0:
        raise ValueError("No hay vectores normales en el conjunto de referencia.")

    if len(revision_vectors) == 0:
        raise ValueError("No hay vectores de revisión en el conjunto de referencia.")

    distances_normal = np.linalg.norm(normal_vectors - z, axis=1)
    distances_revision = np.linalg.norm(revision_vectors - z, axis=1)

    avg_distance_normal = float(np.mean(distances_normal))
    avg_distance_revision = float(np.mean(distances_revision))

    if avg_distance_normal < avg_distance_revision:
        predicted_label = LABEL_NORMAL
    else:
        predicted_label = LABEL_REVISION

    return {
        "predicted_label": predicted_label,
        "predicted_class": CLASS_NAMES[predicted_label],
        "distance_normal": avg_distance_normal,
        "distance_revision": avg_distance_revision,
    }


def predict_batch_by_average_distance(
    x_test_pca: np.ndarray,
    x_train_pca: np.ndarray,
    y_train: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    """
    Aplica el clasificador a varias imágenes de prueba.

    Retorna:
        y_pred: arreglo de etiquetas predichas.
        details: lista con distancias por cada imagen.
    """

    predictions = []
    details = []

    for z in x_test_pca:
        result = predict_by_average_distance(z, x_train_pca, y_train)
        predictions.append(result["predicted_label"])
        details.append(result)

    return np.array(predictions), details
