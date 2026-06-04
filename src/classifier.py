"""
Clasificador basado en distancia euclidiana promedio.
"""
import numpy as np

from src.config import (
    LABEL_NORMAL,
    LABEL_REVISION,
    CLASS_NAMES,
    CLASSIFIER_TYPE,
    K_NEIGHBORS,
)


def predict_by_average_distance(
    z: np.ndarray,
    x_train_pca: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """
    Clasifica una imagen usando distancia euclidiana promedio.

    Esta función se conserva como línea base experimental.

    Procedimiento:
        1. Se separan los vectores PCA de referencia por clase.
        2. Se calcula la distancia euclidiana de la imagen evaluada hacia
           todos los vectores de cada clase.
        3. Se obtiene la distancia promedio a Normal y a Revisión.
        4. Se asigna la clase con menor distancia promedio.

    Limitación:
        Puede ser débil cuando una clase agrupa imágenes muy heterogéneas,
        como ocurre con la clase 'requiere revisión humana'.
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
        "classifier": "average_distance",
    }


def predict_by_knn_distance(
    z: np.ndarray,
    x_train_pca: np.ndarray,
    y_train: np.ndarray,
    k_neighbors: int = K_NEIGHBORS,
) -> dict:
    """
    Clasifica una imagen usando k vecinos más cercanos en el espacio PCA.

    Procedimiento matemático:
        1. Cada imagen está representada como un vector z en el espacio PCA.
        2. Se calcula la distancia euclidiana entre z y cada vector de referencia.
        3. Se seleccionan los k vectores más cercanos.
        4. Se asigna la clase mayoritaria entre esos k vecinos.

    Ventaja:
        Es más local que la distancia promedio global. Por ello, puede funcionar
        mejor cuando la clase 'requiere revisión humana' contiene escenas distintas
        entre sí, como robos, peleas, forcejeos o intrusiones.
    """

    if x_train_pca is None or len(x_train_pca) == 0:
        raise ValueError("El conjunto de referencia PCA está vacío.")

    distances = np.linalg.norm(x_train_pca - z, axis=1)

    k_real = min(k_neighbors, len(distances))

    nearest_indices = np.argsort(distances)[:k_real]
    nearest_labels = y_train[nearest_indices]
    nearest_distances = distances[nearest_indices]

    normal_votes = int(np.sum(nearest_labels == LABEL_NORMAL))
    revision_votes = int(np.sum(nearest_labels == LABEL_REVISION))

    # En caso de empate, se prioriza 'requiere revisión humana'.
    # Esto es coherente con un sistema de apoyo a vigilancia, donde es preferible
    # generar una alerta revisable antes que omitir una posible escena relevante.
    if revision_votes >= normal_votes:
        predicted_label = LABEL_REVISION
    else:
        predicted_label = LABEL_NORMAL

    if normal_votes > 0:
        avg_distance_normal = float(
            np.mean(nearest_distances[nearest_labels == LABEL_NORMAL])
        )
    else:
        avg_distance_normal = None

    if revision_votes > 0:
        avg_distance_revision = float(
            np.mean(nearest_distances[nearest_labels == LABEL_REVISION])
        )
    else:
        avg_distance_revision = None

    return {
        "predicted_label": predicted_label,
        "predicted_class": CLASS_NAMES[predicted_label],
        "distance_normal": avg_distance_normal,
        "distance_revision": avg_distance_revision,
        "knn_normal_votes": normal_votes,
        "knn_revision_votes": revision_votes,
        "k_neighbors": k_real,
        "classifier": "knn",
    }


def predict_one(
    z: np.ndarray,
    x_train_pca: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """
    Clasifica una muestra individual según el clasificador definido en config.yml.

    Clasificadores disponibles:
        - average_distance
        - knn
    """

    if CLASSIFIER_TYPE == "average_distance":
        return predict_by_average_distance(
            z=z,
            x_train_pca=x_train_pca,
            y_train=y_train,
        )

    if CLASSIFIER_TYPE == "knn":
        return predict_by_knn_distance(
            z=z,
            x_train_pca=x_train_pca,
            y_train=y_train,
            k_neighbors=K_NEIGHBORS,
        )

    raise ValueError(f"Clasificador no soportado: {CLASSIFIER_TYPE}")


def predict_batch(
    x_test_pca: np.ndarray,
    x_train_pca: np.ndarray,
    y_train: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    """
    Aplica el clasificador configurado a varias imágenes de prueba.

    Retorna:
        y_pred:
            Arreglo con las etiquetas predichas.

        details:
            Lista de diccionarios con información de distancias,
            votos y clase predicha por cada imagen.
    """

    predictions = []
    details = []

    for z in x_test_pca:
        result = predict_one(
            z=z,
            x_train_pca=x_train_pca,
            y_train=y_train,
        )

        predictions.append(result["predicted_label"])
        details.append(result)

    return np.array(predictions), details
