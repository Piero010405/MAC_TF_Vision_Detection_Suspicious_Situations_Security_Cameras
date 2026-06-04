"""
Features.py - Extracción de características visuales para detección de situaciones sospechosas.
"""
import cv2
import numpy as np

from src.config import (
    GRADIENT_OPERATOR,
    SOBEL_KERNEL_SIZE,
    SOBEL_NORMALIZE,
)


def extract_sobel_features(gray_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Extrae características visuales usando el operador Sobel.

    El operador Sobel aproxima derivadas parciales:
        Gx: cambio de intensidad en dirección horizontal.
        Gy: cambio de intensidad en dirección vertical.

    Luego se calcula la magnitud:
        G = sqrt(Gx^2 + Gy^2)

    Retorna:
        features: vector aplanado de características.
        magnitude_norm: mapa Sobel normalizado para visualización.
    """

    if gray_image is None:
        raise ValueError("La imagen preprocesada es None.")

    gray_float = gray_image.astype(np.float32)

    sobel_x = cv2.Sobel(
        gray_float,
        cv2.CV_32F,
        1,
        0,
        ksize=SOBEL_KERNEL_SIZE,
    )

    sobel_y = cv2.Sobel(
        gray_float,
        cv2.CV_32F,
        0,
        1,
        ksize=SOBEL_KERNEL_SIZE,
    )

    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

    if SOBEL_NORMALIZE:
        max_value = np.max(magnitude)

        if max_value > 0:
            magnitude = magnitude / max_value

    features = magnitude.flatten().astype(np.float32)

    return features, magnitude


def extract_features(gray_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Función general de extracción de características.

    Actualmente se usa Sobel porque es el operador elegido para el prototipo.
    Si en el futuro se desea probar Scharr o Laplacian, se puede extender
    esta función sin cambiar el resto del pipeline.
    """

    if GRADIENT_OPERATOR == "sobel":
        return extract_sobel_features(gray_image)

    raise ValueError(f"Operador de gradiente no soportado: {GRADIENT_OPERATOR}")
