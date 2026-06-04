"""
Preprocesamiento de imágenes para el pipeline matemático.
"""
import cv2
import numpy as np
from PIL import Image

from src.config import (
    IMAGE_SIZE,
    GAUSSIAN_BLUR_ENABLED,
    GAUSSIAN_KERNEL_SIZE,
    GAUSSIAN_SIGMA,
)


def load_image_from_path(image_path: str | bytes) -> np.ndarray:
    """
    Carga una imagen desde disco usando OpenCV.

    Retorna:
        Imagen en formato BGR, formato por defecto de OpenCV.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"No se pudo cargar la imagen: {image_path}")

    return image


def load_image_from_uploaded_file(uploaded_file) -> np.ndarray:
    """
    Carga una imagen desde Streamlit.

    Streamlit entrega un archivo cargado por el usuario.
    Se usa PIL para leerlo y se convierte a arreglo NumPy en formato RGB.
    """

    pil_image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(pil_image)

    return image_rgb


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Preprocesa una imagen para el pipeline matemático.

    Pasos:
        1. Convertir a escala de grises.
        2. Redimensionar al tamaño definido en config.yml.
        3. Aplicar filtro gaussiano si está habilitado.

    Retorna:
        Imagen preprocesada en escala de grises.
    """

    if image is None:
        raise ValueError("La imagen recibida es None.")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray_resized = cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    if GAUSSIAN_BLUR_ENABLED:
        gray_resized = cv2.GaussianBlur(
            gray_resized,
            (GAUSSIAN_KERNEL_SIZE, GAUSSIAN_KERNEL_SIZE),
            GAUSSIAN_SIGMA,
        )

    return gray_resized
