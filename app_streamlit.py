"""
Archivo: app_streamlit.py
Descripción: Dashboard interactivo para el prototipo de clasificación de imágenes.
"""
import json

import pandas as pd
import streamlit as st

from src.config import (
    MODEL_PATH,
    METRICS_PATH,
    RESULTS_PATH,
    CONFUSION_MATRIX_PATH,
)
from src.persistence import load_model_bundle
from src.preprocessing import load_image_from_uploaded_file, preprocess_image
from src.features import extract_features
from src.classifier import predict_by_average_distance


st.set_page_config(
    page_title="Prototipo de Visión por Computadora",
    page_icon="📷",
    layout="wide",
)


@st.cache_resource
def load_model():
    """
    Carga el modelo una sola vez para mejorar el rendimiento del dashboard.
    """
    return load_model_bundle(MODEL_PATH)


def load_metrics():
    """
    Carga las métricas calculadas en la etapa de evaluación.
    """

    if not METRICS_PATH.exists():
        return None

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def predict_uploaded_image(uploaded_file, model_bundle: dict) -> dict:
    """
    Ejecuta el pipeline completo para una imagen cargada.

    Pipeline:
        imagen -> preprocesamiento -> características -> scaler -> PCA -> distancia.
    """

    image_rgb = load_image_from_uploaded_file(uploaded_file)

    gray_processed = preprocess_image(image_rgb)
    features, gradient_map = extract_features(gray_processed)

    features_2d = features.reshape(1, -1)

    scaler = model_bundle["scaler"]
    scaler_enabled = model_bundle["scaler_enabled"]
    pca = model_bundle["pca"]
    x_train_pca = model_bundle["x_train_pca"]
    y_train = model_bundle["y_train"]

    if scaler_enabled:
        features_processed = scaler.transform(features_2d)
    else:
        features_processed = features_2d

    z = pca.transform(features_processed)[0]

    prediction = predict_by_average_distance(
        z=z,
        x_train_pca=x_train_pca,
        y_train=y_train,
    )

    return {
        "image_rgb": image_rgb,
        "gray_processed": gray_processed,
        "gradient_map": gradient_map,
        "prediction": prediction,
        "z_pca": z,
    }


def main():
    st.title("📷 Prototipo de clasificación de imágenes con Sobel + PCA")

    st.markdown(
        """
        Este dashboard implementa un prototipo académico de visión por computadora.
        La imagen cargada se procesa mediante escala de grises, filtro gaussiano,
        operador Sobel, reducción de dimensionalidad con PCA y clasificación por
        distancia euclidiana promedio.
        """
    )

    try:
        model_bundle = load_model()
    except FileNotFoundError:
        st.error(
            "No se encontró el archivo del modelo. Primero ejecuta: "
            "`python -m scripts.02_train_model`"
        )
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        [
            "Clasificación de imagen",
            "Métricas del prototipo",
            "Configuración y pipeline",
        ]
    )

    with tab1:
        st.header("Clasificación de una imagen")

        uploaded_file = st.file_uploader(
            "Carga una imagen en formato JPG, PNG o BMP",
            type=["jpg", "jpeg", "png", "bmp"],
        )

        if uploaded_file is not None:
            result = predict_uploaded_image(uploaded_file, model_bundle)

            image_rgb = result["image_rgb"]
            gray_processed = result["gray_processed"]
            gradient_map = result["gradient_map"]
            prediction = result["prediction"]

            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("Imagen original")
                st.image(image_rgb, use_container_width=True)

            with col2:
                st.subheader("Escala de grises")
                st.image(gray_processed, clamp=True, use_container_width=True)

            with col3:
                st.subheader("Mapa de gradiente Sobel")
                st.image(gradient_map, clamp=True, use_container_width=True)

            st.divider()

            predicted_class = prediction["predicted_class"]
            distance_normal = prediction["distance_normal"]
            distance_revision = prediction["distance_revision"]

            if prediction["predicted_label"] == 1:
                st.warning(f"Resultado: {predicted_class}")
            else:
                st.success(f"Resultado: {predicted_class}")

            metric_col1, metric_col2, metric_col3 = st.columns(3)

            metric_col1.metric(
                "Distancia promedio a Normal",
                f"{distance_normal:.4f}",
            )

            metric_col2.metric(
                "Distancia promedio a Revisión",
                f"{distance_revision:.4f}",
            )

            metric_col3.metric(
                "Componentes PCA usados",
                model_bundle["n_components"],
            )

            st.info(
                "La salida del sistema no representa una confirmación de delito. "
                "Solo indica si la imagen debería priorizarse para revisión humana."
            )

    with tab2:
        st.header("Métricas del prototipo")

        metrics = load_metrics()

        if metrics is None:
            st.warning(
                "No se encontró el archivo de métricas. Primero ejecuta el entrenamiento."
            )
        else:
            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            col2.metric("Precisión revisión", f"{metrics['precision_revision']:.4f}")
            col3.metric("Sensibilidad revisión", f"{metrics['recall_revision']:.4f}")
            col4.metric("Imágenes evaluadas", metrics["n_test"])

            st.markdown("### Parámetros del modelo")

            params_df = pd.DataFrame(
                [
                    {
                        "Parámetro": "Tamaño de imagen",
                        "Valor": str(metrics["image_size"]),
                    },
                    {
                        "Parámetro": "Dimensión inicial del vector",
                        "Valor": metrics["original_feature_dim"],
                    },
                    {
                        "Parámetro": "Componentes PCA",
                        "Valor": metrics["n_components_pca"],
                    },
                    {
                        "Parámetro": "Varianza explicada acumulada",
                        "Valor": round(metrics["explained_variance_ratio_sum"], 4),
                    },
                    {
                        "Parámetro": "StandardScaler",
                        "Valor": metrics["scaler_enabled"],
                    },
                    {
                        "Parámetro": "Total de imágenes",
                        "Valor": metrics["n_images_total"],
                    },
                    {
                        "Parámetro": "Train",
                        "Valor": metrics["n_train"],
                    },
                    {
                        "Parámetro": "Test",
                        "Valor": metrics["n_test"],
                    },
                ]
            )

            st.dataframe(params_df, use_container_width=True)

            st.markdown("### Matriz de confusión")

            if CONFUSION_MATRIX_PATH.exists():
                st.image(str(CONFUSION_MATRIX_PATH), use_container_width=False)
            else:
                st.warning("No se encontró la imagen de matriz de confusión.")

            st.markdown("### Resultados de prueba")

            if RESULTS_PATH.exists():
                results_df = pd.read_csv(RESULTS_PATH)
                st.dataframe(results_df, use_container_width=True)
            else:
                st.warning("No se encontró resultados_prueba.csv.")

    with tab3:
        st.header("Configuración y pipeline")

        config_snapshot = model_bundle.get("config", {})

        st.markdown("### Configuración cargada en el modelo")

        st.json(config_snapshot)

        st.markdown("### Flujo matemático del prototipo")

        st.code(
            """
Imagen
  ↓
Escala de grises
  ↓
Filtro gaussiano
  ↓
Sobel X + Sobel Y
  ↓
Magnitud del gradiente
  ↓
Vector de características
  ↓
StandardScaler
  ↓
PCA
  ↓
Distancia euclidiana promedio
  ↓
Normal / Requiere revisión humana
            """,
            language="text",
        )

        st.markdown(
            """
            **Interpretación:**  
            El prototipo transforma una imagen en una matriz numérica, calcula
            cambios de intensidad mediante Sobel, reduce la dimensionalidad con PCA
            y clasifica la imagen según su cercanía promedio a los grupos de referencia.
            """
        )


if __name__ == "__main__":
    main()
