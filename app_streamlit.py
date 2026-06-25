"""
Archivo: app_streamlit.py
Descripción:
Dashboard interactivo para el prototipo de clasificación de imágenes.

Permite:
1. Cargar una imagen desde el dispositivo.
2. Seleccionar una imagen de demostración incluida en el repositorio.
3. Procesar la imagen con Sobel + PCA.
4. Clasificarla con el modelo final exportado.
5. Visualizar métricas, matriz de confusión, experimentos y pipeline matemático.

Nota para deploy:
La galería usa la carpeta demo_images/, por lo que funciona en Streamlit Cloud
sin depender de rutas locales como D:/Personal/... ni del dataset completo.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    MODEL_PATH,
    METRICS_PATH,
    RESULTS_PATH,
    CONFUSION_MATRIX_PATH,
    OUTPUTS_DIR,
)
from src.persistence import load_model_bundle
from src.preprocessing import (
    load_image_from_uploaded_file,
    load_image_from_path,
    preprocess_image,
)
from src.features import extract_features
from src.classifier import predict_one


# ============================================================
# Rutas para demo en Streamlit Cloud
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent
DEMO_IMAGES_DIR = ROOT_DIR / "demo_images"
VALID_DEMO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# Configuración general
# ============================================================

st.set_page_config(
    page_title="Prototipo de Visión por Computadora",
    page_icon="📷",
    layout="wide",
)


# ============================================================
# Estilos
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }

    .subtitle {
        font-size: 1.05rem;
        color: #B9BDC7;
        margin-bottom: 1.5rem;
    }

    .section-card {
        background-color: #171A21;
        border: 1px solid #2B2F3A;
        border-radius: 16px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }

    .metric-card {
        background-color: #11141A;
        border: 1px solid #2B2F3A;
        border-radius: 14px;
        padding: 1rem;
    }

    .small-muted {
        color: #A7ADB8;
        font-size: 0.9rem;
    }

    .result-normal {
        background-color: #10391F;
        border-left: 6px solid #3DDC84;
        padding: 1rem;
        border-radius: 10px;
        font-size: 1.1rem;
        font-weight: 700;
    }

    .result-review {
        background-color: #412010;
        border-left: 6px solid #FFB020;
        padding: 1rem;
        border-radius: 10px;
        font-size: 1.1rem;
        font-weight: 700;
    }

    .warning-box {
        background-color: #1F2430;
        border-left: 6px solid #FF4B4B;
        padding: 1rem;
        border-radius: 10px;
        color: #F2F2F2;
    }

    .info-box {
        background-color: #151923;
        border-left: 6px solid #3B82F6;
        padding: 1rem;
        border-radius: 10px;
        color: #F2F2F2;
    }

        .domain-box {
        background-color: #151923;
        border: 1px solid #2B2F3A;
        border-left: 6px solid #3B82F6;
        padding: 1rem;
        border-radius: 12px;
        margin-top: 1rem;
        margin-bottom: 1rem;
        color: #F2F2F2;
    }

    .domain-title {
        font-weight: 800;
        font-size: 1.05rem;
        margin-bottom: 0.4rem;
    }

    .domain-text {
        color: #C9CDD6;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Funciones auxiliares: carga de artefactos
# ============================================================

@st.cache_resource
def load_model():
    """
    Carga el modelo exportado desde models/modelo_sobel_pca.joblib.

    Se usa cache_resource para no cargar el .joblib en cada interacción.
    """
    return load_model_bundle(MODEL_PATH)


@st.cache_data
def load_metrics():
    """
    Carga las métricas del modelo final desde outputs/metricas.json.
    """
    if not METRICS_PATH.exists():
        return None

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_results():
    """
    Carga resultados de prueba desde outputs/resultados_prueba.csv.

    Este archivo se muestra solo como evidencia tabular. La galería de imágenes
    para deploy NO depende de estas rutas, sino de demo_images/.
    """
    if not RESULTS_PATH.exists():
        return None

    return pd.read_csv(RESULTS_PATH)


@st.cache_data
def load_experiments_summary():
    """
    Carga el resumen de experimentos si existe.
    """
    experiments_path = OUTPUTS_DIR / "experiments" / "experiments_summary.csv"

    if not experiments_path.exists():
        return None

    return pd.read_csv(experiments_path)


@st.cache_data
def load_demo_images() -> pd.DataFrame:
    """
    Carga imágenes de demostración desde demo_images/.

    Estructura esperada:
        demo_images/Normal/
        demo_images/Revision/

    Esta galería es apta para Streamlit Cloud porque usa rutas relativas
    dentro del repositorio, no rutas locales del equipo.
    """

    records = []

    class_folders = {
        "Normal": "Normal",
        "Revision": "Requiere revisión humana",
    }

    for folder_name, class_name in class_folders.items():
        folder_path = DEMO_IMAGES_DIR / folder_name

        if not folder_path.exists():
            continue

        for image_path in sorted(folder_path.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in VALID_DEMO_EXTENSIONS:
                records.append(
                    {
                        "image_path": str(image_path),
                        "file_name": image_path.name,
                        "real_class": class_name,
                        "folder": folder_name,
                    }
                )

    return pd.DataFrame(records)


def safe_dataframe(df: pd.DataFrame):
    """
    Muestra un DataFrame evitando errores de serialización Arrow.

    Streamlit puede fallar cuando una misma columna mezcla strings, enteros,
    floats y booleanos. Por eso convertimos todo a texto antes de mostrar.
    """
    df_to_show = df.copy()

    for column in df_to_show.columns:
        df_to_show[column] = df_to_show[column].astype(str)

    st.dataframe(df_to_show)


# ============================================================
# Funciones auxiliares: inferencia
# ============================================================

def predict_image_array(image, model_bundle: dict) -> dict:
    """
    Ejecuta el pipeline completo sobre una imagen ya cargada como arreglo NumPy.

    Pipeline:
        1. Preprocesamiento: escala de grises, resize y suavizado.
        2. Extracción de características Sobel.
        3. Estandarización con StandardScaler si aplica.
        4. Proyección al espacio PCA.
        5. Clasificación mediante el clasificador configurado.
    """

    gray_processed = preprocess_image(image)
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

    prediction = predict_one(
        z=z,
        x_train_pca=x_train_pca,
        y_train=y_train,
    )

    return {
        "gray_processed": gray_processed,
        "gradient_map": gradient_map,
        "prediction": prediction,
        "z_pca": z,
    }


def predict_uploaded_image(uploaded_file, model_bundle: dict) -> dict:
    """
    Ejecuta el pipeline completo para una imagen cargada por el usuario.
    """

    image_rgb = load_image_from_uploaded_file(uploaded_file)
    result = predict_image_array(image_rgb, model_bundle)
    result["image_rgb"] = image_rgb
    result["source"] = "uploaded"

    return result


def predict_dataset_image(image_path: str, model_bundle: dict) -> dict:
    """
    Ejecuta el pipeline completo para una imagen seleccionada desde demo_images/.

    load_image_from_path usa OpenCV, por lo que carga en BGR. Para visualizar
    en Streamlit se convierte a RGB, pero para el pipeline se mantiene el arreglo
    cargado originalmente.
    """

    image_bgr = load_image_from_path(image_path)
    result = predict_image_array(image_bgr, model_bundle)

    if len(image_bgr.shape) == 3:
        image_rgb = image_bgr[:, :, ::-1]
    else:
        image_rgb = image_bgr

    result["image_rgb"] = image_rgb
    result["source"] = "demo"

    return result


# ============================================================
# Componentes visuales
# ============================================================

def render_prediction_result(prediction: dict):
    """
    Muestra resultado de clasificación y métricas de distancia/votos.
    """

    predicted_class = prediction["predicted_class"]
    distance_normal = prediction.get("distance_normal")
    distance_revision = prediction.get("distance_revision")

    if prediction["predicted_label"] == 1:
        st.markdown(
            f"""
            <div class="result-review">
                Resultado del modelo: {predicted_class}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-normal">
                Resultado del modelo: {predicted_class}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric(
        "Distancia a Normal",
        f"{distance_normal:.4f}" if distance_normal is not None else "Sin vecinos",
    )

    metric_col2.metric(
        "Distancia a Revisión",
        f"{distance_revision:.4f}" if distance_revision is not None else "Sin vecinos",
    )

    metric_col3.metric(
        "Clasificador",
        prediction.get("classifier", "No registrado"),
    )

    if prediction.get("classifier") == "knn":
        vote_col1, vote_col2, vote_col3 = st.columns(3)

        vote_col1.metric(
            "Votos vecinos Normal",
            prediction.get("knn_normal_votes", 0),
        )

        vote_col2.metric(
            "Votos vecinos Revisión",
            prediction.get("knn_revision_votes", 0),
        )

        vote_col3.metric(
            "k vecinos",
            prediction.get("k_neighbors", 0),
        )


def render_image_pipeline(result: dict):
    """
    Muestra imagen original, escala de grises y mapa Sobel.
    """

    image_rgb = result["image_rgb"]
    gray_processed = result["gray_processed"]
    gradient_map = result["gradient_map"]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Imagen original")
        st.image(image_rgb)

    with col2:
        st.subheader("Escala de grises")
        st.image(gray_processed, clamp=True)

    with col3:
        st.subheader("Mapa de gradiente Sobel")
        st.image(gradient_map, clamp=True)


def render_dataset_gallery(model_bundle: dict):
    """
    Permite seleccionar imágenes de demostración incluidas en el repositorio.

    Esta función NO depende de outputs/resultados_prueba.csv ni de rutas absolutas.
    Lee imágenes desde:
        demo_images/Normal
        demo_images/Revision
    """

    demo_df = load_demo_images()

    if demo_df.empty:
        st.warning(
            "No se encontraron imágenes en `demo_images/`. "
            "Crea las carpetas `demo_images/Normal` y `demo_images/Revision` "
            "con algunas imágenes para la demo."
        )
        return

    st.markdown("### Galería de imágenes de demostración")

    st.markdown(
        """
        <div class="small-muted">
        Estas imágenes están incluidas dentro del repositorio en la carpeta
        <strong>demo_images/</strong>. Esto permite que la demo funcione tanto
        localmente como en Streamlit Cloud, sin depender del dataset completo ni
        de rutas locales del equipo.
        </div>
        """,
        unsafe_allow_html=True,
    )

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        class_filter = st.selectbox(
            "Filtrar por clase esperada",
            ["Todas", "Normal", "Requiere revisión humana"],
        )

    with filter_col2:
        n_gallery = st.slider(
            "Cantidad de imágenes disponibles en selector",
            min_value=5,
            max_value=min(50, len(demo_df)),
            value=min(30, len(demo_df)),
            step=5,
        )

    df = demo_df.copy()

    if class_filter != "Todas":
        df = df[df["real_class"] == class_filter]

    if df.empty:
        st.warning("No hay imágenes con los filtros seleccionados.")
        return

    gallery_df = df.sample(
        n=min(n_gallery, len(df)),
        random_state=42,
    ).reset_index(drop=True)

    options = []

    for idx, row in gallery_df.iterrows():
        label = (
            f"{idx + 1:02d} | Clase esperada: {row['real_class']} | "
            f"Archivo: {row['file_name']}"
        )
        options.append(label)

    selected_label = st.selectbox(
        "Selecciona una imagen para analizar",
        options,
    )

    selected_index = options.index(selected_label)
    selected_row = gallery_df.iloc[selected_index]
    selected_path = selected_row["image_path"]

    st.markdown("### Información de la imagen seleccionada")

    info_df = pd.DataFrame(
        [
            {
                "Campo": "Clase esperada",
                "Valor": selected_row.get("real_class", ""),
            },
            {
                "Campo": "Archivo",
                "Valor": selected_row.get("file_name", ""),
            },
            {
                "Campo": "Ruta interna",
                "Valor": selected_path,
            },
        ]
    )

    safe_dataframe(info_df)

    result = predict_dataset_image(selected_path, model_bundle)

    render_image_pipeline(result)
    st.divider()
    render_prediction_result(result["prediction"])

    st.markdown("### Comparación rápida")

    predicted_class = result["prediction"].get("predicted_class")
    expected_class = selected_row.get("real_class")

    if predicted_class == expected_class:
        st.success(
            f"La predicción coincide con la clase esperada: **{expected_class}**."
        )
    else:
        st.warning(
            f"La predicción fue **{predicted_class}**, pero la clase esperada era "
            f"**{expected_class}**. Esto puede ocurrir porque el modelo trabaja con "
            f"patrones visuales de bordes y similitud en PCA, no con comprensión semántica."
        )


def render_upload_mode(model_bundle: dict):
    """
    Permite cargar una o varias imágenes desde el dispositivo.

    Cada imagen se procesa de manera independiente con el mismo pipeline:
    preprocesamiento, Sobel, PCA y k-NN.
    """

    uploaded_files = st.file_uploader(
        "Carga una o varias imágenes en formato JPG, PNG o BMP",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Carga una o varias imágenes para ejecutar el pipeline.")
        return

    st.markdown("### Resultados de clasificación")

    processed_results = []

    for uploaded_file in uploaded_files:
        result = predict_uploaded_image(uploaded_file, model_bundle)
        prediction = result["prediction"]

        processed_results.append(
            {
                "Archivo": uploaded_file.name,
                "Resultado": prediction.get("predicted_class"),
                "Clasificador": prediction.get("classifier"),
                "Distancia a Normal": prediction.get("distance_normal"),
                "Distancia a Revisión": prediction.get("distance_revision"),
                "Votos Normal": prediction.get("knn_normal_votes"),
                "Votos Revisión": prediction.get("knn_revision_votes"),
                "k": prediction.get("k_neighbors"),
                "result_object": result,
            }
        )

    summary_records = []

    for item in processed_results:
        summary_records.append(
            {
                "Archivo": item["Archivo"],
                "Resultado": item["Resultado"],
                "Clasificador": item["Clasificador"],
                "Distancia a Normal": round(item["Distancia a Normal"], 4)
                if item["Distancia a Normal"] is not None
                else "Sin vecinos",
                "Distancia a Revisión": round(item["Distancia a Revisión"], 4)
                if item["Distancia a Revisión"] is not None
                else "Sin vecinos",
                "Votos Normal": item["Votos Normal"],
                "Votos Revisión": item["Votos Revisión"],
                "k": item["k"],
            }
        )

    summary_df = pd.DataFrame(summary_records)

    st.markdown("#### Resumen general")
    safe_dataframe(summary_df)

    st.markdown("#### Detalle por imagen")

    for index, item in enumerate(processed_results, start=1):
        result = item["result_object"]
        prediction = result["prediction"]
        predicted_class = prediction.get("predicted_class")

        if prediction.get("predicted_label") == 1:
            icon = "🟠"
        else:
            icon = "🟢"

        with st.expander(
            f"{icon} Imagen {index}: {item['Archivo']} → {predicted_class}",
            expanded=index == 1,
        ):
            render_image_pipeline(result)
            st.divider()
            render_prediction_result(prediction)

def render_dataset_tab():
    """
    Muestra información del dataset utilizado y de la muestra implementada.
    """

    st.header("Dataset y muestra utilizada")

    st.markdown(
        """
        El prototipo utiliza una muestra balanceada construida a partir del
        **UCF Crime Dataset**, un conjunto de datos orientado a escenarios de
        videovigilancia. Para el alcance académico del proyecto, el problema se
        reorganizó como una clasificación binaria entre imágenes normales e imágenes
        que requieren revisión humana.
        """
    )

    st.markdown("### Reorganización binaria del dataset")

    dataset_df = pd.DataFrame(
        [
            {
                "Clase del prototipo": "Normal",
                "Origen dentro del dataset": "Normal",
                "Interpretación": "Escenas sin indicios visuales de revisión prioritaria.",
            },
            {
                "Clase del prototipo": "Requiere revisión humana",
                "Origen dentro del dataset": "Assault, Burglary, Fighting y Robbery",
                "Interpretación": "Escenas que podrían requerir observación por parte de un operador.",
            },
        ]
    )

    safe_dataframe(dataset_df)

    st.markdown("### Composición de la muestra usada")

    sample_df = pd.DataFrame(
        [
            {
                "Categoría": "Normal",
                "Cantidad de imágenes": 2000,
                "Uso": "Entrenamiento y evaluación",
            },
            {
                "Categoría": "Requiere revisión humana",
                "Cantidad de imágenes": 2000,
                "Uso": "Entrenamiento y evaluación",
            },
            {
                "Categoría": "Total",
                "Cantidad de imágenes": 4000,
                "Uso": "Muestra balanceada del prototipo",
            },
        ]
    )

    safe_dataframe(sample_df)

    st.markdown("### Criterio de preparación")

    st.markdown(
        """
        La muestra fue balanceada para evitar que el modelo se incline hacia la clase
        mayoritaria del dataset original. Cada imagen fue procesada mediante el mismo
        pipeline: escala de grises, redimensionamiento a 64 × 64 píxeles, filtro gaussiano,
        extracción Sobel, vectorización, estandarización, PCA y clasificación k-NN.
        """
    )

    st.markdown("### Galería de demostración en la aplicación")

    demo_df = load_demo_images()

    if demo_df.empty:
        st.warning(
            "No se encontraron imágenes en la carpeta demo_images/. "
            "La galería demo requiere imágenes en demo_images/Normal y demo_images/Revision."
        )
    else:
        demo_summary = (
            demo_df.groupby("real_class")
            .size()
            .reset_index(name="Cantidad de imágenes demo")
        )

        safe_dataframe(demo_summary)

        st.info(
            "La galería demo permite probar el prototipo en Streamlit Cloud sin subir "
            "el dataset completo al repositorio."
        )

    st.markdown("### Limitación metodológica")

    st.markdown(
        """
        Debido a que el dataset proviene de videos convertidos en imágenes, pueden existir
        fotogramas visualmente similares. Por ello, los resultados con división aleatoria
        por imagen deben interpretarse como una evaluación a nivel de imagen estática.
        Las pruebas por grupo/video permiten observar una validación más estricta frente
        a escenas no vistas.
        """
    )

# ============================================================
# Dashboard principal
# ============================================================

def main():
    st.markdown(
        """
        <div class="main-title">
            📷 Prototipo de clasificación de imágenes con Sobel + PCA
        </div>
        <div class="subtitle">
            Sistema académico de visión por computadora para priorizar imágenes que requieren revisión humana.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        Este dashboard implementa un pipeline basado en representación matricial,
        gradientes Sobel, reducción de dimensionalidad con PCA y clasificación
        mediante distancia euclidiana en el espacio reducido.
        """
    )

    st.markdown(
        """
        <div class="domain-box">
            <div class="domain-title">Dominio de aplicación</div>
            <div class="domain-text">
                El prototipo está enfocado en el análisis de imágenes estáticas asociadas a
                escenarios de videovigilancia y seguridad urbana. Su objetivo no es confirmar
                delitos ni identificar personas, sino priorizar imágenes que podrían requerir
                revisión humana por parte de un operador. Para ello, clasifica cada imagen en
                dos categorías: <strong>Normal</strong> o <strong>Requiere revisión humana</strong>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model_bundle = load_model()
    except FileNotFoundError:
        st.error(
            "No se encontró el archivo del modelo. Primero ejecuta: "
            "`python -m scripts.03_run_experiments` o `python -m scripts.02_train_model`."
        )
        st.stop()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Clasificación",
            "Métricas",
            "Experimentos",
            "Dataset",
            "Pipeline",
        ]
    )

    # ========================================================
    # TAB 1: Clasificación
    # ========================================================

    with tab1:
        st.header("Clasificación de imágenes")

        st.caption(
            "Puedes cargar una o varias imágenes. Cada archivo será procesado de forma independiente "
            "mediante el pipeline Sobel + PCA + k-NN."
        )

        mode = st.radio(
            "Modo de prueba",
            [
                "Subir imagen desde mi dispositivo",
                "Usar galería demo incluida en el repositorio",
            ],
            horizontal=True,
        )

        if mode == "Subir imagen desde mi dispositivo":
            render_upload_mode(model_bundle)
        else:
            render_dataset_gallery(model_bundle)

        st.markdown(
            """
            <div class="warning-box">
            La salida del sistema no representa una confirmación de delito.
            Solo indica si la imagen debería priorizarse para revisión humana.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ========================================================
    # TAB 2: Métricas
    # ========================================================

    with tab2:
        st.header("Métricas del prototipo final")

        metrics = load_metrics()

        if metrics is None:
            st.warning("No se encontró el archivo de métricas.")
        else:
            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            col2.metric("Precisión revisión", f"{metrics['precision_revision']:.4f}")
            col3.metric("Sensibilidad revisión", f"{metrics['recall_revision']:.4f}")
            col4.metric("Imágenes evaluadas", metrics["n_test"])

            st.markdown("### Parámetros del modelo final")

            params_df = pd.DataFrame(
                [
                    {
                        "Parámetro": "Tamaño de imagen",
                        "Valor": metrics.get("image_size"),
                    },
                    {
                        "Parámetro": "Dimensión inicial del vector",
                        "Valor": metrics.get("original_feature_dim"),
                    },
                    {
                        "Parámetro": "Componentes PCA",
                        "Valor": metrics.get("n_components_pca"),
                    },
                    {
                        "Parámetro": "Varianza explicada acumulada",
                        "Valor": round(metrics.get("explained_variance_ratio_sum", 0), 4),
                    },
                    {
                        "Parámetro": "StandardScaler",
                        "Valor": metrics.get("scaler_enabled"),
                    },
                    {
                        "Parámetro": "Clasificador",
                        "Valor": metrics.get("classifier_type", "No registrado"),
                    },
                    {
                        "Parámetro": "k vecinos",
                        "Valor": metrics.get("k_neighbors", "No aplica"),
                    },
                    {
                        "Parámetro": "Total de imágenes",
                        "Valor": metrics.get("n_images_total"),
                    },
                    {
                        "Parámetro": "Train",
                        "Valor": metrics.get("n_train"),
                    },
                    {
                        "Parámetro": "Test",
                        "Valor": metrics.get("n_test"),
                    },
                ]
            )

            safe_dataframe(params_df)

            st.markdown("### Matriz de confusión")

            if CONFUSION_MATRIX_PATH.exists():
                st.image(str(CONFUSION_MATRIX_PATH))
            else:
                st.warning("No se encontró la imagen de matriz de confusión.")

            st.markdown("### Resultados de prueba")

            results_df = load_results()

            if results_df is not None:
                safe_dataframe(results_df)
            else:
                st.warning("No se encontró resultados_prueba.csv.")

    # ========================================================
    # TAB 3: Experimentos
    # ========================================================

    with tab3:
        st.header("Comparación de experimentos")

        experiments_df = load_experiments_summary()
        experiments_dir = OUTPUTS_DIR / "experiments"

        if experiments_df is None:
            st.warning("No se encontró el resumen de experimentos.")
        else:
            st.markdown("### Tabla resumen de experimentos")
            safe_dataframe(experiments_df)

            st.markdown("### Gráficos comparativos")

            graph_col1, graph_col2 = st.columns(2)

            with graph_col1:
                metrics_graph = experiments_dir / "metrics_comparison.png"
                if metrics_graph.exists():
                    st.image(str(metrics_graph))
                else:
                    st.info("No se encontró metrics_comparison.png.")

            with graph_col2:
                pr_graph = experiments_dir / "precision_recall_scatter.png"
                if pr_graph.exists():
                    st.image(str(pr_graph))
                else:
                    st.info("No se encontró precision_recall_scatter.png.")

            variance_graph = experiments_dir / "pca_variance_comparison.png"

            if variance_graph.exists():
                st.markdown("### Varianza explicada por PCA")
                st.image(str(variance_graph))
    
    # ========================================================
    # TAB 4: Dataset
    # ========================================================

    with tab4:
        render_dataset_tab()

    # ========================================================
    # TAB 5: Pipeline matemático
    # ========================================================

    with tab5:
        st.header("Configuración y pipeline matemático")

        config_snapshot = model_bundle.get("config", {})

        st.markdown("### Configuración cargada en el modelo")
        st.json(config_snapshot)

        st.markdown("---")

        st.markdown("## 1. Representación matricial de la imagen")

        st.markdown(
            """
            Una imagen en escala de grises puede representarse como una matriz de intensidades:

            $$
            I \\in \\mathbb{R}^{m \\times n}
            $$

            donde:

            - $m$ representa el número de filas de píxeles.
            - $n$ representa el número de columnas de píxeles.
            - $I(x,y)$ representa la intensidad del píxel ubicado en la posición $(x,y)$.

            En el prototipo, cada imagen se redimensiona a:

            $$
            64 \\times 64
            $$

            Por tanto, cada imagen queda representada como una matriz de 4096 píxeles.
            """
        )

        st.markdown("## 2. Conversión a escala de grises y suavizado")

        st.markdown(
            """
            Si la imagen original está en color, se transforma desde los canales RGB hacia una sola matriz
            de intensidades. Conceptualmente, puede expresarse como:

            $$
            I_{gray}(x,y) = \\alpha R(x,y) + \\beta G(x,y) + \\gamma B(x,y)
            $$

            Luego se aplica un filtro gaussiano para reducir ruido y variaciones pequeñas de iluminación:

            $$
            I_s(x,y) = (G_{\\sigma} * I_{gray})(x,y)
            $$

            donde:

            - $I_s$ es la imagen suavizada.
            - $G_{\\sigma}$ es el kernel gaussiano.
            - $*$ representa la operación de convolución.
            """
        )

        st.markdown("## 3. Cálculo de gradientes con Sobel")

        st.markdown(
            """
            El operador Sobel aproxima las derivadas parciales de la imagen en las direcciones horizontal
            y vertical:

            $$
            G_x = \\frac{\\partial I_s}{\\partial x}
            $$

            $$
            G_y = \\frac{\\partial I_s}{\\partial y}
            $$

            En procesamiento de imágenes, estas derivadas permiten detectar cambios de intensidad.
            Los cambios fuertes suelen corresponder a bordes, contornos, siluetas u objetos.

            Luego se calcula la magnitud del gradiente:

            $$
            G(x,y) = \\sqrt{G_x(x,y)^2 + G_y(x,y)^2}
            $$

            En el dashboard, esta matriz $G$ es la que se visualiza como **mapa de gradiente Sobel**.
            """
        )

        st.markdown("## 4. Vectorización del mapa Sobel")

        st.markdown(
            """
            El mapa Sobel resultante tiene tamaño:

            $$
            G \\in \\mathbb{R}^{64 \\times 64}
            $$

            Para usarlo como entrada del modelo, se convierte la matriz en un vector:

            $$
            x = \\text{flatten}(G)
            $$

            Por tanto:

            $$
            x \\in \\mathbb{R}^{4096}
            $$

            Es decir, cada imagen se representa inicialmente mediante un vector de **4096 características**.
            """
        )

        st.markdown("## 5. Estandarización de características")

        st.markdown(
            """
            Antes de aplicar PCA, las características se estandarizan usando `StandardScaler`.
            Para cada característica se aplica:

            $$
            z_j = \\frac{x_j - \\mu_j}{\\sigma_j}
            $$

            donde:

            - $x_j$ es el valor original de la característica $j$.
            - $\\mu_j$ es la media de la característica $j$ en el conjunto de entrenamiento.
            - $\\sigma_j$ es su desviación estándar.
            - $z_j$ es el valor estandarizado.

            Esto permite que todas las características tengan una escala comparable.
            """
        )

        st.markdown("## 6. Reducción de dimensionalidad con PCA")

        st.markdown(
            """
            PCA permite reducir la dimensionalidad del vector original conservando las direcciones de mayor
            variabilidad.

            Primero, a partir de la matriz de datos estandarizada $X$, se calcula la matriz de covarianza:

            $$
            C = \\frac{1}{N - 1} X^T X
            $$

            Luego se resuelve el problema de autovalores y autovectores:

            $$
            C v_i = \\lambda_i v_i
            $$

            donde:

            - $v_i$ es un autovector, que representa una dirección principal de variación.
            - $\\lambda_i$ es un autovalor, que indica cuánta varianza explica esa dirección.
            - Los componentes principales se ordenan según los autovalores de mayor a menor.

            En el prototipo se reduce la representación desde:

            $$
            4096 \\text{ características} \\rightarrow 100 \\text{ componentes principales}
            $$

            La proyección de una imagen al espacio PCA se expresa como:

            $$
            z = X W
            $$

            donde:

            - $z$ es el vector reducido de la imagen.
            - $W$ es la matriz formada por los autovectores seleccionados.
            """
        )

        st.markdown("## 7. Clasificación mediante distancia euclidiana y k-NN")

        st.markdown(
            """
            Una vez que la imagen se encuentra representada en el espacio PCA, se compara contra las imágenes
            de referencia usando distancia euclidiana.

            La distancia entre dos vectores $z_a$ y $z_b$ se calcula como:

            $$
            d(z_a, z_b) = \\sqrt{\\sum_{i=1}^{k}(z_{a,i} - z_{b,i})^2}
            $$

            En el clasificador k-NN, para una nueva imagen $z$, se calculan sus distancias hacia las imágenes
            de referencia y se seleccionan los $k$ vecinos más cercanos:

            $$
            \\mathcal{N}_k(z) = \\{z_1, z_2, ..., z_k\\}
            $$

            Luego, la clase final se decide por votación mayoritaria:

            $$
            \\hat{y} = \\arg\\max_{c} \\sum_{z_i \\in \\mathcal{N}_k(z)} \\mathbf{1}(y_i = c)
            $$

            En este proyecto se usa:

            $$
            k = 3
            $$

            Por tanto, la imagen se clasifica según la clase predominante entre sus 3 vecinos más cercanos
            en el espacio PCA.
            """
        )

        st.markdown("## 8. Flujo completo del prototipo")

        st.code(
            """
Imagen original
  ↓
Conversión a escala de grises
  ↓
Filtro gaussiano
  ↓
Gradiente Sobel en X y Y
  ↓
Magnitud del gradiente
  ↓
Vectorización: 64x64 → 4096 características
  ↓
Estandarización con StandardScaler
  ↓
PCA: 4096 → 100 componentes
  ↓
Distancia euclidiana en espacio PCA
  ↓
k-NN con k = 3
  ↓
Clasificación:
Normal / Requiere revisión humana
            """,
            language="text",
        )

        st.markdown("## 9. Interpretación del resultado")

        st.markdown(
            """
            El resultado del sistema debe interpretarse como una **priorización para revisión humana**.
            El modelo no confirma delitos, no identifica personas y no reemplaza la decisión del operador.
            Su función es procesar matemáticamente una imagen y determinar si sus patrones visuales se
            parecen más a imágenes normales o a imágenes etiquetadas como situaciones que requieren revisión.
            """
        )


if __name__ == "__main__":
    main()
