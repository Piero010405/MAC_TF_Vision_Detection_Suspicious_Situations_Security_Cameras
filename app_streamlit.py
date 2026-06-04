"""
Archivo: app_streamlit.py
Descripción:
Dashboard interactivo para el prototipo de clasificación de imágenes.

Permite:
1. Cargar una imagen desde el dispositivo.
2. Seleccionar una imagen del conjunto de prueba del dataset.
3. Procesar la imagen con Sobel + PCA.
4. Clasificarla con el modelo final exportado.
5. Visualizar métricas, matriz de confusión y resultados experimentales.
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
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Funciones auxiliares
# ============================================================

@st.cache_resource
def load_model():
    """
    Carga el modelo exportado.
    """
    return load_model_bundle(MODEL_PATH)


@st.cache_data
def load_metrics():
    """
    Carga métricas del modelo final.
    """
    if not METRICS_PATH.exists():
        return None

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_results():
    """
    Carga resultados de prueba del modelo final.
    """
    if not RESULTS_PATH.exists():
        return None

    return pd.read_csv(RESULTS_PATH)


@st.cache_data
def load_experiments_summary():
    """
    Carga resumen de experimentos si existe.
    """
    experiments_path = OUTPUTS_DIR / "experiments" / "experiments_summary.csv"

    if not experiments_path.exists():
        return None

    return pd.read_csv(experiments_path)


def safe_dataframe(df: pd.DataFrame):
    """
    Muestra un DataFrame evitando errores de serialización Arrow.
    """
    df_to_show = df.copy()

    for column in df_to_show.columns:
        df_to_show[column] = df_to_show[column].astype(str)

    st.dataframe(df_to_show)


def predict_image_array(image, model_bundle: dict) -> dict:
    """
    Ejecuta el pipeline completo sobre una imagen ya cargada como arreglo NumPy.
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
    Ejecuta el pipeline completo para una imagen seleccionada de la galería.
    """

    image = load_image_from_path(image_path)
    result = predict_image_array(image, model_bundle)
    result["image_rgb"] = image
    result["source"] = "dataset"

    return result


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
    Permite seleccionar imágenes del conjunto de prueba.
    """

    results_df = load_results()

    if results_df is None:
        st.warning("No se encontró `outputs/resultados_prueba.csv`.")
        return

    df = results_df.copy()

    if "image_path" not in df.columns:
        st.warning("El archivo de resultados no contiene la columna image_path.")
        return

    df = df[df["image_path"].apply(lambda x: Path(str(x)).exists())].copy()

    if df.empty:
        st.warning("No se encontraron imágenes válidas para mostrar en la galería.")
        return

    st.markdown("### Galería de imágenes del conjunto de prueba")

    st.markdown(
        """
        <div class="small-muted">
        Estas imágenes provienen del conjunto de prueba generado durante la evaluación.
        Sirven para demostrar el funcionamiento del pipeline sin cargar archivos externos.
        </div>
        """,
        unsafe_allow_html=True,
    )

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:
        class_filter = st.selectbox(
            "Filtrar por clase real",
            ["Todas", "Normal", "Requiere revisión humana"],
        )

    with filter_col2:
        result_filter = st.selectbox(
            "Filtrar por resultado",
            ["Todos", "Aciertos", "Errores"],
        )

    with filter_col3:
        n_gallery = st.slider(
            "Cantidad de imágenes en galería",
            min_value=10,
            max_value=50,
            value=30,
            step=5,
        )

    if class_filter != "Todas":
        df = df[df["real_class"] == class_filter]

    if result_filter == "Aciertos":
        df = df[df["correct"].astype(str).str.lower().isin(["true", "1"])]
    elif result_filter == "Errores":
        df = df[~df["correct"].astype(str).str.lower().isin(["true", "1"])]

    if df.empty:
        st.warning("No hay imágenes con los filtros seleccionados.")
        return

    gallery_df = df.sample(
        n=min(n_gallery, len(df)),
        random_state=42,
    ).reset_index(drop=True)

    options = []

    for idx, row in gallery_df.iterrows():
        real_class = row.get("real_class", "Sin clase real")
        predicted_class = row.get("predicted_class", "Sin predicción")
        correct = row.get("correct", "")

        status = "Correcto" if str(correct).lower() in ["true", "1"] else "Error"

        label = (
            f"{idx + 1:02d} | Real: {real_class} | "
            f"Predicho: {predicted_class} | {status}"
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
                "Campo": "Clase real",
                "Valor": selected_row.get("real_class", ""),
            },
            {
                "Campo": "Predicción registrada",
                "Valor": selected_row.get("predicted_class", ""),
            },
            {
                "Campo": "Resultado en evaluación",
                "Valor": "Correcto"
                if str(selected_row.get("correct")).lower() in ["true", "1"]
                else "Error",
            },
            {
                "Campo": "Ruta",
                "Valor": selected_path,
            },
        ]
    )

    safe_dataframe(info_df)

    result = predict_dataset_image(selected_path, model_bundle)

    render_image_pipeline(result)
    st.divider()
    render_prediction_result(result["prediction"])


def render_upload_mode(model_bundle: dict):
    """
    Permite cargar una imagen desde el dispositivo.
    """

    uploaded_file = st.file_uploader(
        "Carga una imagen en formato JPG, PNG o BMP",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    if uploaded_file is None:
        st.info("Carga una imagen para ejecutar el pipeline.")
        return

    result = predict_uploaded_image(uploaded_file, model_bundle)

    render_image_pipeline(result)
    st.divider()
    render_prediction_result(result["prediction"])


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

    try:
        model_bundle = load_model()
    except FileNotFoundError:
        st.error(
            "No se encontró el archivo del modelo. Primero ejecuta: "
            "`python -m scripts.03_run_experiments` o `python -m scripts.02_train_model`."
        )
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Clasificación",
            "Métricas",
            "Experimentos",
            "Pipeline",
        ]
    )

    # ========================================================
    # TAB 1
    # ========================================================

    with tab1:
        st.header("Clasificación de imagen")

        mode = st.radio(
            "Modo de prueba",
            [
                "Subir imagen desde mi dispositivo",
                "Usar galería del conjunto de prueba",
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
    # TAB 2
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
    # TAB 3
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
    # TAB 4
    # ========================================================

    with tab4:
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
