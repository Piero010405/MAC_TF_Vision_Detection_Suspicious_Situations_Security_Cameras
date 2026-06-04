# Prototipo de Visión por Computadora con Sobel, PCA y k-NN

## Descripción

Este proyecto implementa un prototipo académico de visión por computadora para clasificar imágenes estáticas en dos categorías:

- **Normal**
- **Requiere revisión humana**

El sistema fue desarrollado para el curso **Matemática Aplicada a la Computación** y aplica conceptos de representación matricial, derivadas vectoriales, gradientes, autovalores, autovectores, PCA y distancia euclidiana.

La salida del sistema no confirma delitos ni identifica personas. Su finalidad es priorizar imágenes que podrían requerir revisión por parte de un operador humano.

---

## Pipeline matemático

El flujo del prototipo es:

```text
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
```

---

## Modelo final

El mejor experimento seleccionado fue:

| Parámetro | Valor |
|---|---:|
| Split | Random por imagen |
| PCA | 100 componentes |
| Clasificador | k-NN |
| k | 3 |
| Accuracy | 0.9375 |
| Precisión revisión | 0.9412 |
| Sensibilidad revisión | 0.9333 |

También se ejecutaron experimentos con split por grupo/video para observar la capacidad de generalización ante escenas no vistas.

---

## Estructura recomendada del repositorio

```text
.
├── app_streamlit.py
├── config.yml
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── classifier.py
│   ├── config.py
│   ├── dataset.py
│   ├── evaluation.py
│   ├── features.py
│   ├── persistence.py
│   └── preprocessing.py
│
├── scripts/
│   ├── __init__.py
│   ├── 01_prepare_dataset.py
│   ├── 02_train_model.py
│   └── 03_run_experiments.py
│
├── models/
│   └── modelo_sobel_pca.joblib
│
├── outputs/
│   ├── metricas.json
│   ├── resultados_prueba.csv
│   ├── matriz_confusion.png
│   └── experiments/
│       ├── best_experiment.json
│       ├── experiments_summary.csv
│       ├── metrics_comparison.png
│       ├── pca_variance_comparison.png
│       └── precision_recall_scatter.png
│
└── demo_images/
    ├── Normal/
    └── Revision/
```

---

## Archivos necesarios para despliegue

Para Streamlit Cloud, el repositorio debe incluir:

```text
app_streamlit.py
config.yml
requirements.txt
src/
models/modelo_sobel_pca.joblib
outputs/metricas.json
outputs/resultados_prueba.csv
outputs/matriz_confusion.png
outputs/experiments/experiments_summary.csv
outputs/experiments/*.png
outputs/experiments/best_experiment.json
demo_images/
```

No se debe subir:

```text
.venv/
data/
dataset completo de Kaggle
outputs/experiments/EXP_*/
__pycache__/
```

---

## Instalación local

Crear entorno virtual:

```bash
python -m venv .venv
```

Activar entorno en Windows:

```bash
.venv\Scripts\activate
```

Instalar dependencias:

```bash
pip install -r requirements.txt
```

---

## Requirements recomendados

Para despliegue en Streamlit Cloud se recomienda usar `opencv-python-headless`:

```txt
streamlit==1.39.0
opencv-python-headless==4.10.0.84
numpy==1.26.4
pandas==2.2.3
scikit-learn==1.5.2
matplotlib==3.9.2
joblib==1.4.2
pillow==10.4.0
PyYAML==6.0.2
```

Streamlit Community Cloud instala dependencias desde un archivo `requirements.txt`, por lo que este archivo debe estar en la raíz del repositorio.

---

## Ejecución local del dashboard

Desde la raíz del proyecto:

```bash
streamlit run app_streamlit.py
```

Abrir en el navegador:

```text
http://localhost:8501
```

---

## Preparación del dataset

El dataset utilizado fue:

```text
odins0n/ucf-crime-dataset
```

Para preparar una muestra balanceada:

```bash
python -m scripts.01_prepare_dataset
```

Esto genera:

```text
data/selected/Normal
data/selected/Revision
data/selected/selected_metadata.csv
```

---

## Entrenamiento del modelo

Para entrenar el modelo con la configuración base:

```bash
python -m scripts.02_train_model
```

Esto genera:

```text
models/modelo_sobel_pca.joblib
outputs/metricas.json
outputs/resultados_prueba.csv
outputs/matriz_confusion.png
```

---

## Ejecución de experimentos

Para ejecutar todos los experimentos configurados:

```bash
python -m scripts.03_run_experiments
```

Esto genera:

```text
outputs/experiments/
```

El mejor modelo se copia automáticamente a:

```text
models/modelo_sobel_pca.joblib
```

---

## Galería demo para Streamlit Cloud

La app no depende del dataset completo en producción. Para mostrar ejemplos, se usa:

```text
demo_images/Normal
demo_images/Revision
```

Crear carpetas:

```powershell
mkdir demo_images
mkdir demo_images\Normal
mkdir demo_images\Revision
```

Copiar imágenes de ejemplo:

```powershell
Get-ChildItem .\data\selected\Normal -File | Select-Object -First 20 | Copy-Item -Destination .\demo_images\Normal
Get-ChildItem .\data\selected\Revision -File | Select-Object -First 20 | Copy-Item -Destination .\demo_images\Revision
```

Estas imágenes sí deben subirse al repositorio para que la galería funcione en Streamlit Cloud.

---

## Despliegue en Streamlit Cloud

Pasos generales:

1. Subir el proyecto a GitHub.
2. Verificar que `requirements.txt` esté en la raíz.
3. Verificar que `models/modelo_sobel_pca.joblib` esté versionado.
4. Verificar que `demo_images/` tenga imágenes.
5. Entrar a Streamlit Community Cloud.
6. Crear una nueva app desde el repositorio.
7. Seleccionar como archivo principal:

```text
app_streamlit.py
```

8. Deploy.

---

## Consideraciones metodológicas

El modelo obtuvo un alto rendimiento en división aleatoria por imagen. Sin embargo, al evaluar por grupo/video el rendimiento disminuye, lo cual sugiere que parte del desempeño se debe a similitud entre frames del mismo video.

Por ello, los resultados deben interpretarse como una evaluación de un prototipo académico basado en imágenes estáticas, no como un sistema listo para producción ni como un detector real de delitos.

---

## Alcance

El sistema:

- Procesa imágenes estáticas.
- No procesa video continuo.
- No identifica personas.
- No realiza reconocimiento facial.
- No confirma delitos.
- Funciona como apoyo para priorizar revisión humana.

---

## Tecnologías usadas

- Python
- Streamlit
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib
- PyYAML

---

## Autores

Proyecto académico desarrollado para el curso **Matemática Aplicada a la Computación**.
