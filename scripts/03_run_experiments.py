"""
03_run_experiments.py
"""
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.config import (
    CONFIG,
    SELECTED_DATA_DIR,
    MODEL_PATH,
    METRICS_PATH,
    RESULTS_PATH,
    CONFUSION_MATRIX_PATH,
    EXPERIMENT_RUNS,
    EXPERIMENT_SELECTION_METRIC,
    EXPERIMENTS_DIR,
    EXPERIMENTS_SUMMARY_PATH,
    BEST_EXPERIMENT_PATH,
    IMAGE_SIZE,
    TEST_SIZE,
    RANDOM_STATE,
    PCA_RANDOM_STATE,
    SCALER_ENABLED,
    CLASS_NAMES,
)
from src.dataset import load_selected_dataset
from src.preprocessing import load_image_from_path, preprocess_image
from src.features import extract_features
from src.classifier import predict_by_knn_distance, predict_by_average_distance
from src.evaluation import compute_metrics, save_metrics, plot_confusion_matrix
from src.persistence import save_model_bundle


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    features_list = []
    labels = []
    paths = []
    groups = []

    total = len(df)

    for index, (_, row) in enumerate(df.iterrows(), start=1):
        image_path = row["image_path"]
        label = int(row["label"])
        group_id = str(row.get("group_id", Path(image_path).stem))

        image = load_image_from_path(image_path)
        gray_processed = preprocess_image(image)
        features, _ = extract_features(gray_processed)

        features_list.append(features)
        labels.append(label)
        paths.append(image_path)
        groups.append(group_id)

        if index % 500 == 0 or index == total:
            print(f"  Imágenes procesadas: {index}/{total}")

    return np.vstack(features_list), np.array(labels), paths, np.array(groups)


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    paths: list[str],
    groups: np.ndarray,
    split_strategy: str,
):
    if split_strategy == "random":
        return train_test_split(
            X,
            y,
            paths,
            groups,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )

    if split_strategy == "group":
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )

        train_idx, test_idx = next(splitter.split(X, y, groups=groups))

        return (
            X[train_idx],
            X[test_idx],
            y[train_idx],
            y[test_idx],
            [paths[i] for i in train_idx],
            [paths[i] for i in test_idx],
            groups[train_idx],
            groups[test_idx],
        )

    raise ValueError(f"split_strategy no soportado: {split_strategy}")


def classify_batch(
    classifier_type: str,
    k_neighbors: int,
    X_test_pca: np.ndarray,
    X_train_pca: np.ndarray,
    y_train: np.ndarray,
):
    predictions = []
    details = []

    for z in X_test_pca:
        if classifier_type == "knn":
            result = predict_by_knn_distance(
                z=z,
                x_train_pca=X_train_pca,
                y_train=y_train,
                k_neighbors=k_neighbors,
            )
        elif classifier_type == "average_distance":
            result = predict_by_average_distance(
                z=z,
                x_train_pca=X_train_pca,
                y_train=y_train,
            )
        else:
            raise ValueError(f"Clasificador no soportado: {classifier_type}")

        predictions.append(result["predicted_label"])
        details.append(result)

    return np.array(predictions), details


def run_single_experiment(
    experiment: dict,
    X: np.ndarray,
    y: np.ndarray,
    paths: list[str],
    groups: np.ndarray,
) -> dict:
    exp_id = experiment["id"]
    split_strategy = experiment["split_strategy"]
    pca_components = int(experiment["pca_components"])
    classifier_type = experiment["classifier_type"]
    k_neighbors = int(experiment.get("k_neighbors", 5))

    exp_dir = EXPERIMENTS_DIR / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"Ejecutando experimento: {exp_id}")
    print("=" * 80)
    print(f"Split: {split_strategy}")
    print(f"PCA: {pca_components}")
    print(f"Clasificador: {classifier_type}")
    print(f"k: {k_neighbors if classifier_type == 'knn' else 'No aplica'}")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        paths_train,
        paths_test,
        groups_train,
        groups_test,
    ) = split_data(X, y, paths, groups, split_strategy)

    if SCALER_ENABLED:
        scaler = StandardScaler()
        X_train_processed = scaler.fit_transform(X_train)
        X_test_processed = scaler.transform(X_test)
    else:
        scaler = None
        X_train_processed = X_train
        X_test_processed = X_test

    n_components_real = min(
        pca_components,
        X_train_processed.shape[0],
        X_train_processed.shape[1],
    )

    pca = PCA(
        n_components=n_components_real,
        random_state=PCA_RANDOM_STATE,
    )

    X_train_pca = pca.fit_transform(X_train_processed)
    X_test_pca = pca.transform(X_test_processed)

    explained_variance = float(np.sum(pca.explained_variance_ratio_))

    y_pred, prediction_details = classify_batch(
        classifier_type=classifier_type,
        k_neighbors=k_neighbors,
        X_test_pca=X_test_pca,
        X_train_pca=X_train_pca,
        y_train=y_train,
    )

    metrics = compute_metrics(y_test, y_pred)

    metrics.update(
        {
            "experiment_id": exp_id,
            "split_strategy": split_strategy,
            "classifier_type": classifier_type,
            "k_neighbors": k_neighbors if classifier_type == "knn" else None,
            "n_components_pca": int(n_components_real),
            "explained_variance_ratio_sum": explained_variance,
            "n_images_total": int(len(y)),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "n_train_groups": int(len(set(groups_train))),
            "n_test_groups": int(len(set(groups_test))),
            "image_size": IMAGE_SIZE,
            "original_feature_dim": int(X.shape[1]),
            "scaler_enabled": SCALER_ENABLED,
        }
    )

    metrics_path = exp_dir / "metrics.json"
    results_path = exp_dir / "results.csv"
    confusion_path = exp_dir / "confusion_matrix.png"
    config_path = exp_dir / "config_snapshot.json"

    save_metrics(metrics, metrics_path)
    plot_confusion_matrix(metrics, confusion_path)

    results_records = []

    for path, real, pred, group_id, detail in zip(
        paths_test,
        y_test,
        y_pred,
        groups_test,
        prediction_details,
    ):
        results_records.append(
            {
                "image_path": path,
                "group_id": group_id,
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

    pd.DataFrame(results_records).to_csv(results_path, index=False, encoding="utf-8-sig")

    config_snapshot = {
        "global_config": CONFIG,
        "experiment_config": experiment,
    }

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config_snapshot, file, indent=4, ensure_ascii=False)

    model_bundle = {
        "config": CONFIG,
        "experiment_config": experiment,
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
        "classifier_type": classifier_type,
        "k_neighbors": k_neighbors if classifier_type == "knn" else None,
    }

    model_path = exp_dir / "model_bundle.joblib"
    save_model_bundle(model_bundle, model_path)

    summary = {
        "experiment_id": exp_id,
        "split_strategy": split_strategy,
        "classifier_type": classifier_type,
        "k_neighbors": k_neighbors if classifier_type == "knn" else None,
        "pca_components": int(n_components_real),
        "explained_variance": explained_variance,
        "accuracy": metrics["accuracy"],
        "precision_revision": metrics["precision_revision"],
        "recall_revision": metrics["recall_revision"],
        "n_train": metrics["n_train"],
        "n_test": metrics["n_test"],
        "n_train_groups": metrics["n_train_groups"],
        "n_test_groups": metrics["n_test_groups"],
        "metrics_path": str(metrics_path),
        "results_path": str(results_path),
        "confusion_matrix_path": str(confusion_path),
        "model_path": str(model_path),
    }

    print(f"Accuracy: {summary['accuracy']:.4f}")
    print(f"Precisión revisión: {summary['precision_revision']:.4f}")
    print(f"Sensibilidad revisión: {summary['recall_revision']:.4f}")
    print(f"Varianza PCA: {summary['explained_variance']:.4f}")

    return summary


def plot_metrics_comparison(summary_df: pd.DataFrame) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    labels = summary_df["experiment_id"].tolist()
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(x - width, summary_df["accuracy"], width, label="Accuracy")
    ax.bar(x, summary_df["precision_revision"], width, label="Precisión revisión")
    ax.bar(x + width, summary_df["recall_revision"], width, label="Sensibilidad revisión")

    ax.set_title("Comparación de métricas por experimento")
    ax.set_ylabel("Valor")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.legend()

    plt.tight_layout()
    plt.savefig(EXPERIMENTS_DIR / "metrics_comparison.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(summary_df["precision_revision"], summary_df["recall_revision"])

    for _, row in summary_df.iterrows():
        ax.annotate(
            row["experiment_id"],
            (row["precision_revision"], row["recall_revision"]),
            fontsize=8,
        )

    ax.set_title("Precisión vs sensibilidad para la clase Revisión")
    ax.set_xlabel("Precisión revisión")
    ax.set_ylabel("Sensibilidad revisión")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(EXPERIMENTS_DIR / "precision_recall_scatter.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(summary_df["experiment_id"], summary_df["explained_variance"])
    ax.set_title("Varianza explicada acumulada por PCA")
    ax.set_ylabel("Varianza explicada")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=35)

    plt.tight_layout()
    plt.savefig(EXPERIMENTS_DIR / "pca_variance_comparison.png", dpi=150)
    plt.close()


def choose_best_experiment(summary_df: pd.DataFrame) -> pd.Series:
    """
    Selecciona el mejor experimento.

    Criterio:
        1. Maximizar la métrica configurada, por defecto recall_revision.
        2. En empate, maximizar accuracy.
        3. En empate, maximizar precision_revision.
    """

    sorted_df = summary_df.sort_values(
        by=[EXPERIMENT_SELECTION_METRIC, "accuracy", "precision_revision"],
        ascending=[False, False, False],
    )

    return sorted_df.iloc[0]


def export_best_as_final(best_row: pd.Series) -> None:
    best_model_path = Path(best_row["model_path"])
    best_metrics_path = Path(best_row["metrics_path"])
    best_results_path = Path(best_row["results_path"])
    best_confusion_path = Path(best_row["confusion_matrix_path"])

    shutil.copy2(best_model_path, MODEL_PATH)
    shutil.copy2(best_metrics_path, METRICS_PATH)
    shutil.copy2(best_results_path, RESULTS_PATH)
    shutil.copy2(best_confusion_path, CONFUSION_MATRIX_PATH)

    best_info = best_row.to_dict()

    with open(BEST_EXPERIMENT_PATH, "w", encoding="utf-8") as file:
        json.dump(best_info, file, indent=4, ensure_ascii=False)


def main() -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Cargando dataset seleccionado con metadata...")

    df = load_selected_dataset(SELECTED_DATA_DIR)

    print("\nImágenes disponibles:")
    print(df["class_name"].value_counts())

    if "group_id" in df.columns:
        print(f"\nGrupos únicos detectados: {df['group_id'].nunique()}")

    print("\nExtrayendo características una sola vez para todos los experimentos...")

    X, y, paths, groups = build_feature_matrix(df)

    print(f"\nMatriz X: {X.shape}")
    print(f"Vector y: {y.shape}")

    summaries = []

    for experiment in EXPERIMENT_RUNS:
        summary = run_single_experiment(
            experiment=experiment,
            X=X,
            y=y,
            paths=paths,
            groups=groups,
        )
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(EXPERIMENTS_SUMMARY_PATH, index=False, encoding="utf-8-sig")

    plot_metrics_comparison(summary_df)

    best_row = choose_best_experiment(summary_df)
    export_best_as_final(best_row)

    print("\n" + "=" * 80)
    print("EXPERIMENTOS FINALIZADOS")
    print("=" * 80)
    print(f"Resumen guardado en: {EXPERIMENTS_SUMMARY_PATH}")
    print(f"Mejor experimento: {best_row['experiment_id']}")
    print(f"Accuracy: {best_row['accuracy']:.4f}")
    print(f"Precisión revisión: {best_row['precision_revision']:.4f}")
    print(f"Sensibilidad revisión: {best_row['recall_revision']:.4f}")
    print(f"Modelo final copiado en: {MODEL_PATH}")
    print(f"Matriz final copiada en: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
