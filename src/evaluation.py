"""
Evaluation module for the image classification prototype.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from src.config import LABEL_NORMAL, LABEL_REVISION


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcula métricas básicas de clasificación.

    Se toma 'Requiere revisión humana' como clase positiva.
    """

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=LABEL_REVISION,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=LABEL_REVISION,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[LABEL_NORMAL, LABEL_REVISION],
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[LABEL_NORMAL, LABEL_REVISION],
        target_names=["Normal", "Requiere revisión humana"],
        zero_division=0,
        output_dict=True,
    )

    return {
        "accuracy": float(accuracy),
        "precision_revision": float(precision),
        "recall_revision": float(recall),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def save_metrics(metrics: dict, output_path: Path) -> None:
    """
    Guarda métricas en formato JSON.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)


def plot_confusion_matrix(metrics: dict, output_path: Path) -> None:
    """
    Genera y guarda una imagen de la matriz de confusión.
    """

    cm = np.array(metrics["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm)

    ax.set_title("Matriz de confusión")
    ax.set_xlabel("Etiqueta predicha")
    ax.set_ylabel("Etiqueta real")

    labels = ["Normal", "Requiere revisión"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, rotation=20)
    ax.set_yticklabels(labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    fig.colorbar(im)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
