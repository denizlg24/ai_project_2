from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from model.src.config import FIGURES_DIR


def _ensure_dir() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(y_true, scores, threshold: float, model_name: str) -> Path:
    _ensure_dir()
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(cm, display_labels=["non-fraud", "fraud"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {model_name}")
    out = FIGURES_DIR / f"confusion_matrix_{model_name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pr_curve(y_true, scores, model_name: str) -> Path:
    _ensure_dir()
    p, r, _ = precision_recall_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(r, p)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {model_name}")
    ax.grid(True, alpha=0.3)
    out = FIGURES_DIR / f"pr_curve_{model_name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_curve(y_true, scores, model_name: str) -> Path:
    _ensure_dir()
    fpr, tpr, _ = roc_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.grid(True, alpha=0.3)
    out = FIGURES_DIR / f"roc_curve_{model_name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_score_distribution(y_true, scores, model_name: str) -> Path:
    _ensure_dir()
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(scores[y_true == 0], bins=50, alpha=0.6, label="non-fraud", density=True)
    ax.hist(scores[y_true == 1], bins=50, alpha=0.6, label="fraud", density=True)
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Density")
    ax.set_title(f"Score Distribution — {model_name}")
    ax.legend()
    out = FIGURES_DIR / f"score_distribution_{model_name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_feature_importance(model, feature_names: list[str], model_name: str, top: int = 15) -> Path | None:
    _ensure_dir()
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_).ravel())
    else:
        return None

    order = np.argsort(values)[::-1][:top]
    names = [feature_names[i] for i in order]
    vals = values[order]

    fig, ax = plt.subplots(figsize=(6, max(3, 0.3 * len(names))))
    ax.barh(range(len(names)), vals[::-1])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance — {model_name}")
    out = FIGURES_DIR / f"feature_importance_{model_name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pr_curves_combined(scored: dict[str, tuple[np.ndarray, np.ndarray]]) -> Path:
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y_true, scores) in scored.items():
        p, r, _ = precision_recall_curve(y_true, scores)
        ax.plot(r, p, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out = FIGURES_DIR / "pr_curves.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out
