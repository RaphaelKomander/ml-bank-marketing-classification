from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, RANDOM_STATE
from src.pipeline import build_preprocessor, get_model_suite

plt.rcParams.update({"figure.dpi": 300, "savefig.bbox": "tight", "font.size": 10})


def export_pr_curves(
    fitted_models: dict[str, Pipeline], X_val: pd.DataFrame, y_val: pd.Series
) -> None:
    """Export Validation Precision-Recall curves comparing all paradigms."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    prevalence = float(y_val.mean())
    ax.axhline(prevalence, linestyle="--", color="gray", label=f"Dummy Baseline (AP={prevalence:.3f})")

    for label, pipe in fitted_models.items():
        y_prob = pipe.predict_proba(X_val)[:, 1]
        prec, rec, _ = precision_recall_curve(y_val, y_prob)
        ap = average_precision_score(y_val, y_prob)
        ax.plot(rec, prec, linewidth=2, label=f"{label} (PR-AUC={ap:.3f})")

    ax.set_title("Precision-Recall Comparison on Validation Set (Without 'duration')")
    ax.set_xlabel("Recall (Captured Term-Deposit Subscribers)")
    ax.set_ylabel("Precision (Call Conversion Rate)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.savefig(FIGURES_DIR / "02_model_comparison_pr_curve.png")
    plt.close(fig)


def export_regularization_curves(X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """Export regularization/complexity curves across 2 distinct models."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    c_values = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    lr_train, lr_val = [], []
    for c in c_values:
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(X_train)),
                ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring="average_precision", return_train_score=True, n_jobs=-1)
        lr_train.append(res["train_score"].mean())
        lr_val.append(res["test_score"].mean())

    axes[0].semilogx(c_values, lr_train, "o--", label="Train PR-AUC")
    axes[0].semilogx(c_values, lr_val, "s-", label="5-Fold CV PR-AUC")
    axes[0].set_title("Logistic Regression: L2 Regularization (C)")
    axes[0].set_xlabel("Inverse Regularization Strength C (log scale)")
    axes[0].set_ylabel("PR-AUC")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    depths = [2, 3, 4, 6, 8, 12]
    hgb_train, hgb_val = [], []
    for d in depths:
        pipe = get_model_suite(X_train)["3_HistGradientBoosting"]
        pipe.set_params(clf__max_depth=d)
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring="average_precision", return_train_score=True, n_jobs=-1)
        hgb_train.append(res["train_score"].mean())
        hgb_val.append(res["test_score"].mean())

    axes[1].plot(depths, hgb_train, "o--", label="Train PR-AUC")
    axes[1].plot(depths, hgb_val, "s-", label="5-Fold CV PR-AUC")
    axes[1].set_title("HistGradientBoosting: Tree Depth Complexity")
    axes[1].set_xlabel("Maximum Tree Depth")
    axes[1].set_ylabel("PR-AUC")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_regularization_tradeoff.png")
    plt.close(fig)


def export_xai_importance(best_pipe: Pipeline, X_val: pd.DataFrame, y_val: pd.Series) -> pd.DataFrame:
    """Compute & plot Permutation Importance on raw features."""
    perm = permutation_importance(
        best_pipe, X_val, y_val, scoring="average_precision", n_repeats=15, random_state=RANDOM_STATE, n_jobs=-1
    )
    imp_df = pd.DataFrame(
        {"Feature": X_val.columns, "Importance_Mean": perm.importances_mean, "Importance_Std": perm.importances_std}
    ).sort_values("Importance_Mean", ascending=True)

    top = imp_df.tail(10)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(top["Feature"], top["Importance_Mean"], xerr=top["Importance_Std"], color="#2b5c8f")
    ax.set_title("XAI: Top-10 Permutation Importance (Validation PR-AUC Drop)")
    ax.set_xlabel("Mean Decrease in PR-AUC when Permuted")
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(FIGURES_DIR / "04_xai_permutation_importance.png")
    plt.close(fig)
    return imp_df.sort_values("Importance_Mean", ascending=False)


def export_cost_curve(thresholds: np.ndarray, costs: np.ndarray, best_thresh: float) -> None:
    """Export Validation business cost curve across decision thresholds."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(thresholds, costs, linewidth=2, color="#b83b2a")
    ax.axvline(best_thresh, linestyle="--", color="black", label=f"Optimal Threshold = {best_thresh:.2f}")
    ax.axvline(0.50, linestyle=":", color="gray", label="Default Threshold = 0.50")
    ax.set_title("Business Cost Optimization on Validation (FP Cost=1, FN Cost=8)")
    ax.set_xlabel("Classification Probability Threshold")
    ax.set_ylabel("Total Misclassification Cost")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.savefig(FIGURES_DIR / "05_threshold_cost_curve.png")
    plt.close(fig)
