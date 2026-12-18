from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_DIR, MODELS_DIR
from src.pipeline import load_clean_data, make_stratified_splits

plt.rcParams.update({"figure.dpi": 300, "savefig.bbox": "tight", "font.size": 10})


def export_eda_figure(X: pd.DataFrame, y: pd.Series) -> None:
    """Export Figure 01: Class imbalance & conversion rate by top driver (poutcome)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))

    # Left: Target Class Imbalance
    counts = y.value_counts().sort_index()
    bars = axes[0].bar(["No (0)", "Yes (1)"], counts.values, color=["#6c7a89", "#2b5c8f"])
    axes[0].set_title(f"Target Distribution (N = {len(y):,})")
    axes[0].set_ylabel("Number of Clients")
    for bar, val in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 500,
            f"{val:,}\n({val / len(y):.1%})",
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylim(0, counts.max() * 1.18)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Conversion Rate by Previous Campaign Outcome (poutcome)
    df_eda = pd.DataFrame({"poutcome": X["poutcome"].fillna("unknown"), "y": y})
    rates = df_eda.groupby("poutcome")["y"].agg(["mean", "count"]).sort_values("mean")
    axes[1].barh(rates.index, rates["mean"] * 100, color="#2b5c8f")
    axes[1].axvline(y.mean() * 100, linestyle="--", color="gray", label="Overall Mean (11.7%)")
    axes[1].set_title("Subscription Rate (%) by Prior Campaign Outcome")
    axes[1].set_xlabel("Term Deposit Subscription Rate (%)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_eda_class_imbalance.png")
    plt.close(fig)


def inspect_concrete_errors() -> None:
    """Extract high-confidence False Positives & False Negatives on Test Set (Pages 7-8)."""
    X, y = load_clean_data()
    _, _, X_test, _, _, y_test = make_stratified_splits(X, y)
    best_pipe = joblib.load(MODELS_DIR / "best_hgb_pipeline.joblib")

    audit = X_test.copy()
    audit["y_true"] = y_test.values
    audit["y_prob"] = best_pipe.predict_proba(X_test)[:, 1]
    audit["y_pred"] = (audit["y_prob"] >= 0.47).astype(int)

    cols = ["age", "job", "balance", "housing", "month", "campaign", "pdays", "poutcome", "y_prob"]
    print("\n--- TOP 3 HIGH-CONFIDENCE FALSE POSITIVES (y_true=0, high predicted prob) ---")
    fps = audit[(audit["y_true"] == 0) & (audit["y_pred"] == 1)].sort_values("y_prob", ascending=False)
    print(fps[cols].head(3).to_string())

    print("\n--- TOP 3 MISSED FALSE NEGATIVES (y_true=1, very low predicted prob) ---")
    fns = audit[(audit["y_true"] == 1) & (audit["y_pred"] == 0)].sort_values("y_prob", ascending=True)
    print(fns[cols].head(3).to_string())


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X_full, y_full = load_clean_data()
    export_eda_figure(X_full, y_full)
    inspect_concrete_errors()
    print("\nExported figures/01_eda_class_imbalance.png successfully.")
