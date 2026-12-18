from __future__ import annotations

import json
import warnings
import joblib

from src.config import FIGURES_DIR, MODELS_DIR
from src.evaluation import evaluate_with_business_cost, run_cv_benchmark, tune_top_models
from src.pipeline import get_model_suite, load_clean_data, make_stratified_splits
from src.plots import (
    export_cost_curve,
    export_pr_curves,
    export_regularization_curves,
    export_xai_importance,
)

warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_clean_data()
    X_train, X_val, X_test, y_train, y_val, y_test = make_stratified_splits(X, y)

    models = get_model_suite(X_train)
    cv_table = run_cv_benchmark(models, X_train, y_train)
    print(cv_table.to_string(index=False))
    cv_table.to_csv(MODELS_DIR / "cv_benchmark.csv", index=False)

    fitted_models = tune_top_models(models, X_train, y_train)
    export_pr_curves(fitted_models, X_val, y_val)
    export_regularization_curves(X_train, y_train)

    best_pipe = fitted_models["HistGradientBoosting (Tuned)"]
    imp_df = export_xai_importance(best_pipe, X_val, y_val)
    print("\nTop-5 Features:\n", imp_df.head(5).to_string(index=False))

    metrics, thresholds, costs = evaluate_with_business_cost(best_pipe, X_val, y_val, X_test, y_test)
    export_cost_curve(thresholds, costs, metrics["optimal_threshold"])
    print("\nHoldout Test Metrics:\n", json.dumps(metrics, indent=2))

    joblib.dump(best_pipe, MODELS_DIR / "best_hgb_pipeline.joblib")
    (MODELS_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
