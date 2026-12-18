from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE


def run_cv_benchmark(
    models: dict[str, Pipeline], X_train: pd.DataFrame, y_train: pd.Series
) -> pd.DataFrame:
    """Evaluate all 4 paradigms with 5-Fold Stratified CV."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"}
    rows = []

    for name, pipe in models.items():
        t0 = time.perf_counter()
        res = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True, n_jobs=-1
        )
        rows.append(
            {
                "Model": name,
                "Train_PR_AUC": round(float(res["train_pr_auc"].mean()), 4),
                "CV_PR_AUC": round(float(res["test_pr_auc"].mean()), 4),
                "Overfit_Gap": round(
                    float(res["train_pr_auc"].mean() - res["test_pr_auc"].mean()), 4
                ),
                "CV_ROC_AUC": round(float(res["test_roc_auc"].mean()), 4),
                "CV_F1": round(float(res["test_f1"].mean()), 4),
                "Fit_Time_s": round(time.perf_counter() - t0, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("CV_PR_AUC", ascending=False)


def tune_top_models(
    models: dict[str, Pipeline], X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, Pipeline]:
    """Systematically tune 2 distinct paradigms via RandomizedSearchCV."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tuned: dict[str, Pipeline] = {}

    hgb_params = {
        "clf__learning_rate": [0.02, 0.05, 0.08, 0.1],
        "clf__max_depth": [3, 4, 6, 8, None],
        "clf__min_samples_leaf": [15, 25, 50, 100],
        "clf__l2_regularization": [0.0, 0.5, 1.0, 5.0, 10.0],
    }
    search_hgb = RandomizedSearchCV(
        models["3_HistGradientBoosting"],
        param_distributions=hgb_params,
        n_iter=20,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    search_hgb.fit(X_train, y_train)
    tuned["HistGradientBoosting (Tuned)"] = search_hgb.best_estimator_

    rf_params = {
        "clf__n_estimators": [150, 250, 400],
        "clf__max_depth": [8, 12, 16, None],
        "clf__min_samples_leaf": [5, 10, 20, 40],
        "clf__max_features": ["sqrt", 0.3, 0.5],
    }
    search_rf = RandomizedSearchCV(
        models["2_RandomForest"],
        param_distributions=rf_params,
        n_iter=15,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    search_rf.fit(X_train, y_train)
    tuned["RandomForest (Tuned)"] = search_rf.best_estimator_
    tuned["LogisticRegression (L2)"] = models["1_LogisticRegression_L2"].fit(X_train, y_train)
    return tuned


def evaluate_with_business_cost(
    best_pipe: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fp_cost: float = 1.0,
    fn_cost: float = 8.0,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Tune decision threshold on Validation via asymmetric cost, then evaluate Test."""
    val_probs = best_pipe.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.05, 0.90, 86)
    costs = np.array(
        [
            confusion_matrix(y_val, (val_probs >= t).astype(int)).ravel()[1] * fp_cost
            + confusion_matrix(y_val, (val_probs >= t).astype(int)).ravel()[2] * fn_cost
            for t in thresholds
        ]
    )
    best_thresh = float(thresholds[int(np.argmin(costs))])

    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= best_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

    metrics = {
        "optimal_threshold": round(best_thresh, 3),
        "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "test_f1_at_opt_threshold": round(float(f1_score(y_test, test_preds)), 4),
        "test_confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }
    return metrics, thresholds, costs
