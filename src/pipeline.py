from __future__ import annotations

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BANNED_LEAKAGE_COLS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RANDOM_STATE,
    UCI_DATASET_ID,
)

def load_clean_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load UCI Bank Marketing (ID 222) and enforce pre-call information boundary."""
    local_csv = DATA_RAW_DIR / "bank-full.csv"
    if local_csv.exists():
        df = pd.read_csv(local_csv, sep=";")
        X_raw = df.drop(columns=["y"])
        y = (df["y"] == "yes").astype(int)
    else:
        from ucimlrepo import fetch_ucirepo

        bank = fetch_ucirepo(id=UCI_DATASET_ID)
        X_raw = bank.data.features.copy()
        y = (bank.data.targets["y"] == "yes").astype(int)
        # Cache locally for fast offline runs
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        cache_df = X_raw.copy()
        cache_df["y"] = bank.data.targets["y"]
        cache_df.to_csv(local_csv, sep=";", index=False)

    # Strict pre-event leakage removal ('duration' is only known after the call ends)
    cols_to_drop = [c for c in BANNED_LEAKAGE_COLS if c in X_raw.columns]
    X = X_raw.drop(columns=cols_to_drop)
    return X, y


def make_stratified_splits(
    X: pd.DataFrame, y: pd.Series, use_cache: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create (or load cached) leak-free 60 / 20 / 20 stratified Train / Validation / Test splits."""
    cache_path = DATA_PROCESSED_DIR / "leak_free_splits.joblib"

    if use_cache and cache_path.exists():
        cached = joblib.load(cache_path)
        return (
            cached["X_train"],
            cached["X_val"],
            cached["X_test"],
            cached["y_train"],
            cached["y_val"],
            cached["y_test"],
        )

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_STATE
    )

    if use_cache:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "X_train": X_train,
                "X_val": X_val,
                "X_test": X_test,
                "y_train": y_train,
                "y_val": y_val,
                "y_test": y_test,
            },
            cache_path,
        )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build leak-free preprocessing pipeline fitted strictly inside CV folds."""
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def get_model_suite(X: pd.DataFrame) -> dict[str, Pipeline]:
    """Return Baseline + 3 distinct supervised learning paradigms wrapped in Pipelines."""
    models = {
        "0_Dummy_Baseline": DummyClassifier(strategy="most_frequent"),
        "1_LogisticRegression_L2": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "2_RandomForest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "3_HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.05,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }
    return {
        name: Pipeline(steps=[("prep", build_preprocessor(X)), ("clf", clf)])
        for name, clf in models.items()
    }
