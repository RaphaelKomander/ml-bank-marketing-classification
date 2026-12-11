# Bank Marketing Classification — Leak-Free ML & XAI Pipeline

[![Python 3.12](https://shields.io)](https://python.org)
[![scikit-learn](https://shields.io)](https://scikit-learn.org)
[![PCAP Certified](https://shields.io)](https://pythoninstitute.org)

> **Capstone Project — Machine Learning Specialization (alfatraining)**  
> *Author:* Raphael Komander | *Domain:* Financial Services & Direct Marketing Decision Support

---

## 1. Executive Summary & Business Problem
Outbound telemarketing campaigns face a classic **asymmetric cost problem** under severe class imbalance (`~11.7%` conversion rate across `45,211` client contacts; [UCI Dataset ID 222](https://doi.org)):
* **Goal:** Predict prior to phone contact whether a client will subscribe to a term deposit (`y = yes`).
* **Pre-Event Information Boundary (Data Leakage Audit):** Features unavailable prior to dialing—specifically `duration` (call length in seconds)—are strictly excluded so the model reflects real-time deployment conditions.
* **Evaluation Strategy:** Because standard Accuracy is misleading on imbalanced data, models are evaluated via **PR-AUC (`average_precision`)**, **ROC-AUC**, **F1-Score**, and **cost-sensitive probability threshold optimization**.

---

## 2. Repository Architecture
```text
ml-bank-marketing-classification/
├── data/
│   ├── raw/                  # Unmodified UCI Bank Marketing dataset (ignored in Git)
│   └── processed/            # Cached leak-free splits
├── figures/                  # Publication-ready 300 DPI plots (PR curves, XAI, Regularization)
├── models/                   # Serialized scikit-learn Pipeline (.joblib) + metadata
├── notebooks/
│   ├── 01_eda_and_leakage_audit.ipynb
│   └── 02_error_analysis_and_xai.ipynb
├── report/                   # 10-page scientific report (PDF) & presentation deck
├── src/
│   ├── __init__.py
│   ├── config.py             # Paths, seeds, and banned leakage features
│   ├── pipeline.py           # ColumnTransformer + model paradigm factories
│   └── train_evaluate.py     # Stratified CV benchmark, tuning, and figure export
├── README.md
├── requirements.txt
└── setup_project.py
```

---

## 3. Methodology & Experimental Scope
1. **Leak-Free Splitting (`60 / 20 / 20`):** Stratified train/validation/test partitioning performed *before* imputation, scaling (`StandardScaler`), or encoding (`OneHotEncoder`), encapsulated inside scikit-learn `Pipeline` objects.
2. **Multi-Paradigm Benchmarking:**
   * **Baseline:** `DummyClassifier` (`most_frequent`)
   * **Linear Model:** `LogisticRegression` (L2-regularized, `class_weight="balanced"`)
   * **Bagging Ensemble:** `RandomForestClassifier`
   * **Gradient Boosting:** `HistGradientBoostingClassifier`
3. **Regularization & Generalization Analysis:** Systematic investigation of complexity penalties (`C`, `max_depth`, `min_samples_leaf`, `l2_regularization`) comparing Train vs. 5-Fold CV generalization gaps.
4. **Explainable AI (XAI) & Error Analysis:** Permutation Importance and Partial Dependence Plots (PDP) paired with concrete False Positive / False Negative case audits and decision-threshold calibration.

---

## 4. Quickstart
```bash
# 1. Clone via SSH
git clone git@github.com:RaphaelKomander/ml-bank-marketing-classification.git
cd ml-bank-marketing-classification

# 2. Install dependencies into the active Python 3.12 venv
pip install -r requirements.txt

# 3. Run the 5-Fold Stratified CV benchmark & export figures
python -m src.train_evaluate
```
