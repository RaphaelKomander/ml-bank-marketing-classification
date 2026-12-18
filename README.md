# Bank Marketing Classification — Leak-Free ML & XAI Pipeline

> **Capstone Project — Machine Learning Specialization (alfatraining)**  
> *Author:* Raphael Komander | *Domain:* Financial Services & Direct Marketing Decision Support

---

## 1. Executive Summary & Business Problem
Outbound telemarketing campaigns face a classic **asymmetric cost problem** under severe class imbalance (`11.7%` conversion rate across `45,211` client contacts; [UCI Dataset ID 222](https://doi.org)):
* **Goal:** Predict prior to phone contact whether a client will subscribe to a term deposit (`y = yes`).
* **Pre-Event Information Boundary (Data Leakage Audit):** Features unavailable prior to dialing—specifically `duration` (call length in seconds)—are strictly excluded (`15` valid pre-call predictors retained) so the model reflects real-time deployment conditions.
* **Evaluation Strategy:** Because standard Accuracy (`88.3%` dummy baseline) is misleading on imbalanced data, models are evaluated via **PR-AUC (`average_precision`)**, **ROC-AUC**, **F1-Score**, and **cost-sensitive probability threshold optimization** (C<sub>FP</sub> = 1, C<sub>FN</sub> = 8).

---

## 2. Verified Key Results

| Metric / Operational KPI | Dummy Baseline | Tuned `HistGradientBoosting` | Lift / Impact |
| :--- | :---: | :---: | :--- |
| **5-Fold CV PR-AUC** (`N = 27,126`) | `0.1170` | **`0.4169`** | `3.56x` over baseline |
| **Holdout Test PR-AUC** (`N = 9,043`) | `0.1170` | **`0.4481`** | `3.83x` over baseline |
| **Holdout Test ROC-AUC** (`N = 9,043`) | `0.5000` | **`0.7857`** | `+0.2857` AUC |
| **Call Volume & Conversion Rate** (`τ* = 0.47`) | `100%` calls / `11.7%` conv. | **`24.4%` calls / `30.7%` conv.** | **`-75.6%` calls**, `64.1%` recall |

---

### Subgroup Fairness & Cold-Start Audit (`τ* = 0.47` on Holdout Test)
To verify robustness across customer life stages and campaign history prior to production deployment, predictions were audited across age brackets and cold-start segments (`poutcome = unknown`, `81.5%` of test clients):

| Customer Segment | Test `N` | Base Conv. | `PR-AUC` | `ROC-AUC` | Call Share | Recall | Call Conv. Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Holdout Test** | `9,043` | `11.7%` | `0.4481` | `0.7857` | `24.4%` | `64.1%` | **`30.7%`** |
| **Warm History (`poutcome != unknown`)** | `1,673` | `24.0%` | **`0.6373`** | `0.8337` | `46.4%` | `84.5%` | **`43.7%`** |
| **Cold-Start (`poutcome = unknown`)** | `7,370` | `8.9%` | `0.2941` | `0.7400` | `19.4%` | `51.6%` | **`23.7%`** |
| **Cold-Start + Young (`<25`)** | `123` | `21.1%` | `0.4089` | `0.7554` | `56.9%` | `84.6%` | **`31.4%`** |
| **Cold-Start + Core Working (`25–60`)** | `7,112` | `8.2%` | `0.2789` | `0.7231` | `17.3%` | `46.3%` | **`22.0%`** |
| **Cold-Start + Retired (`>60`)** | `135` | `35.6%` | `0.4330` | `0.5740` | `97.0%` | `97.9%` | **`35.9%`** |

### Key Audit Takeaways & Production Governance Recommendations
* **Cold-Start Separation:** Prospects with prior campaign history (`poutcome != unknown`, `N = 1,673`) achieve **`PR-AUC = 0.6373`** (`84.5%` recall, `43.7%` conversion), whereas first-time contacts (`poutcome = unknown`, `N = 7,370`, `81.5%` of test clients) achieve **`PR-AUC = 0.2941`** (still a `2.7x` conversion lift over their `8.9%` base rate). In production, **cold-start acquisition leads should be scored by a dedicated acquisition model** enriched with account-balance velocity and digital engagement features.
* **Segment-Specific Threshold Calibration:** Young prospects (`<25`) are not suppressed (`84.6%` recall in cold-start, `31.4%` conversion), whereas retirees (`>60`, `42.9%` overall base rate; `97.0%` call share in cold-start) nearly saturate the global `τ* = 0.47` cutoff and warrant a higher segment threshold (`τ ≈ 0.55`) alongside periodic GDPR/EU AI Act fairness audits.

---

## 3. Repository Architecture
```text
ml-bank-marketing-classification/
├── data/
│   ├── raw/                  # Unmodified UCI Bank Marketing dataset (ignored in Git)
│   └── processed/            # Cached leak-free splits (ignored in Git)
├── figures/                  # Publication-ready 300 DPI plots (01_eda to 05_threshold_cost)
├── models/                   # Benchmark CSV, test_metrics.json, and .joblib pipeline (ignored)
├── notebooks/
│   ├── 01_eda_and_leakage_audit.ipynb
│   ├── 02_error_analysis_and_xai.ipynb
│   └── 02_error_analysis_and_xai_on_subgroup.ipynb
├── report/                   # Final 8-page report (pipeline.pdf, slides.pdf)
├── src/
│   ├── __init__.py
│   ├── config.py             # Paths, seeds, and banned leakage features
│   ├── pipeline.py           # ColumnTransformer + 4 model paradigm factories
│   ├── evaluation.py         # Stratified CV benchmark, RandomizedSearchCV & cost threshold
│   ├── plots.py              # 300 DPI PR, regularization, XAI & cost-curve exporters
│   ├── train_evaluate.py     # Main training, tuning & holdout evaluation entry point
│   └── eda_and_errors.py     # Figure 01 EDA plot & concrete FP/FN test error audit
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 4. Methodology & Experimental Scope
1. **Leak-Free Splitting (`60 / 20 / 20`):** Stratified train/validation/test partitioning (`27,126` / `9,042` / `9,043`) performed *before* imputation, scaling (`StandardScaler`), or encoding (`OneHotEncoder`), encapsulated inside scikit-learn `Pipeline` objects.
2. **Multi-Paradigm Benchmarking & Tuning:**
   * **Baseline:** `DummyClassifier` (`most_frequent`)
   * **Linear Model:** `LogisticRegression` (L2-regularized, `class_weight="balanced"`)
   * **Bagging Ensemble:** `RandomForestClassifier` (tuned via `RandomizedSearchCV`, 15 iterations)
   * **Gradient Boosting:** `HistGradientBoostingClassifier` (tuned via `RandomizedSearchCV`, 20 iterations)
3. **Regularization & Generalization Analysis:** Systematic investigation of complexity penalties (`C` for L2 linear models; `max_depth`, `min_samples_leaf`, `l2_regularization` for gradient boosting) comparing Train vs. 5-Fold CV generalization gaps.
4. **Explainable AI (XAI) & Error Analysis:** Model-agnostic **Permutation Importance** (15 repeats on raw features optimizing `PR-AUC`), cost-curve threshold calibration (`τ* = 0.47`), and qualitative False Positive / False Negative case audits.

---

## 5. Quickstart
```bash
# 1. Clone via SSH
git clone git@github.com:RaphaelKomander/ml-bank-marketing-classification.git
cd ml-bank-marketing-classification

# 2. Install dependencies into the active Python 3.12 venv
pip install -r requirements.txt

# 3. Run 5-Fold CV benchmark, hyperparameter tuning & holdout evaluation
python -m src.train_evaluate

# 4. Export EDA Figure 01 & concrete False Positive / False Negative test audit
python -m src.eda_and_errors
```
