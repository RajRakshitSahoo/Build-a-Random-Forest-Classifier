# 📊 Task 1: Random Forest Classifier — Customer Churn
**Level 3 (Advanced) | Machine Learning Project**

---

## 📌 Overview
This project implements a **Random Forest Classifier** on the Telecom Customer Churn dataset
to predict which customers are likely to leave. The pre-split train/test sets are used
exactly as provided.

---

## 🎯 Objectives

| # | Objective | Status |
|---|-----------|--------|
| 1 | Train a Random Forest and tune hyperparameters (n_estimators, max_depth, etc.) | ✅ |
| 2 | Evaluate with cross-validation and metrics (precision, recall, F1, AUC-ROC) | ✅ |
| 3 | Feature importance analysis (MDI + Permutation) | ✅ |
| 4 | Visualize results with professional plots | ✅ |

---

## 📁 Project Structure

```
random_forest_churn_project/
│
├── churn-bigml-80.csv                  ← Training dataset (2666 samples)
├── churn-bigml-20.csv                  ← Test dataset (667 samples)
├── random_forest_churn.py              ← Full Python script
├── Task1_RandomForest_Churn.ipynb      ← Interactive Jupyter Notebook
├── requirements.txt                    ← Python dependencies
├── README.md                           ← This file
│
└── outputs/
    ├── plot1_eda_overview.png          ← EDA: churn distribution + feature histograms
    ├── plot2_correlation_heatmap.png   ← Feature correlation matrix
    ├── plot3_confusion_matrix.png      ← Confusion matrix on test set
    ├── plot4_roc_pr_curves.png         ← ROC curve + Precision-Recall curve
    ├── plot5_feature_importance.png    ← MDI + Permutation feature importance
    ├── plot6_cv_scores.png             ← Cross-validation metric bar + line charts
    ├── plot7_learning_curve.png        ← Learning curve (F1 vs training size)
    ├── plot8_hyperparam_n_estimators.png ← Hyperparameter tuning plot
    ├── plot9_top_features_boxplot.png  ← Top-3 feature distributions by churn
    ├── feature_importance.csv          ← Feature importance table (MDI)
    ├── test_predictions.csv            ← Test set with predicted labels + probabilities
    └── model_summary.csv               ← Model performance summary
```

---

## 🛠️ Tools & Libraries

| Tool | Purpose |
|------|---------|
| **scikit-learn** | RandomForestClassifier, GridSearchCV, cross-validation, metrics |
| **pandas / numpy** | Data loading, manipulation |
| **matplotlib** | All plotting |
| **seaborn** | Heatmap, styling |

---

## ▶️ How to Run

### Option A — Python Script
```bash
pip install -r requirements.txt
python random_forest_churn.py
```

### Option B — Jupyter Notebook
```bash
pip install -r requirements.txt
jupyter notebook Task1_RandomForest_Churn.ipynb
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Training samples | 2,666 |
| Test samples | 667 |
| Total features | 20 (19 after preprocessing) |
| Target | Churn (binary: True/False) |
| Churn rate (train) | ~14.5% |
| Churn rate (test) | ~14.2% |

### Key Features
- `Total day minutes` / `Total eve minutes` / `Total night minutes`
- `Customer service calls`
- `International plan` / `Voice mail plan`
- `Number vmail messages`, `Total intl minutes`, etc.

---

## 🔬 Methodology

### Preprocessing
- Removed charge columns (exact linear transforms of minutes → redundant)
- Removed `State` and `Area code` (low signal, high cardinality)
- Label-encoded `International plan` and `Voice mail plan`
- No scaling needed (tree-based model)

### Hyperparameter Tuning
GridSearchCV over:
- `n_estimators`: [100, 200, 300]
- `max_depth`: [None, 10, 20]
- `min_samples_split`: [2, 5]
- `max_features`: ['sqrt', 'log2']

Optimized for **F1-score** (appropriate for imbalanced classes)

### Evaluation
- **5-Fold Stratified Cross-Validation** on training set
- **Held-out test set** (bigml-20) evaluation
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | ~94.4% |
| Test ROC-AUC | ~0.925 |
| Test PR-AUC | ~0.874 |
| CV F1 (5-Fold) | ~0.775 ± 0.026 |
| CV ROC-AUC | ~0.910 ± 0.009 |

---

## 💡 Top Predictors of Churn

| Rank | Feature | Insight |
|------|---------|---------|
| 1 | Total day minutes | High daytime usage → higher churn risk |
| 2 | Customer service calls | Frequent complaints are a strong signal |
| 3 | Total eve minutes | Evening usage also discriminates churners |
| 4 | International plan | International subscribers churn at higher rates |

---

## 🔑 Business Insights
- Customers with **4+ service calls** should be flagged for immediate retention action
- High daytime usage customers are at risk — consider loyalty programs
- **International plan** subscribers churn disproportionately — review pricing/value
- The model can be deployed as a **churn scoring API** to rank at-risk customers daily

---

*Project by: Task 1 — Random Forest Classifier | Level 3 Advanced*
