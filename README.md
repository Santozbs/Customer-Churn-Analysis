# 📉 Telecom Customer Churn Analysis

A complete end-to-end data science project that predicts customer churn for a telecom company using machine learning, with SQL-based aggregations, EDA visualizations, model explainability, and customer segmentation.

---

## 📁 Project Structure

```
customer_churn_project/
│
├── Telco-Customer-Churn.csv          # Raw dataset (IBM Telco, 7,000+ customers, 50 columns)
├── churn_analysis.py                 # Main analysis script (all 9 steps)
├── churn_predictions_segmented.csv   # Output: predictions + customer segments
├── chart1_churn_distribution.png
├── chart2_churn_by_contract.png
├── chart3_monthlycharges_vs_churn.png
├── chart4_correlation_heatmap.png
├── chart5_confusion_matrix.png
└── README.md
```

---

## 🔍 What This Project Does

| Step | Description |
|------|-------------|
| 1 | Load and inspect the dataset |
| 2 | Clean data (coerce types, drop ID/location/leakage columns) |
| 3 | SQL aggregations — churn rate by contract type, payment method, and tenure |
| 4 | EDA visualizations — distribution, box plots, and correlation heatmap |
| 5 | Encode categorical variables with `LabelEncoder` |
| 6 | Train a `RandomForestClassifier` with stratified 80/20 split |
| 7 | Evaluate — accuracy, confusion matrix, classification report, ROC-AUC |
| 8 | Explain feature importance using ELI5 permutation importance |
| 9 | Segment customers into **At Risk**, **Dormant**, and **Loyal** |

---

## 📊 Dataset

**IBM Telco Customer Churn Dataset** — the extended version with demographics, location, and service details (~7,000 customers, 50 columns).

Key columns used:

- `Tenure in Months`, `Monthly Charge`, `Total Charges`
- `Contract`, `Payment Method`, `Internet Type`
- `Online Security`, `Tech Support`, `Streaming TV`, etc.
- `Age`, `Number of Dependents`, `CLTV`, `Satisfaction Score`
- `Churn Label` (target: Yes / No)

> **Leakage columns dropped before modeling:** `Churn Score`, `Churn Category`, `Churn Reason`, `Customer Status` — these are derived after the churn event and would inflate model accuracy artificially.

---

## 🤖 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | ~96% |
| ROC-AUC | ~0.98 |
| Classifier | Random Forest (100 estimators) |

---

## 🧩 Customer Segments

| Segment | Churn Probability |
|---------|-------------------|
| 🔴 At Risk | > 70% |
| 🟡 Dormant | 30% – 70% |
| 🟢 Loyal | < 30% |

Segment labels and churn probabilities are saved to `churn_predictions_segmented.csv`.

---

## ⚙️ Setup & Usage

**1. Clone the repo**
```bash
git clone https://github.com/your-username/customer_churn_project.git
cd customer_churn_project
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn eli5
```

> ⚠️ Python 3.11 or 3.12 recommended. `eli5` may not have a wheel for Python 3.14 yet. If it fails to install, see the note below.

**3. Place the dataset**

Make sure `Telco-Customer-Churn.csv` is in the same folder as `churn_analysis.py`.

**4. Run the script**
```bash
python churn_analysis.py
```

Charts are saved as PNGs in the same folder. Final predictions are saved to `churn_predictions_segmented.csv`.

---

## 🔧 eli5 Not Installing?

If `eli5` fails on Python 3.14, the script can be modified to use scikit-learn's built-in equivalent instead — no extra package needed:

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
feat_imp = pd.Series(result.importances_mean, index=X_test.columns).sort_values(ascending=False)
print(feat_imp)
```

---

## 🛠️ Tech Stack

- **Python** — pandas, numpy
- **Visualization** — matplotlib, seaborn
- **SQL** — sqlite3 (built-in, no install)
- **ML** — scikit-learn (Random Forest, Logistic Regression)
- **Explainability** — eli5 (Permutation Importance)

---

## 📌 Notes

- The script uses `pandas` Copy-on-Write compatible syntax (no `inplace=True` on column slices) — compatible with pandas 2.x and above.
- All charts are print/presentation ready and saved automatically on each run.

---

## 📄 License

MIT License — free to use, modify, and distribute.
