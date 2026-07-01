"""
Customer Churn Analysis for Telecom Industry
----------------------------------------------
Run this after placing 'Telco-Customer-Churn.csv' in the same folder.
Works in VS Code (Jupyter extension, run cell by cell) or PyCharm (run as plain script).

NOTE: This version is written for the IBM "Telco Customer Churn" dataset that
includes demographic/location columns (Age, Zip Code, Latitude, Longitude,
Churn Score, CLTV, Churn Category, Churn Reason, etc.) — NOT the older
21-column WA_Fn-UseC_ version. Column names below match this file exactly.

Before running, install dependencies in your activated venv:
    pip install pandas numpy matplotlib seaborn scikit-learn eli5
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
import eli5
from eli5.sklearn import PermutationImportance


# ----------------------------------------------------------------------
# STEP 1: LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv("Telco-Customer-Churn.csv")
print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df["Churn Label"].value_counts())


# ----------------------------------------------------------------------
# STEP 2: CLEAN DATA
# ----------------------------------------------------------------------
# Total Charges is already numeric in this file, but coerce defensively
# in case of any stray non-numeric entries.
df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
df["Total Charges"] = df["Total Charges"].fillna(df["Total Charges"].median())

# Drop identifier / pure-location columns that don't generalize as predictors.
id_location_cols = [
    "Customer ID", "Country", "State", "City", "Zip Code",
    "Latitude", "Longitude", "Population", "Quarter",
]
df.drop(columns=[c for c in id_location_cols if c in df.columns], inplace=True)

# Drop leakage columns: these are derived FROM the churn outcome itself
# (computed after a customer already churned), so including them would let
# the model "cheat" instead of learning real churn drivers.
leakage_cols = ["Churn Score", "Churn Category", "Churn Reason", "Customer Status"]
df.drop(columns=[c for c in leakage_cols if c in df.columns], inplace=True)

# Target variable
df["Churn"] = df["Churn Label"].map({"Yes": 1, "No": 0})
df.drop(columns=["Churn Label"], inplace=True)

print("\nMissing values after cleaning:\n", df.isnull().sum())


# ----------------------------------------------------------------------
# STEP 3: SQL AGGREGATION (using built-in sqlite3, no install needed)
# ----------------------------------------------------------------------
conn = sqlite3.connect(":memory:")
df.to_sql("customers", conn, index=False, if_exists="replace")

churn_by_contract = pd.read_sql(
    """
    SELECT Contract,
           COUNT(*) AS total_customers,
           SUM(Churn) AS churned,
           ROUND(100.0 * SUM(Churn) / COUNT(*), 2) AS churn_rate_pct
    FROM customers
    GROUP BY Contract
    """,
    conn,
)
print("\nChurn rate by contract type:\n", churn_by_contract)

churn_by_payment = pd.read_sql(
    """
    SELECT "Payment Method",
           COUNT(*) AS total_customers,
           SUM(Churn) AS churned,
           ROUND(100.0 * SUM(Churn) / COUNT(*), 2) AS churn_rate_pct
    FROM customers
    GROUP BY "Payment Method"
    """,
    conn,
)
print("\nChurn rate by payment method:\n", churn_by_payment)

avg_tenure = pd.read_sql(
    """
    SELECT Churn, AVG("Tenure in Months") AS avg_tenure_months
    FROM customers
    GROUP BY Churn
    """,
    conn,
)
print("\nAverage tenure by churn status:\n", avg_tenure)


# ----------------------------------------------------------------------
# STEP 4: EDA & VISUALIZATIONS
# (each chart is saved as a PNG so you can use them in your PPT/PDF report;
#  comment out plt.show() if running in PyCharm and you don't want pop-up windows)
# ----------------------------------------------------------------------
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.savefig("chart1_churn_distribution.png", bbox_inches="tight")
plt.show()

sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Churn by Contract Type")
plt.xticks(rotation=20)
plt.savefig("chart2_churn_by_contract.png", bbox_inches="tight")
plt.show()

sns.boxplot(x="Churn", y="Monthly Charge", data=df)
plt.title("Monthly Charges vs Churn")
plt.savefig("chart3_monthlycharges_vs_churn.png", bbox_inches="tight")
plt.show()

plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(numeric_only=True), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("chart4_correlation_heatmap.png", bbox_inches="tight")
plt.show()


# ----------------------------------------------------------------------
# STEP 5: ENCODE CATEGORICAL VARIABLES
# ----------------------------------------------------------------------
le = LabelEncoder()
categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))


# ----------------------------------------------------------------------
# STEP 6: TRAIN/TEST SPLIT & MODEL TRAINING
# ----------------------------------------------------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Optional comparison model (uncomment to also try Logistic Regression)
# log_model = LogisticRegression(max_iter=1000)
# log_model.fit(X_train, y_train)


# ----------------------------------------------------------------------
# STEP 7: EVALUATE THE MODEL
# ----------------------------------------------------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("chart5_confusion_matrix.png", bbox_inches="tight")
plt.show()


# ----------------------------------------------------------------------
# STEP 8: MODEL EXPLAINABILITY (ELI5)
# ----------------------------------------------------------------------
perm = PermutationImportance(model, random_state=42).fit(X_test, y_test)
explanation = eli5.format_as_text(
    eli5.explain_weights(perm, feature_names=X_test.columns.tolist())
)
print("\nFeature importance (ELI5):\n", explanation)


# ----------------------------------------------------------------------
# STEP 9: CUSTOMER SEGMENTATION
# ----------------------------------------------------------------------
df["Churn_Probability"] = model.predict_proba(X)[:, 1]


def segment(prob):
    if prob > 0.7:
        return "At Risk"
    elif prob > 0.3:
        return "Dormant"
    else:
        return "Loyal"


df["Segment"] = df["Churn_Probability"].apply(segment)
print("\nCustomer segment counts:\n", df["Segment"].value_counts())

# Save final results with predictions + segments for your report/dashboard
df.to_csv("churn_predictions_segmented.csv", index=False)
print("\nSaved: churn_predictions_segmented.csv")
print("Saved charts: chart1_churn_distribution.png through chart5_confusion_matrix.png")
print("\nDone! Use the saved CSV and PNG charts to build your PowerPoint and PDF report.")
