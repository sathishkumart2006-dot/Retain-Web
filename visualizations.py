
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.inspection import permutation_importance

# -------------------------------
# 1. Load and prepare dataset
# -------------------------------

df = pd.read_csv("BankChurners.csv")

df["Attrition_Flag"] = df["Attrition_Flag"].map({
    "Existing Customer": 0,
    "Attrited Customer": 1
})

df = df.drop(columns=["CLIENTNUM", "Avg_Open_To_Buy"])
df = df.loc[:, ~df.columns.str.match(r"^Naive_Bayes")]

X = df.drop(columns=["Attrition_Flag"])
y = df["Attrition_Flag"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ), categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42
    ))
])

print("Training HGB model...")
model.fit(X_train, y_train)

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

print("Model training completed!")

# -------------------------------
# 2. ROC Curve
# -------------------------------

fpr, tpr, _ = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"HGB (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - HGB")
plt.legend()
plt.grid()
plt.savefig("01_ROC_Curve.png", dpi=300)
plt.show()

# -------------------------------
# 3. Feature Importance
# -------------------------------

print("Calculating feature importance...")

importance = permutation_importance(
    model, X_test, y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean
}).sort_values("Importance", ascending=False).head(10)

plt.figure(figsize=(9, 6))
sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)
plt.title("Top 10 Feature Importances - HGB")
plt.tight_layout()
plt.savefig("02_Feature_Importance.png", dpi=300)
plt.show()

# -------------------------------
# 4. Model Comparison
# -------------------------------

results = {
    "HGB": [97.19, 92.14, 90.15, 91.14],
    "LightGBM": [96.79, 90.12, 89.85, 89.98],
    "Random Forest": [95.16, 93.82, 74.77, 83.22],
    "Activity-only HGB": [94.67, 80.56, 88.00, 84.12],
    "Decision Tree": [92.60, 72.38, 87.08, 79.05],
    "SVM": [91.91, 69.30, 88.92, 77.90],
    "KNN": [90.82, 86.39, 50.77, 63.95],
    "GaussianNB": [86.82, 59.18, 57.54, 58.35],
    "Logistic Regression": [85.54, 53.20, 81.85, 64.48],
    "No-activity HGB": [78.78, 38.10, 51.69, 43.86]
}

comparison = pd.DataFrame(
    results,
    index=["Accuracy", "Precision", "Recall", "F1-score"]
).T

comparison.plot(kind="bar", figsize=(12, 6))
plt.ylabel("Score (%)")
plt.title("Machine Learning Model Comparison")
plt.xticks(rotation=40, ha="right")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig("03_Model_Comparison.png", dpi=300)
plt.show()

# -------------------------------
# 5. Precision-Recall Curve
# -------------------------------

precision, recall, _ = precision_recall_curve(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision, label=f"HGB (AP = {ap:.4f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - HGB")
plt.legend()
plt.grid()
plt.savefig("04_Precision_Recall_Curve.png", dpi=300)
plt.show()

# -------------------------------
# 6. Customer Risk Distribution
# -------------------------------

risk = pd.Series(y_prob * 100)

risk_categories = pd.cut(
    risk,
    bins=[-0.01, 30, 60, 100],
    labels=["Low", "Medium", "High"]
)

risk_counts = risk_categories.value_counts().reindex(
    ["Low", "Medium", "High"], fill_value=0
)

plt.figure(figsize=(7, 5))
plt.pie(
    risk_counts,
    labels=risk_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Predicted Customer Risk Distribution")
plt.savefig("05_Risk_Distribution.png", dpi=300)
plt.show()

# -------------------------------
# 7. Threshold Analysis
# -------------------------------

thresholds = np.arange(0.1, 1.0, 0.1)

tpr_values = []
fpr_values = []

for threshold in thresholds:
    predictions = (y_prob >= threshold).astype(int)

    tpr_values.append(
        recall_score(y_test, predictions, zero_division=0)
    )

    fpr_values.append(
        np.sum((predictions == 1) & (y_test == 0)) /
        np.sum(y_test == 0)
    )

plt.figure(figsize=(8, 5))
plt.plot(thresholds, tpr_values, marker="o", label="True Positive Rate")
plt.plot(thresholds, fpr_values, marker="s", label="False Positive Rate")
plt.xlabel("Classification Threshold")
plt.ylabel("Rate")
plt.title("Threshold Analysis - HGB")
plt.legend()
plt.grid()
plt.savefig("06_Threshold_Analysis.png", dpi=300)
plt.show()

print("\nAll six visualizations generated successfully!")
