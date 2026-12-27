"""Rebuild the offline explorer from the supplied customer snapshot."""

import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
from pathlib import Path
import json, joblib
from lightgbm import LGBMClassifier

metrics = []
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import *
from sklearn.inspection import permutation_importance

os.chdir(Path(__file__).resolve().parent)
data = pd.read_csv("BankChurners.csv")
y = data.pop("Attrition_Flag").map({"Existing Customer": 0, "Attrited Customer": 1})
X = data.drop(
    columns=["CLIENTNUM", "Avg_Open_To_Buy", *data.filter(regex="^Naive_Bayes").columns]
)
assert X.shape == (10127, 18) and y.notna().all() and y.sum() == 1627
assert not X.isna().any().any() and data.CLIENTNUM.is_unique
train, test, a, b = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
assert not set(train.index) & set(test.index) and b.sum() == 325
balanced = dict(class_weight="balanced", random_state=42)


def boost():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, **balanced)


def evaluate(name, model, cols):
    u, v = train[cols], test[cols]
    prep = make_column_transformer(
        (StandardScaler(), u.select_dtypes("number").columns),
        (
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            u.select_dtypes("object").columns,
        ),
    )
    pipe = make_pipeline(prep, model).fit(u, a)
    pred = pipe.predict(v)
    score = pipe.decision_function(v) if name == "SVM" else pipe.predict_proba(v)[:, 1]
    metrics.append(
        [
            name,
            *[
                float(m(b, pred))
                for m in [accuracy_score, precision_score, recall_score, f1_score]
            ],
            float(roc_auc_score(b, score)),
        ]
    )
    print(
        name,
        *(
            round(float(m(b, pred)), 4)
            for m in [accuracy_score, precision_score, recall_score, f1_score]
        ),
        round(roc_auc_score(b, score), 5),
        confusion_matrix(b, pred).ravel(),
        flush=True
    )
    return pipe, score


print("Model | accuracy precision recall F1 ROC-AUC | TN FP FN TP")
pipe, p = evaluate("HGB", boost(), X.columns)
assert len(p) == 2026 and ((p >= 0) & (p <= 1)).all()
print(
    "Brier", brier_score_loss(b, p), "Average precision", average_precision_score(b, p)
)
for t in [0.1, 0.2, 0.3, 0.5, 0.7]:
    print(t, confusion_matrix(b, p >= t).ravel())
importance = permutation_importance(
    pipe, test, b, scoring="roc_auc", n_repeats=3, random_state=42
)
rank = pd.Series(importance.importances_mean, index=X.columns).sort_values(
    ascending=False
)
print(rank.round(5))
rows = test.assign(score=p, actual=b).sort_values("score", ascending=False)
activity = [
    c
    for c in X
    if c.startswith(
        ("Total_Trans", "Total_Ct", "Total_Amt", "Total_Revolving", "Avg_Util")
    )
]
assert len(activity) == 6
evaluate("Activity", boost(), activity)
evaluate("NoActivity", boost(), [c for c in X if c not in activity])
for name, model in [
    ("GaussianNB", GaussianNB()),
    ("KNN", KNeighborsClassifier(15)),
    ("Logistic", LogisticRegression(**balanced)),
    ("Tree", DecisionTreeClassifier(max_depth=8, **balanced)),
    ("SVM", SVC(**balanced)),
    ("Forest", RandomForestClassifier(n_estimators=500, **balanced)),
]:
    evaluate(name, model, X.columns)

light, q = evaluate(
    "LightGBM",
    LGBMClassifier(
        n_estimators=400, learning_rate=0.05, n_jobs=1, verbosity=-1, **balanced
    ),
    X.columns,
)
joblib.dump({"HGB": pipe, "LightGBM": light}, "models.joblib")
schema = {
    c: (
        sorted(X[c].unique().tolist())
        if X[c].dtype == "object"
        else [float(X[c].min()), float(X[c].max()), str(X[c].dtype)]
    )
    for c in X
}
samples = test.assign(HGB=p, LightGBM=q, actual=b)
payload = dict(
    rows=json.loads(samples.to_json(orient="records", double_precision=15)),
    metrics=metrics,
    schema=schema,
    importance=rank.to_dict(),
)
Path("study.json").write_text(json.dumps(payload))
