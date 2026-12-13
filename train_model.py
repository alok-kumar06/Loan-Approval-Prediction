"""
Phase 1: Training script.

Run once:  python train_model.py
Output:    model/loan_pipeline.pkl  (the whole preprocessing + model pipeline)
           model/metrics.json       (numbers shown on the app's Performance page)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "loan_data.csv"
MODEL_DIR = BASE / "model"
RANDOM_STATE = 42

# Column groups. Credit_History is stored as 0/1 but it means "good / bad",
# so it is treated as a category, not a number.
NUMERIC_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education",
                    "Self_Employed", "Credit_History", "Property_Area"]


def build_pipeline(model):
    """Preprocessing + model in ONE object, so the app can reuse it as-is."""
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy="median")),   # missing numbers -> median
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),  # missing text -> mode
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("cat", categorical, CATEGORICAL_COLS),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def feature_importance(pipe, top_n=8):
    """Which inputs matter most to the saved model (for the Performance page)."""
    names = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    model = pipe.named_steps["model"]
    values = abs(model.coef_[0]) if hasattr(model, "coef_") else model.feature_importances_

    # One-hot makes columns like "Property_Area_Rural"; group them back to the
    # original column ("Property_Area") and keep the strongest one.
    grouped = {}
    for name, value in zip(names, values):
        original = next((c for c in CATEGORICAL_COLS if name.startswith(c + "_")), name)
        grouped[original] = max(grouped.get(original, 0), float(value))
    ranked = sorted(grouped.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [{"feature": n, "importance": round(v, 4)} for n, v in ranked]


def main():
    df = pd.read_csv(DATA_PATH)

    # 1. Clean: Loan_ID is just a unique label, nothing to learn from it.
    df = df.drop(columns=["Loan_ID"])
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = (df["Loan_Status"] == "Y").astype(int)   # 1 = Approved, 0 = Rejected

    # 2. Split 80/20. stratify keeps the Approved/Rejected ratio the same in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # 3. Two simple, explainable models.
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    }

    results, fitted = {}, {}
    for name, model in candidates.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        # 5-fold CV on the training part: a steadier number than one small test set.
        cv_f1 = cross_val_score(build_pipeline(model), X_train, y_train, cv=5, scoring="f1")
        results[name] = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),  # [[TN, FP], [FN, TP]]
        }
        fitted[name] = pipe
        print(f"{name:20s} acc={results[name]['accuracy']:.3f}  "
              f"prec={results[name]['precision']:.3f}  rec={results[name]['recall']:.3f}  "
              f"f1={results[name]['f1']:.3f}  cv_f1={results[name]['cv_f1_mean']:.3f}")

    # 4. Keep the model with the best F1 score.
    best = max(results, key=lambda n: results[n]["f1"])
    print(f"\nBest model: {best}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[best], MODEL_DIR / "loan_pipeline.pkl")

    metrics = {
        "best_model": best,
        "models": results,
        "feature_importance": feature_importance(fitted[best]),
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "approved": int(y.sum()),
            "rejected": int((1 - y).sum()),
        },
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved model/loan_pipeline.pkl and model/metrics.json")


if __name__ == "__main__":
    main()
