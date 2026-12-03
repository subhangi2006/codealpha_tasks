"""Train Logistic Regression and Random Forest credit-default classifiers."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from preprocess import load_dataset

ROOT = Path(__file__).resolve().parents[1]

def build_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "default_of_credit_card_clients.csv"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    X, y = load_dataset(args.data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state, stratify=y)
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.random_state),
        "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=args.random_state, n_jobs=-1),
    }
    model_dir, report_dir = ROOT / "models", ROOT / "reports"
    model_dir.mkdir(exist_ok=True); report_dir.mkdir(exist_ok=True)
    results = {}
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor(X_train)), ("classifier", estimator)])
        pipeline.fit(X_train, y_train)
        pred, prob = pipeline.predict(X_test), pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        }
        results[name] = metrics
        joblib.dump(pipeline, model_dir / f"{name}.joblib")
        print(f"{name}: " + ", ".join(f"{k}={metrics[k]:.4f}" for k in ("accuracy","precision","recall","f1_score","roc_auc")))
    (report_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print("Best model by F1 score:", max(results, key=lambda k: results[k]["f1_score"]))

if __name__ == "__main__":
    main()
