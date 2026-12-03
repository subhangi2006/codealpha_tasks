"""Train disease classifiers on the UCI Heart Disease dataset (ID 45)."""
from pathlib import Path
import json
import warnings
import joblib
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parent
MODEL_DIR, REPORT_DIR = ROOT / "models", ROOT / "reports"

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    print("Downloading UCI Heart Disease dataset (ID: 45)...")
    heart = fetch_ucirepo(id=45)
    X = heart.data.features.copy()
    y_raw = heart.data.targets.iloc[:, 0]
    y = (pd.to_numeric(y_raw, errors="coerce").fillna(0) > 0).astype(int)
    X = X.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    feature_names = X.columns.tolist()
    defaults = X.median(numeric_only=True).fillna(0).to_dict()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    prep = ColumnTransformer([("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), X.columns.tolist())])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced"),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42)
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.04,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42
        )
    except ImportError as exc:
        raise SystemExit("XGBoost is required. Install with: pip install -r requirements.txt") from exc

    results, best_name, best_auc = {}, None, -1.0
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", prep), ("classifier", estimator)])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, prob)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(auc),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0)
        }
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(pipeline, MODEL_DIR / f"{safe_name}.joblib")
        print(f"{name}: accuracy={results[name]['accuracy']:.3f}, ROC-AUC={auc:.3f}")
        if auc > best_auc:
            best_name, best_auc = name, auc

    best_file = best_name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(joblib.load(MODEL_DIR / best_file), MODEL_DIR / "best_model.joblib")
    (MODEL_DIR / "feature_names.json").write_text(json.dumps(feature_names, indent=2))
    (MODEL_DIR / "feature_defaults.json").write_text(json.dumps(defaults, indent=2))
    (REPORT_DIR / "metrics.json").write_text(json.dumps({
        "dataset": "UCI Heart Disease (ID 45)",
        "target_definition": "0 = no disease; original target > 0 = disease",
        "test_size": 0.20, "random_state": 42,
        "selected_model_by_roc_auc": best_name, "models": results
    }, indent=2))
    print(f"Best model by ROC-AUC: {best_name}")
    print("Saved models and evaluation report.")

if __name__ == "__main__":
    main()
