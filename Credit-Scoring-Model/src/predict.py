"""Make predictions with a saved credit-default model pipeline."""
import argparse
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV containing feature columns")
    parser.add_argument("--model", default=str(ROOT / "models" / "random_forest.joblib"))
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()
    model = joblib.load(args.model)
    data = pd.read_csv(args.input)
    predictions = model.predict(data)
    probabilities = model.predict_proba(data)[:, 1]
    output = data.copy()
    output["predicted_default"] = predictions
    output["default_probability"] = probabilities
    output.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")

if __name__ == "__main__":
    main()
