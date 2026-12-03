"""Load and validate the credit-card default dataset."""
from pathlib import Path
import pandas as pd

TARGET_CANDIDATES = [
    "default.payment.next.month",
    "default payment next month",
    "default",
    "target",
]

def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Place the CSV in data/ or pass --data."
        )
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    target_col = next((c for c in TARGET_CANDIDATES if c in df.columns), None)
    if target_col is None:
        raise ValueError("Could not find target column. Expected one of: " + ", ".join(TARGET_CANDIDATES))
    y = pd.to_numeric(df.pop(target_col), errors="coerce")
    valid = y.notna()
    df, y = df.loc[valid].copy(), y.loc[valid].astype(int)
    id_columns = [c for c in df.columns if c.lower() in {"id", "unnamed: 0"}]
    df = df.drop(columns=id_columns, errors="ignore")
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1 values.")
    return df, y
