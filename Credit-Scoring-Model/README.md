# Credit Scoring Model

A machine-learning project that predicts whether a credit-card client is likely to default on the next payment. It compares **Logistic Regression** with **Random Forest** using a reproducible preprocessing and evaluation pipeline.

> Add the dataset locally before training; raw data and trained model files are intentionally excluded from Git.

## Dataset
The project uses the **Default of Credit Card Clients** dataset from the UCI Machine Learning Repository. Download the CSV and place it at:

```text
data/default_of_credit_card_clients.csv
```

The CSV should include the target column `default.payment.next.month` (or `default payment next month`), encoded as 0 = no default and 1 = default.

Dataset: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Setup
```bash
python -m venv .venv
```

Windows activation:
```powershell
.venv\Scripts\activate
```

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Train and evaluate
```bash
python src/train.py
```

Optional custom dataset path:
```bash
python src/train.py --data path/to/your_dataset.csv
```

The script saves trained pipelines in `models/` and evaluation metrics in `reports/metrics.json`.

## Predict
Prepare a CSV with the same feature columns used for training, excluding the target:
```bash
python src/predict.py --input path/to/new_clients.csv
```

## Evaluation
The pipeline reports accuracy, precision, recall, F1-score, and ROC-AUC. No performance numbers are pre-reported; generate them by running the project on the dataset.

## Structure
```text
Credit-Scoring-Model/
├── data/
├── models/
├── reports/
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Responsible use
This is an educational project, not a production credit decision system. Real-world use requires authorization, privacy safeguards, fairness and bias testing, explainability, validation, monitoring, and human oversight.
