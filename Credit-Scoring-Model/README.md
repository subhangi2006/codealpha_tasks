# Credit Scoring Model

A machine-learning project that predicts whether a credit-card client is likely to default on the next payment. It compares Logistic Regression with Random Forest using a reproducible preprocessing and evaluation pipeline.

## Dataset
Use the **Default of Credit Card Clients** dataset from the UCI Machine Learning Repository. Place the downloaded CSV at `data/default_of_credit_card_clients.csv`. It must include the target column `default.payment.next.month` (or `default payment next month`), encoded as 0 = no default and 1 = default.

Dataset: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Setup
```bash
python -m venv .venv
```
Windows: ```powershell
.venv\Scripts\activate
```
Install: ```bash
python -m pip install -r requirements.txt
```

## Train and evaluate
```bash
python src/train.py
```
Optional dataset path: ```bash
python src/train.py --data path/to/your_dataset.csv
```
The script saves model pipelines in `models/` and metrics in `reports/metrics.json`.

## Predict
```bash
python src/predict.py --input path/to/new_clients.csv
```
The input CSV must contain the same feature columns used for training, excluding the target.

## Evaluation
Accuracy, precision, recall, F1-score, and ROC-AUC are generated when the project is run. No scores are pre-reported.

## Responsible use
This is an educational project, not a production credit decision system. Real-world use requires authorization, privacy safeguards, fairness and bias testing, explainability, validation, monitoring, and human oversight.
