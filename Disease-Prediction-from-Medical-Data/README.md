# Disease Prediction from Medical Data

**CodeAlpha Task 4 — Disease Prediction from Medical Data**

## Objective
Build a binary classification demonstration that predicts the possibility of heart disease from structured patient data.

## Dataset
- **UCI Machine Learning Repository — Heart Disease**, dataset ID 45.
- The training script retrieves the dataset using the `ucimlrepo` package.
- Original target values are converted to a binary label: `0` means no disease; values greater than `0` mean disease present.
- Features include clinical attributes such as age, sex, chest-pain type, resting blood pressure, cholesterol, maximum heart rate, and exercise-related measurements.

## Algorithms
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

Preprocessing uses median imputation and standard scaling. The data is split into training and testing sets using stratified sampling. The model with the highest test ROC-AUC is saved as `models/best_model.joblib`.

## Setup and run
Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Windows:
```powershell
.venv\Scripts\activate
```

Install dependencies and train:
```bash
pip install -r requirements.txt
python train.py
```

Launch the app:
```bash
streamlit run app.py
```

The first training run needs an internet connection to retrieve the dataset from UCI.

## Evaluation
Training writes accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and classification reports for each algorithm to `reports/metrics.json`. Use the generated report for actual scores; no performance numbers are pre-reported.

## Structure
```text
Disease-Prediction-from-Medical-Data/
├── models/                 # Generated model files (not committed)
├── reports/                # Generated evaluation metrics
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

## Responsible use
This is an educational machine-learning project, not a clinically validated diagnostic tool. Predictions may be wrong and must not be used for diagnosis, treatment, or healthcare decisions. The dataset is relatively small and may not represent all patient populations. Consult qualified healthcare professionals for medical advice.

## Dataset reference
UCI Machine Learning Repository, Heart Disease (ID 45): https://archive.ics.uci.edu/dataset/45/heart+disease
