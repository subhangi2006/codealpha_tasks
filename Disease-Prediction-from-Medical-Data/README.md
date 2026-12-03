# Disease Prediction from Medical Data

**CodeAlpha Task 4 — Disease Prediction from Medical Data**

## Objective
Build a binary classification demonstration that predicts the possibility of heart disease from structured patient data.

## Dataset
- **UCI Machine Learning Repository — Heart Disease**, dataset ID 45.
- The training script retrieves the dataset using the `ucimlrepo` package.
- Original target values are converted to a binary label: `0` means no disease; values greater than `0` mean disease present.
- Features include age, sex, chest-pain type, resting blood pressure, cholesterol, maximum heart rate, and exercise-related measurements.

## Algorithms
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

Preprocessing uses median imputation and standard scaling. The dataset is split into training and testing sets using stratified sampling (80% training, 20% testing). The training script selects the model with the highest test ROC-AUC.

## Test-set results

Results from the completed local training run:

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 86.9% | 0.950 |
| Random Forest | 88.5% | 0.955 |
| SVM | 86.9% | 0.944 |
| **XGBoost** | **90.2%** | **0.958** |

**Best model by ROC-AUC: XGBoost.**

These are results from one train/test split (random state 42), not a guarantee of performance on new populations or clinical data. The complete metrics, including precision, recall, F1-score and confusion matrices, are generated in `reports/metrics.json` when training runs.

## Setup and run
Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Windows:
```powershell
.venv\\Scripts\\activate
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

## Application test
The Streamlit interface was launched and a sample input was submitted successfully. For the sample with the app's pre-filled median feature values, the model returned a **12.2% estimated probability for the positive class** and classified the sample as negative. This is an application smoke test only; it is not a diagnosis or a measure of an individual's actual medical risk.

## Structure
```text
Disease-Prediction-from-Medical-Data/
├── models/                 # Generated model files (created by train.py)
├── reports/                # Evaluation metrics (created by train.py)
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

## Responsible use
This is an educational machine-learning project, not a clinically validated diagnostic tool. Predictions may be wrong and must not be used for diagnosis, treatment, or healthcare decisions. The dataset is relatively small and may not represent all patient populations. Consult qualified healthcare professionals for medical advice.

## Dataset reference
UCI Machine Learning Repository, Heart Disease (ID 45): https://archive.ics.uci.edu/dataset/45/heart+disease
