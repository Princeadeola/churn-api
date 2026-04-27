# Customer Churn Prediction API

A production-structured machine learning system that predicts telecom customer churn probability and explains each prediction using SHAP. Served via a tested FastAPI REST endpoint.

![API Docs](assets/api_docs.png)

---

## What this is

A complete ML pipeline built on the Telco Customer Churn dataset (7,043 customers, 21 features). The system ingests raw customer data, handles class imbalance, trains and compares three classifiers, selects the best model, generates SHAP explanations, and exposes predictions through a REST API with full input validation and automated tests.

**The API response tells a retention agent not just _who_ is at risk, but _why_:**

```json
{
  "churn_probability": 0.8892,
  "prediction": true,
  "confidence": "high",
  "top_factors": [
    {
      "feature": "Contract_Month-to-month",
      "direction": "increases",
      "impact_pct": 68.1,
      "description": "Contract Month-to-month increases churn risk by 68.1%"
    },
    {
      "feature": "tenure",
      "direction": "increases",
      "impact_pct": 51.2,
      "description": "tenure increases churn risk by 51.2%"
    },
    {
      "feature": "OnlineSecurity_No",
      "direction": "increases",
      "impact_pct": 22.8,
      "description": "OnlineSecurity No increases churn risk by 22.8%"
    }
  ],
  "model_info": {
    "model_name": "XGBoost",
    "threshold": 0.5248,
    "auc_roc": 0.8467
  }
}
```

---

## Model results

| Model               | AUC-ROC    | F1     | Recall | Precision |
| ------------------- | ---------- | ------ | ------ | --------- |
| XGBoost             | **0.8467** | 0.6405 | 0.7861 | 0.5404    |
| Random Forest       | 0.8427     | 0.6371 | 0.7861 | 0.5355    |
| Logistic Regression | 0.8406     | 0.6149 | 0.7834 | 0.5060    |

XGBoost selected as winner by AUC-ROC. Optimal prediction threshold: **0.5248** (tuned via precision-recall curve to maximise F1).

Top predictors by mean absolute SHAP value:

1. `Contract_Month-to-month` — 0.760
2. `tenure` — 0.406
3. `OnlineSecurity_No` — 0.241
4. `MonthlyCharges` — 0.228
5. `InternetService_Fiber optic` — 0.211

![Prediction Response](assets/prediction_response.png)

---

## Tech stack

Python 3.12 · scikit-learn · XGBoost · SHAP · FastAPI · Pydantic · Uvicorn · pytest · pandas · NumPy · joblib · Matplotlib · Seaborn · Jupyter

---

## Project structure

churn-api/
├── data/ # Raw CSV dataset
├── models/ # Saved pipeline, metadata, evaluation plots
├── notebooks/
│ └── 01_eda.ipynb # Exploratory data analysis
├── src/
│ ├── data.py # Data loading and train/test split
│ ├── pipeline.py # sklearn Pipeline construction
│ ├── train.py # Training, evaluation, model selection
│ ├── evaluate.py # Metrics, confusion matrix, ROC, PR curves
│ └── explainer.py # SHAP global and per-prediction explanations
├── api/
│ ├── main.py # FastAPI application and route handlers
│ ├── schemas.py # Pydantic request and response schemas
│ └── predictor.py # Model loading and inference layer
├── tests/
│ ├── test_api.py # API endpoint integration tests
│ ├── test_pipeline.py # Data loading and preprocessing unit tests
│ └── test_schemas.py # Pydantic schema validation tests
└── requirements.txt

---

## Setup

**Requirements:** Python 3.12, Git. On macOS run `brew install libomp` before setup.

```bash
# 1. Clone
git clone https://github.com/Princeadeola/churn-api.git
cd churn-api

# 2. Virtual environment
python3.12 -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows

# 3. Dependencies
pip install -r requirements.txt

# 4. Dataset
# Download WA_Fn-UseC_-Telco-Customer-Churn.csv from:
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
mv ~/Downloads/WA_Fn-UseC_-Telco-Customer-Churn.csv data/telco_churn.csv

# 5. Train the model
python -m src.train

# 6. Start the API
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` to explore the interactive API documentation.

---

## Running the tests

```bash
pytest tests/ -v
```

38 tests covering API endpoints, pipeline preprocessing, and schema validation. Runs in under 10 seconds.

---

## API reference

### GET /health

Returns service status and loaded model information.

```bash
curl http://localhost:8000/health
```

```json
{ "status": "ok", "model_name": "XGBoost", "threshold": 0.5248 }
```

### POST /predict

Predict churn probability for a single customer.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 2,
    "Contract": "Month-to-month",
    "MonthlyCharges": 85.50,
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "PaymentMethod": "Electronic check",
    "TotalCharges": 171.0
  }'
```

Returns 422 automatically for malformed input — missing required fields, wrong types, or out-of-range values are rejected before reaching the model.

---

## Key decisions

**Why AUC-ROC over accuracy for model selection?**
The dataset has a 2.8:1 class imbalance. A model predicting "no churn" for every customer achieves 73.5% accuracy while identifying zero at-risk customers. AUC-ROC measures ranking ability across all thresholds and is invariant to class imbalance.

**Why a sklearn Pipeline instead of manual preprocessing?**
A Pipeline saves preprocessing and modelling as one object. This guarantees that the exact same transformations applied during training are applied at inference time — column order, scaler parameters, encoder categories. Manual preprocessing scattered across scripts creates silent bugs when the order drifts between training and production.

**Why threshold 0.5248 instead of the default 0.5?**
The threshold was chosen by maximising F1 score on the precision-recall curve. Missing a churner costs the business more than a false alarm — the retention call is cheap, losing the customer is not. Threshold tuning is a business decision, not a modelling default.

**Why SHAP for explainability?**
SHAP values are mathematically guaranteed to sum to the final prediction and are consistent across features. Alternative importance methods (feature permutation, coefficients) give global rankings only. SHAP gives per-prediction explanations that tell a retention agent exactly what to address on each call.

---

## Limitations and next steps

- **Real-time data:** The current system retrains on static CSV data. A production system would connect to a live database and retrain on a schedule.
- **Calibration:** Predicted probabilities are not calibrated — a score of 0.8 does not mean exactly 80% of those customers churn. Platt scaling or isotonic regression would improve calibration.
- **Monitoring:** There is no data drift detection. If customer behaviour changes, model performance degrades silently. A production system would monitor input feature distributions and trigger retraining alerts.
- **Docker:** The API is not containerised. Adding a `Dockerfile` would make deployment to any cloud provider a single command.
