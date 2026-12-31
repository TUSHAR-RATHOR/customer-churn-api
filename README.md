## Live Demo
- **API Base URL:** `https://customer-churn-api-vkp1.onrender.com`
- **Interactive Swagger Docs:** [https://customer-churn-api-vkp1.onrender.com/docs](https://customer-churn-api-vkp1.onrender.com/docs)
- **Health Check:** [https://customer-churn-api-vkp1.onrender.com/health](https://customer-churn-api-vkp1.onrender.com/health)

# Customer Churn Predictor API

A production-style Machine Learning API that predicts whether a telecom customer is likely to churn, built with **Scikit-Learn**, **FastAPI**, and **pytest**.

## Features
- **Leak-free ML Pipeline:** Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and `RandomForestClassifier` bundled into a single `Pipeline` via `ColumnTransformer`.
- **Class Imbalance Handling:** Trained with `class_weight="balanced"` and stratified train/test splitting.
- **Input Validation:** Strict request schema validation using Pydantic.
- **Automated Testing:** Endpoint and validation tests with `pytest`.

## Model Performance
- **Dataset:** IBM Telco Customer Churn (7,032 rows after cleaning missing `TotalCharges`)
- **Features Used:** `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `InternetService`, `PaymentMethod`
- **ROC-AUC:** `0.794`
- **Accuracy:** `0.74`

## Project Structure
```text
customer-churn-api/
├── data/               # telco_churn.csv
├── models/             # Saved churn_model_v1.joblib
├── src/
│   ├── train.py        # Data cleaning, training, evaluation & export
│   └── app.py          # FastAPI server
├── tests/
│   └── test_api.py     # pytest suite
└── requirements.txt