import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# 1. Initialize FastAPI app
app = FastAPI(
    title="Customer Churn Predictor API",
    description="Predicts whether a telecom customer is likely to churn.",
    version="1.0.0",
)

# 2. Load the saved pipeline ONCE when the server starts
MODEL_PATH = "models/churn_model_v1.joblib"
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    model = None


# 3. Define the exact input schema using Pydantic
class CustomerFeatures(BaseModel):
    tenure: int = Field(..., ge=0, description="Months the customer has stayed")
    MonthlyCharges: float = Field(..., ge=0, description="Monthly bill amount")
    TotalCharges: float = Field(..., ge=0, description="Total amount charged")
    Contract: str = Field(..., examples=["Month-to-month", "One year", "Two year"])
    InternetService: str = Field(..., examples=["DSL", "Fiber optic", "No"])
    PaymentMethod: str = Field(
        ...,
        examples=[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )


# 4. Health check endpoint (useful for deployment & testing)
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


# 5. Prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded on server.")

    # Convert incoming Pydantic object -> 1-row DataFrame matching training columns
    input_df = pd.DataFrame([customer.model_dump()])

    prediction = int(model.predict(input_df)[0])
    churn_prob = float(model.predict_proba(input_df)[0][1])

    return {
        "churn_prediction": prediction,
        "churn_label": "Yes" if prediction == 1 else "No",
        "churn_probability": round(churn_prob, 4),
    }