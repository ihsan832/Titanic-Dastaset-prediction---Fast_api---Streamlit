from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

# ===============================
# Load trained model (search common locations)
# ===============================
candidate_paths = [
    Path("titanic_model.pkl"),
    Path(__file__).resolve().parent / "titanic_model.pkl",
    Path(__file__).resolve().parent.parent / "titanic_model.pkl",
    Path.cwd() / "titanic_model.pkl",
]
model = None
for p in candidate_paths:
    if p.exists():
        model = joblib.load(p)
        print(f"Loaded model from {p}")
        break
if model is None:
    raise FileNotFoundError(
        "Could not find titanic_model.pkl. Checked: " + ", ".join(str(p) for p in candidate_paths)
    )

# ===============================
# Create FastAPI app
# ===============================
app = FastAPI(title="Titanic Survival Prediction API")


# ===============================
# Define Input Schema
# ===============================
class Passenger(BaseModel):
    Pclass: int
    Sex: str
    Age: float
    SibSp: int
    Parch: int
    Fare: float
    Embarked: str


# ===============================
# Root Endpoint
# ===============================
@app.get("/")
def home():
    return {"message": "Titanic Survival Prediction API is running"}


# ===============================
# Prediction Endpoint
# ===============================
@app.post("/predict")
def predict(passenger: Passenger):

    try:
        # Convert input to DataFrame
        input_data = pd.DataFrame([passenger.dict()])

        # Make prediction (class label)
        raw_pred = model.predict(input_data)[0]
        try:
            prediction = int(raw_pred)
        except Exception:
            # fall back to casting via float then int
            prediction = int(float(raw_pred))

        # Safely compute probability for the positive class (1)
        proba_row = model.predict_proba(input_data)[0]

        # Try to find the index of class '1' on the fitted estimator.
        classes = None
        try:
            # If model is a Pipeline, the classifier is typically the last step
            if hasattr(model, "named_steps") and "classifier" in model.named_steps:
                classes = getattr(model.named_steps["classifier"], "classes_")
            else:
                classes = getattr(model, "classes_")
        except Exception:
            classes = None

        if classes is not None and 1 in list(classes):
            pos_idx = int(list(classes).index(1))
            probability = float(proba_row[pos_idx])
        else:
            # fallback: use the last column of predict_proba
            probability = float(proba_row[-1])

        result = "Survived" if prediction == 1 else "Did Not Survive"

        return {
            "prediction": prediction,
            "result": result,
            "survival_probability": round(float(probability), 3),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")