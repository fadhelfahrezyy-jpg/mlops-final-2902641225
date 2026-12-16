from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Machine Failure Prediction API")
model = joblib.load("model.joblib")

class MachineInput(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

@app.get("/")
def root():
    return {"status": "ok", "message": "Model ready"}

@app.post("/predict")
def predict(data: MachineInput):
    df = pd.DataFrame([data.model_dump()])
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])
    return {
        "machine_failure": pred,
        "failure_probability": prob
    }
