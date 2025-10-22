
import joblib, os, json
import numpy as np
import pandas as pd

def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.pkl"))

def input_fn(request_body, request_content_type="application/json"):
    payload = json.loads(request_body)
    return pd.DataFrame(payload["instances"])

def predict_fn(input_data, model):
    proba = model.predict_proba(input_data)[:,1]
    return {"predictions": proba.tolist()}

def output_fn(prediction, accept="application/json"):
    return json.dumps(prediction), accept
