"""FastAPI service exposing the trained model."""
from contextlib import asynccontextmanager

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACT = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ARTIFACT.update(joblib.load("model.joblib"))  # load once at startup
    yield
    ARTIFACT.clear()


app = FastAPI(title="Iris classifier API", version="1.0.0", lifespan=lifespan)


class Features(BaseModel):
    sepal_length: float = Field(..., gt=0, examples=[5.1])
    sepal_width: float = Field(..., gt=0, examples=[3.5])
    petal_length: float = Field(..., gt=0, examples=[1.4])
    petal_width: float = Field(..., gt=0, examples=[0.2])


class Prediction(BaseModel):
    label: str
    probabilities: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in ARTIFACT}


@app.post("/predict", response_model=Prediction)
def predict(features: Features):
    model = ARTIFACT.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    x = np.array([[features.sepal_length, features.sepal_width, features.petal_length, features.petal_width]])
    probs = model.predict_proba(x)[0]
    classes = ARTIFACT["classes"]
    return Prediction(
        label=classes[int(probs.argmax())],
        probabilities={c: round(float(p), 4) for c, p in zip(classes, probs)},
    )


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(items: list[Features]):
    return [predict(item) for item in items]
