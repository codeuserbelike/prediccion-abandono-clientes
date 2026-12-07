"""API REST mínima con FastAPI para predecir riesgo de abandono de un cliente.

Uso:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import FEATURES, MODEL_PATH
from src.predict import assign_risk_segment, load_model_artifact
from src.preprocessing import clean_data

app = FastAPI(
    title="API de Predicción de Abandono Bancario",
    description="Servicio de scoring individual sobre datos sintéticos de clientes.",
    version="1.0.0",
)


class CustomerFeatures(BaseModel):
    """Variables de entrada de un cliente para estimar su probabilidad de abandono."""

    age: float = Field(..., ge=0, le=120, examples=[28])
    city: str | None = Field("Bogotá", examples=["Bogotá"])
    tenure_months: int = Field(..., ge=0, examples=[14])
    num_products: int = Field(..., ge=1, le=10, examples=[1])
    balance: float = Field(..., ge=0, examples=[450000.0])
    monthly_income: float | None = Field(None, ge=0, examples=[2800000.0])
    has_credit_card: int = Field(..., ge=0, le=1, examples=[0])
    credit_card_tx_month: int = Field(..., ge=0, examples=[0])
    digital_usage_days: float | None = Field(None, ge=0, le=31, examples=[4.0])
    is_active_member: int = Field(..., ge=0, le=1, examples=[0])
    transactions_3m: int = Field(..., ge=0, examples=[12])
    complaints_12m: int = Field(..., ge=0, examples=[2])


class PredictionResponse(BaseModel):
    """Respuesta del endpoint de predicción."""

    churn_probability: float
    churn_prediction: int
    threshold_used: float
    risk_segment: str
    model_name: str


@lru_cache(maxsize=1)
def get_artifact() -> dict[str, Any]:
    """Carga y cachea el modelo entrenado en memoria."""
    return load_model_artifact(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, Any]:
    """Verifica que el servicio y el modelo estén disponibles."""
    artifact = get_artifact()
    return {
        "status": "ok",
        "model_name": artifact["model_name"],
        "threshold": artifact["threshold"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """Calcula la probabilidad de abandono para un cliente individual."""
    artifact = get_artifact()
    pipeline = artifact["pipeline"]
    threshold = float(artifact["threshold"])

    row_df = pd.DataFrame([customer.model_dump()])
    cleaned = clean_data(row_df)
    proba = float(pipeline.predict_proba(cleaned[FEATURES])[:, 1][0])
    pred = int(proba >= threshold)

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_prediction=pred,
        threshold_used=threshold,
        risk_segment=assign_risk_segment(proba, threshold),
        model_name=str(artifact["model_name"]),
    )
