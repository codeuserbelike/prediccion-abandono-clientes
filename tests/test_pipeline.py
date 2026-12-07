"""Pruebas unitarias e de integración para datos, pipeline, CLI y API."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from api.main import CustomerFeatures, app, health, predict
from src.config import FEATURES, ID_COLUMN, MODEL_PATH, TARGET
from src.generate_data import generate_customers
from src.predict import predict_dataframe
from src.preprocessing import build_pipeline, clean_data, split_features_target


def test_generated_data_schema_and_reproducibility() -> None:
    """El generador debe producir el esquema esperado de forma reproducible."""
    df1 = generate_customers(n=200, seed=42)
    df2 = generate_customers(n=200, seed=42)

    expected_cols = {ID_COLUMN, *FEATURES, TARGET}
    assert set(df1.columns) == expected_cols
    assert len(df1) == 200
    assert set(df1[TARGET].unique()).issubset({0, 1})
    pd.testing.assert_frame_equal(df1, df2)


def test_clean_data_marks_invalid_values() -> None:
    """Edades imposibles y montos negativos deben convertirse en NaN."""
    df = generate_customers(n=20, seed=7)
    df.loc[0, "age"] = 150
    df.loc[1, "age"] = 5
    df.loc[2, "balance"] = -1000.0
    df.loc[3, "monthly_income"] = -500.0

    cleaned = clean_data(df)
    assert np.isnan(cleaned.loc[0, "age"])
    assert np.isnan(cleaned.loc[1, "age"])
    assert np.isnan(cleaned.loc[2, "balance"])
    assert np.isnan(cleaned.loc[3, "monthly_income"])


def test_pipeline_fits_and_predicts() -> None:
    """El pipeline debe manejar faltantes/categóricas y predecir probabilidades válidas."""
    df = clean_data(generate_customers(n=300, seed=123))
    X, y = split_features_target(df)

    pipe = build_pipeline(LogisticRegression(max_iter=500, class_weight="balanced"))
    pipe.fit(X, y)
    probas = pipe.predict_proba(X.iloc[:15])

    assert probas.shape == (15, 2)
    assert np.all((probas >= 0.0) & (probas <= 1.0))


def test_predict_dataframe_with_saved_model() -> None:
    """La función de inferencia debe cargar el modelo guardado y puntuar un lote."""
    assert MODEL_PATH.exists(), "Debe existir models/churn_model.joblib tras entrenar."
    sample = generate_customers(n=10, seed=99).drop(columns=[TARGET])
    preds = predict_dataframe(sample)

    assert list(preds.columns) == [
        ID_COLUMN,
        "churn_probability",
        "churn_prediction",
        "risk_segment",
    ]
    assert len(preds) == 10
    assert preds["churn_probability"].between(0.0, 1.0).all()
    assert set(preds["churn_prediction"].unique()).issubset({0, 1})


def test_api_health_and_predict() -> None:
    """Los endpoints /health y /predict deben estar registrados y devolver probabilidad válida."""
    routes = {route.path for route in app.routes}
    assert "/health" in routes
    assert "/predict" in routes

    health_body = health()
    assert health_body["status"] == "ok"

    payload = CustomerFeatures(
        age=27,
        city="Bogotá",
        tenure_months=8,
        num_products=1,
        balance=0.0,
        monthly_income=2200000.0,
        has_credit_card=0,
        credit_card_tx_month=0,
        digital_usage_days=3.0,
        is_active_member=0,
        transactions_3m=9,
        complaints_12m=3,
    )
    body = predict(payload)
    assert 0.0 <= body.churn_probability <= 1.0
    assert body.churn_prediction in (0, 1)
    assert body.risk_segment in ("Alto", "Medio", "Bajo")
