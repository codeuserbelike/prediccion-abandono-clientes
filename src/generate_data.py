"""Generador reproducible de un dataset SINTÉTICO de clientes bancarios.

IMPORTANTE: todos los datos son ficticios. No provienen de ningún banco real.

La probabilidad de abandono (churn) se construye con una función logística
latente sobre las características del cliente más ruido aleatorio:

    z = b0
        + 0.45 * complaints_12m              (más quejas/PQRS -> más abandono)
        - 0.005 * tenure_months              (más antigüedad -> menos abandono)
        - 0.35 * (num_products - 1)          (más productos -> más vínculo)
        - 0.06 * digital_usage_days          (uso de la app -> más vínculo)
        - 0.90 * is_active_member
        - 0.010 * transactions_3m
        + 0.55 * [age < 30]                  (jóvenes migran más a neobancos)
        + 0.50 * [balance == 0]              (cuenta sin saldo)
        - 0.25 * has_credit_card
        + efecto_ciudad                      (más competencia en ciudades grandes)
        + ruido ~ Normal(0, 0.6)

    P(churn) = 1 / (1 + exp(-z))

Además se inyectan problemas de calidad típicos (valores faltantes, edades
imposibles y saldos atípicos) para practicar la limpieza de datos.

Uso:
    python -m src.generate_data
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CITIES, N_CUSTOMERS, RANDOM_STATE, RAW_DATA_PATH

# Pesos de población aproximados (ficticios) para las ciudades.
CITY_WEIGHTS = [0.30, 0.18, 0.13, 0.11, 0.08, 0.08, 0.06, 0.06]
# Efecto de la ciudad en el logit: más competencia bancaria en ciudades grandes.
CITY_EFFECT = {
    "Bogotá": 0.20,
    "Medellín": 0.15,
    "Cali": 0.05,
    "Barranquilla": 0.0,
    "Cartagena": 0.0,
    "Bucaramanga": -0.10,
    "Pereira": -0.10,
    "Santa Marta": 0.0,
}
INTERCEPT = -0.30


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Función logística: convierte un puntaje real en probabilidad (0, 1)."""
    return 1.0 / (1.0 + np.exp(-z))


def _generate_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Genera las características 'limpias' de cada cliente."""
    age = np.clip(rng.normal(40, 13, n), 18, 85).round().astype(int)
    tenure_months = np.clip(rng.gamma(2.0, 30.0, n), 0, 300).round().astype(int)
    num_products = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.35, 0.35, 0.18, 0.08, 0.04])

    # Ingreso mensual (COP): log-normal centrada cerca de 2,5 millones.
    monthly_income = np.round(rng.lognormal(mean=np.log(2_500_000), sigma=0.6, size=n), -3)

    # Saldo: ~12 % de cuentas en cero; el resto proporcional al ingreso.
    balance = monthly_income * rng.lognormal(mean=0.3, sigma=0.9, size=n)
    balance = np.where(rng.random(n) < 0.12, 0.0, np.round(balance, -3))

    has_credit_card = (rng.random(n) < 0.55).astype(int)
    credit_card_tx_month = np.where(has_credit_card == 1, rng.poisson(8, n), 0)

    # Los jóvenes usan más la app.
    digital_usage_days = np.clip(rng.normal(14 - 0.12 * (age - 40), 7, n), 0, 30).round().astype(int)
    is_active_member = (rng.random(n) < 0.6).astype(int)
    transactions_3m = rng.poisson(20 + 15 * is_active_member + 3 * num_products)
    complaints_12m = rng.poisson(0.6, n)

    city = rng.choice(CITIES, size=n, p=CITY_WEIGHTS)

    return pd.DataFrame(
        {
            "customer_id": [f"C{i:06d}" for i in range(1, n + 1)],
            "age": age,
            "city": city,
            "tenure_months": tenure_months,
            "num_products": num_products,
            "balance": balance,
            "monthly_income": monthly_income,
            "has_credit_card": has_credit_card,
            "credit_card_tx_month": credit_card_tx_month,
            "digital_usage_days": digital_usage_days,
            "is_active_member": is_active_member,
            "transactions_3m": transactions_3m,
            "complaints_12m": complaints_12m,
        }
    )


def _churn_probability(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Calcula la probabilidad latente de abandono (ver docstring del módulo)."""
    z = (
        INTERCEPT
        + 0.45 * df["complaints_12m"]
        - 0.005 * df["tenure_months"]
        - 0.35 * (df["num_products"] - 1)
        - 0.06 * df["digital_usage_days"]
        - 0.90 * df["is_active_member"]
        - 0.010 * df["transactions_3m"]
        + 0.55 * (df["age"] < 30)
        + 0.50 * (df["balance"] == 0)
        - 0.25 * df["has_credit_card"]
        + df["city"].map(CITY_EFFECT)
        + rng.normal(0, 0.6, len(df))
    )
    return _sigmoid(z.to_numpy(dtype=float))


def _inject_quality_issues(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Agrega faltantes y atípicos para simular datos reales 'sucios'."""
    df = df.copy()
    n = len(df)
    # Valores faltantes.
    df.loc[rng.random(n) < 0.05, "monthly_income"] = np.nan
    df.loc[rng.random(n) < 0.03, "digital_usage_days"] = np.nan
    df.loc[rng.random(n) < 0.01, "city"] = np.nan
    # Edades imposibles (errores de digitación).
    bad_age = rng.random(n) < 0.003
    df.loc[bad_age, "age"] = rng.choice([0, 5, 150, 199], size=bad_age.sum())
    # Saldos atípicos extremos (clientes muy grandes o errores de carga).
    outlier = rng.random(n) < 0.005
    df.loc[outlier, "balance"] = df.loc[outlier, "balance"] * 30 + 50_000_000
    return df


def generate_customers(n: int = N_CUSTOMERS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Devuelve un DataFrame con `n` clientes sintéticos y la columna `churn`."""
    rng = np.random.default_rng(seed)
    df = _generate_features(n, rng)
    probability = _churn_probability(df, rng)
    df["churn"] = (rng.random(n) < probability).astype(int)
    return _inject_quality_issues(df, rng)


def main() -> None:
    """Genera el CSV en data/raw/."""
    df = generate_customers()
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Dataset guardado en {RAW_DATA_PATH} ({len(df):,} filas)")
    print(f"Tasa de abandono: {df['churn'].mean():.1%}")


if __name__ == "__main__":
    main()
