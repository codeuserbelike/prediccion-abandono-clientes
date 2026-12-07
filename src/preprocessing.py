"""Limpieza y preprocesamiento de datos.

Separamos dos tipos de transformaciones:

1. `clean_data`: reglas de negocio FIJAS (por ejemplo, "una edad de 150 años es
   imposible"). No aprenden nada de los datos, así que pueden aplicarse antes
   de dividir en train/test sin riesgo de fuga de información (leakage).
2. `build_preprocessor`: transformaciones que SÍ aprenden de los datos
   (medianas para imputar, media/desviación para escalar, categorías para
   one-hot). Van dentro de un `Pipeline` para que solo se ajusten con los
   datos de entrenamiento.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    MONETARY_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)

VALID_AGE_RANGE = (18, 100)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica reglas de calidad de datos que no dependen de estadísticas.

    - Edades fuera de [18, 100] se marcan como faltantes (luego se imputan).
    - Saldos o ingresos negativos se marcan como faltantes.
    """
    df = df.copy()
    low, high = VALID_AGE_RANGE
    df["age"] = df["age"].astype(float)
    df.loc[~df["age"].between(low, high), "age"] = np.nan
    for col in MONETARY_FEATURES:
        df.loc[df[col] < 0, col] = np.nan
    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa la matriz de variables X y el objetivo y."""
    return df[FEATURES], df[TARGET]


def build_preprocessor() -> ColumnTransformer:
    """Construye el ColumnTransformer que prepara cada tipo de columna.

    - Numéricas: imputación por mediana + estandarización.
    - Monetarias: imputación por mediana + log1p (reduce asimetría y el efecto
      de los atípicos) + estandarización.
    - Binarias: imputación por la moda (se dejan como 0/1).
    - Categóricas: imputación con "Desconocida" + one-hot encoding.
    """
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    monetary = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    binary = SimpleImputer(strategy="most_frequent")
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Desconocida")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("money", monetary, MONETARY_FEATURES),
            ("bin", binary, BINARY_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(model) -> Pipeline:
    """Une preprocesamiento + modelo en un solo objeto entrenable."""
    return Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
