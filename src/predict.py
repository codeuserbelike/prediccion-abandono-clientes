"""Inferencia por lotes (CLI) sobre un archivo CSV de clientes.

Uso:
    python -m src.predict --input data/raw/clientes_banco.csv --output reports/predicciones.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import FEATURES, ID_COLUMN, MODEL_PATH
from src.preprocessing import clean_data


def load_model_artifact(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Carga el diccionario con pipeline entrenado y umbral óptimo."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {model_path}. Ejecuta primero: python -m src.train"
        )
    return joblib.load(model_path)


def assign_risk_segment(probability: float, threshold: float) -> str:
    """Clasifica al cliente en segmento de riesgo para priorizar retención."""
    if probability >= max(0.70, threshold):
        return "Alto"
    if probability >= threshold:
        return "Medio"
    return "Bajo"


def predict_dataframe(
    df: pd.DataFrame,
    artifact: dict[str, Any] | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Genera probabilidades y predicciones binarias para un DataFrame."""
    if artifact is None:
        artifact = load_model_artifact()

    pipeline = artifact["pipeline"]
    thr = float(threshold if threshold is not None else artifact["threshold"])

    cleaned = clean_data(df)
    X = cleaned[FEATURES]
    probas = pipeline.predict_proba(X)[:, 1]
    preds = (probas >= thr).astype(int)

    out = pd.DataFrame(index=df.index)
    if ID_COLUMN in df.columns:
        out[ID_COLUMN] = df[ID_COLUMN]
    out["churn_probability"] = probas.round(4)
    out["churn_prediction"] = preds
    out["risk_segment"] = [assign_risk_segment(float(p), thr) for p in probas]
    return out


def parse_args() -> argparse.Namespace:
    """Lee argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Predice probabilidad de abandono bancario para un CSV de clientes."
    )
    parser.add_argument("--input", required=True, type=Path, help="Ruta al CSV de entrada.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/predicciones.csv"),
        help="Ruta al CSV de salida con predicciones.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Umbral opcional (por defecto usa el umbral óptimo guardado).",
    )
    return parser.parse_args()


def main() -> None:
    """Ejecuta la predicción sobre el CSV de entrada y guarda los resultados."""
    args = parse_args()
    df = pd.read_csv(args.input)
    result = predict_dataframe(df, threshold=args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Predicciones guardadas en {args.output} ({len(result):,} filas)")
    print(f"Clientes marcados con riesgo de abandono: {result['churn_prediction'].sum():,}")


if __name__ == "__main__":
    main()
