"""Configuración central del proyecto: rutas, columnas y supuestos de negocio.

Tener todo en un solo lugar evita "números mágicos" repartidos por el código
y facilita cambiar un supuesto (por ejemplo, el costo de la campaña) sin
tocar la lógica.
"""

from pathlib import Path

# --- Rutas ---------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "clientes_banco.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# --- Reproducibilidad ----------------------------------------------------
RANDOM_STATE = 42
N_CUSTOMERS = 15_000
TEST_SIZE = 0.2
CV_FOLDS = 5

# --- Columnas ------------------------------------------------------------
ID_COLUMN = "customer_id"
TARGET = "churn"

NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "num_products",
    "digital_usage_days",
    "complaints_12m",
    "credit_card_tx_month",
    "transactions_3m",
]
# Variables monetarias muy asimétricas: se les aplica log1p antes de escalar.
MONETARY_FEATURES = ["balance", "monthly_income"]
BINARY_FEATURES = ["has_credit_card", "is_active_member"]
CATEGORICAL_FEATURES = ["city"]

FEATURES = NUMERIC_FEATURES + MONETARY_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

CITIES = [
    "Bogotá",
    "Medellín",
    "Cali",
    "Barranquilla",
    "Cartagena",
    "Bucaramanga",
    "Pereira",
    "Santa Marta",
]

# --- Supuestos de negocio (COP) ------------------------------------------
# Son supuestos ilustrativos, no cifras reales de ningún banco.
CAMPAIGN_COST = 50_000          # costo de contactar a un cliente (llamada + beneficio)
CUSTOMER_VALUE = 1_200_000      # margen que se pierde si el cliente abandona
RETENTION_SUCCESS_RATE = 0.30   # probabilidad de retener a un cliente contactado que iba a irse
