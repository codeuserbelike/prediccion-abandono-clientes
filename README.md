# Predicción de Abandono de Clientes Bancarios (Churn)

[![CI](https://github.com/codeuserbelike/prediccion-abandono-clientes/actions/workflows/ci.yml/badge.svg)](https://github.com/codeuserbelike/prediccion-abandono-clientes/actions/workflows/ci.yml)

Proyecto de ciencia de datos de extremo a extremo para predecir el riesgo de abandono (*churn*) en una cartera bancaria y priorizar campañas de retención según su retorno económico esperado, estructurado bajo la metodología **CRISP-DM**.

> **Aviso sobre los datos:** Todos los datos de este repositorio son **100 % sintéticos y ficticios**, generados de forma reproducible mediante una función logística latente con ruido y anomalías simuladas ([`src/generate_data.py`](src/generate_data.py)). No provienen de ninguna entidad financiera real ni utilizan información confidencial.

---

## 1. Problema de Negocio

En banca minorista, retener a un cliente activo es considerablemente más rentable que adquirir uno nuevo. Sin embargo, contactar a toda la base de clientes con ofertas de retención es costoso e ineficiente.

Este proyecto responde dos preguntas clave:
1. **¿Qué clientes tienen mayor probabilidad de cancelar sus productos?**
2. **¿A partir de qué umbral de probabilidad conviene contactarlos** para maximizar el beneficio neto de la campaña?

### Supuestos económicos ilustrativos (COP)
Definidos de forma centralizada en [`src/config.py`](src/config.py):
- **Costo de campaña por cliente contactado:** \$50.000 COP
- **Valor retenido si el cliente iba a abandonar:** \$1.200.000 COP
- **Tasa de éxito de retención:** 30 %

---

## 2. Metodología (CRISP-DM)

1. **Comprensión del negocio:** Definición del objetivo de retención y la función de beneficio neto esperado.
2. **Comprensión de los datos:** Generación reproducible de 15.000 clientes ficticios con variables demográficas, transaccionales, digitales y de servicio (PQRS), más valores faltantes y atípicos simulados. Análisis exploratorio en [`notebooks/01_eda_y_modelado.ipynb`](notebooks/01_eda_y_modelado.ipynb).
3. **Preparación de los datos:** Limpieza determinística (`clean_data`) separada del `ColumnTransformer` dentro de un `Pipeline` (imputación, `log1p` en montos, estandarización y *one-hot encoding*) para evitar fuga de información ([`src/preprocessing.py`](src/preprocessing.py)).
4. **Modelado:** Comparación mediante validación cruzada estratificada (5 *folds*) de tres modelos con `class_weight="balanced"`: Regresión Logística (línea base), Random Forest y HistGradientBoosting ([`src/train.py`](src/train.py)).
5. **Evaluación:** Métricas apropiadas para desbalance de clases (tasa de abandono de 12,95 %): **ROC-AUC**, **PR-AUC**, *Precision*, *Recall*, *F1*, matriz de confusión, importancia por permutación y optimización del umbral de decisión con predicciones *out-of-fold* en entrenamiento.
6. **Despliegue:** Script CLI para puntuación por lotes ([`src/predict.py`](src/predict.py)) y API REST mínima con FastAPI ([`api/main.py`](api/main.py)).

---

## 3. Resultados Principales

### Comparación de modelos (Validación Cruzada 5-fold y Test)

| Modelo | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 (umbral 0.50) |
|---|---:|---:|---:|---:|---:|
| **LogisticRegression** *(seleccionado)* | **0.7274** | **0.2968** | **0.6998** | **0.2570** | **0.3295** |
| RandomForest | 0.7145 | 0.2767 | 0.6798 | 0.2391 | 0.3028 |
| HistGradientBoosting | 0.7011 | 0.2745 | 0.6864 | 0.2398 | 0.3185 |

> **Observación técnica:** En este problema, la Regresión Logística supera a los ensambles de árboles tanto en CV como en prueba (PR-AUC de **0.2570** frente a una línea base aleatoria de **0.1295**), confirmando que un modelo lineal bien regularizado y preprocesado generaliza mejor cuando la señal subyacente es mayormente aditiva.

### Evaluación con umbral de negocio (`0.52`)
- **Precision:** `0.2214` | **Recall:** `0.6134` | **F1:** `0.3254`
- **Clientes contactados en test:** `35.8 %` (1.075 de 3.000)
- **Beneficio neto estimado en test:** **\$31.930.000 COP** (~10.643 COP por cliente de la cartera)

---

## 4. Visualizaciones

### Distribución de abandono y principales impulsores (EDA)
![Distribución de abandono](reports/figures/01_churn_distribution.png)
![Principales factores de abandono](reports/figures/02_eda_key_drivers.png)

### Curvas ROC y Precision-Recall
![Curvas ROC y PR](reports/figures/03_roc_pr_curves.png)

### Umbral de negocio, matriz de confusión e importancia de variables
![Beneficio neto y matriz de confusión](reports/figures/04_confusion_matrix_threshold.png)
![Importancia por permutación](reports/figures/05_feature_importance.png)

---

## 5. Recomendaciones de Negocio

1. **Priorizar clientes con quejas recientes (PQRS):** Los clientes con 2 o más quejas en los últimos 12 meses muestran una tasa de abandono drásticamente superior; activar flujos de resolución prioritaria y contacto proactivo.
2. **Reactivar clientes digitales inactivos:** `is_active_member` y `digital_usage_days` están entre las variables más influyentes. Campañas de adopción de la app móvil reducen el riesgo de fuga.
3. **Profundización de portafolio (cross-selling):** Clientes con un solo producto (`num_products = 1`) abandonan más que quienes tienen 2 o más productos vinculados.
4. **Segmentación por riesgo en la operación:** Usar la salida de `predict.py` o `/predict` (`Alto`, `Medio`, `Bajo`) para asignar incentivos diferenciados según el riesgo estimado.

---

## 6. Cómo Ejecutar el Proyecto

```powershell
# 1. Activar entorno virtual e instalar dependencias
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Generar datos sintéticos (15.000 clientes)
python -m src.generate_data

# 3. Entrenar modelos, optimizar umbral y generar figuras/métricas
python -m src.train

# 4. Inferencia por lotes sobre un CSV
python -m src.predict --input data/raw/clientes_banco.csv --output reports/predicciones.csv

# 5. Levantar API REST local (FastAPI)
uvicorn api.main:app --reload

# 6. Ejecutar pruebas automatizadas
pytest -v
```

---

## 7. Estructura del Proyecto

```text
prediccion-abandono-clientes/
├── api/
│   └── main.py                  # API REST con FastAPI (GET /health, POST /predict)
├── data/
│   └── raw/                     # Dataset sintético generado localmente
├── models/                      # Modelo entrenado serializado (churn_model.joblib)
├── notebooks/
│   └── 01_eda_y_modelado.ipynb  # Notebook CRISP-DM ejecutado con salidas
├── reports/
│   ├── figures/                 # Gráficos PNG del análisis y evaluación
│   └── metrics.json             # Métricas reproducibles de CV, test e importancia
├── src/
│   ├── config.py                # Rutas, columnas y supuestos de negocio
│   ├── generate_data.py         # Generador reproducible de datos sintéticos
│   ├── preprocessing.py         # Limpieza determinística y ColumnTransformer
│   ├── train.py                 # Entrenamiento, CV, umbral de negocio y gráficos
│   └── predict.py               # Inferencia CLI por lotes
├── tests/
│   └── test_pipeline.py         # Pruebas unitarias y de integración (pytest)
├── GUIA_APRENDIZAJE.md          # Guía de estudio y preparación de entrevista
├── README.md
└── requirements.txt
```

---

## 8. Limitaciones y Próximos Pasos

- **Datos sintéticos:** Aunque simulan relaciones plausibles, las tasas y coeficientes son ilustrativos y no sustituyen la calibración sobre datos históricos reales.
- **Validación temporal:** En producción, la partición debe respetar el orden temporal (*out-of-time validation*) para evitar fugas por estacionalidad.
- **Próximos pasos:** Incorporar calibración de probabilidades (`CalibratedClassifierCV`), monitoreo de *data drift* en las variables de entrada y seguimiento A/B del impacto real de las campañas de retención.

