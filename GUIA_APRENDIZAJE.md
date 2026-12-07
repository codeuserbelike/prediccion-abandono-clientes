# Guía de Aprendizaje y Preparación de Entrevista

Esta guía está diseñada para que domines cada decisión técnica y de negocio del proyecto **Predicción de Abandono de Clientes (`prediccion-abandono-clientes`)**, conectando el código en Python/scikit-learn con lo que ya conoces de **Orange Data Mining**, **SQL** y **CRISP-DM**.

---

## 1. Mapa rápido de archivos

- **`src/config.py`**: Centraliza rutas, listas de variables (`NUMERIC_FEATURES`, `MONETARY_FEATURES`, `BINARY_FEATURES`, `CATEGORICAL_FEATURES`), semilla (`RANDOM_STATE = 42`) y supuestos de negocio (`CAMPAIGN_COST = 50.000`, `CUSTOMER_VALUE = 1.200.000`, `RETENTION_SUCCESS_RATE = 0.30`).
- **`src/generate_data.py`**: Crea 15.000 clientes **100 % sintéticos** con una función logística latente + ruido e inyecta faltantes, edades imposibles (`0`, `5`, `150`, `199`) y saldos extremos para simular datos reales sucios.
- **`src/preprocessing.py`**:
  - `clean_data`: reglas fijas que no aprenden estadísticas de los datos (edades fuera de `[18, 100]` y montos negativos pasan a `NaN`).
  - `build_preprocessor`: `ColumnTransformer` que imputa medianas/modas, aplica `log1p` a `balance` y `monthly_income`, estandariza con `StandardScaler` y codifica `city` con `OneHotEncoder`.
- **`src/train.py`**: Divide en `train/test` (80/20 estratificado), ejecuta validación cruzada estratificada (5 *folds*) comparando 3 modelos, busca el umbral de negocio óptimo usando predicciones *out-of-fold* en `train`, evalúa en `test`, calcula importancia por permutación y guarda modelo (`models/churn_model.joblib`), métricas (`reports/metrics.json`) y gráficos (`reports/figures/`).
- **`src/predict.py`**: Script CLI para puntuar un CSV nuevo y clasificar a cada cliente en riesgo `Alto`, `Medio` o `Bajo`.
- **`api/main.py`**: API REST mínima en **FastAPI** (`GET /health`, `POST /predict`) que carga el `Pipeline` completo y devuelve probabilidad, predicción binaria y segmento de riesgo.
- **`notebooks/01_eda_y_modelado.ipynb`**: Recorrido interactivo en español siguiendo CRISP-DM, ya ejecutado con todas las salidas guardadas.
- **`tests/test_pipeline.py`**: Pruebas automáticas con `pytest` para validar esquema de datos, limpieza, ajuste del pipeline, inferencia por lotes y respuesta de la API.

---

## 2. Conceptos clave de Machine Learning aplicados

1. **Train / Test Split y Estratificación (`stratify=y`)**:
   Como solo el **12,95 %** de los clientes abandona, una partición aleatoria pura podría dejar proporciones distintas en entrenamiento y prueba. Con `stratify=y` garantizamos ~12,95 % de abandono tanto en los 12.000 clientes de `train` como en los 3.000 de `test`.
2. **Fuga de información (*Data Leakage*)**:
   Si calculamos la mediana para imputar o la media/desviación de `StandardScaler` sobre todo el dataset antes de dividir, el conjunto de prueba "contamina" al entrenamiento. Por eso solo `clean_data` (reglas fijas) se ejecuta antes del *split*; todo lo que aprende parámetros va dentro del `Pipeline` (`fit` solo en `train`).
3. **Validación Cruzada Estratificada (5-fold CV)**:
   En lugar de confiar en una sola partición, dividimos `train` en 5 bloques estratificados, entrenamos en 4 y validamos en 1, rotando 5 veces. Así medimos tanto el promedio como la estabilidad (`std`) de cada modelo.
4. **Desbalance de clases (`class_weight="balanced"`) y ROC-AUC vs. PR-AUC**:
   Con 87 % de clientes que permanecen, un modelo trivial que prediga siempre `0` tendría **87 % de *accuracy***, pero sería inútil para retención. Por eso evitamos *accuracy* y usamos:
   - **ROC-AUC**: mide qué tan bien ordena el modelo a los que abandonan por encima de los que permanecen.
   - **PR-AUC (*Average Precision*)**: se enfoca en la clase minoritaria (`churn = 1`). Nuestra línea base aleatoria es `0.1295` (la tasa de abandono); el modelo seleccionado alcanza `0.2570` en test (casi el doble).
5. **Ajuste de umbral guiado por negocio**:
   El umbral por defecto `0.50` asume que un falso positivo cuesta lo mismo que un falso negativo. En retención bancaria no es así: contactar a alguien que no se iba cuesta **\$50.000 COP**, mientras que retener a quien sí se iba ahorra en promedio `0.30 * 1.200.000 - 50.000 = 310.000 COP`. Usando predicciones *out-of-fold* sobre `train` (sin tocar `test`), encontramos el umbral óptimo **`0.52`**, que logra un beneficio neto de **\$31.930.000 COP** sobre los 3.000 clientes de prueba.
6. **Importancia por permutación (*Permutation Importance*)**:
   Mide cuánto cae el `ROC-AUC` en `test` cuando desordenamos aleatoriamente los valores de una columna. Al aplicarse sobre el `Pipeline` completo, evalúa cada variable original directamente: las más importantes fueron `is_active_member` (`0.0474`), `complaints_12m` (`0.0345`), `num_products` (`0.0334`) y `digital_usage_days` (`0.0284`).
7. **Sobreajuste (*Overfitting*) vs. Generalización**:
   Aunque `RandomForest` y `HistGradientBoosting` son modelos más flexibles, **Regresión Logística** ganó en CV (`PR-AUC 0.2968` vs `0.2767` y `0.2745`) y en `test` (`ROC-AUC 0.6998` vs `0.6798` y `0.6864`). Cuando la relación subyacente es mayormente aditiva y hay ruido, un modelo más complejo puede sobreajustar el ruido de entrenamiento.

---

## 3. Equivalencia con Orange Data Mining

Si ya trabajaste flujos en **Orange**, este proyecto hace exactamente lo mismo pero de forma reproducible y desplegable en producción:

| Paso en Orange Data Mining | Equivalente en este proyecto |
|---|---|
| Widget **File** / **CSV File Import** | `pd.read_csv(RAW_DATA_PATH)` en `src/train.py` |
| **Data Table** / **Feature Statistics** | EDA en `notebooks/01_eda_y_modelado.ipynb` |
| **Preprocess** (Impute, Normalize, Continuize) | `ColumnTransformer` en `src/preprocessing.py` |
| **Data Sampler** (80/20 Stratified) | `train_test_split(..., stratify=y)` |
| **Logistic Regression** / **Random Forest** / **Gradient Boosting** | `get_candidate_models()` en `src/train.py` |
| **Test and Score** (Cross-validation 5-fold) | `cross_validate(..., cv=StratifiedKFold(5))` |
| **ROC Analysis** y **Confusion Matrix** | `plot_roc_pr_curves` y `plot_threshold_and_cm` |
| **Feature Importance** | `permutation_importance` |
| **Predictions** (sobre datos nuevos) | `src/predict.py` (CSV) y `api/main.py` (FastAPI) |

---

## 4. Preguntas probables de entrevista (y cómo responderlas)

1. **¿Por qué elegiste este problema y cómo lo estructuraste?**
   > "Elegí predicción de abandono bancario porque conecta modelado estadístico con decisiones de negocio medibles. Lo estructuré con CRISP-DM: partí de la función de beneficio neto de una campaña de retención, exploré y limpié los datos, encapsulé el preprocesamiento en un `Pipeline`, comparé tres modelos con validación cruzada estratificada y lo desplegué con FastAPI y CLI."

2. **¿Por qué no usaste *accuracy* como métrica principal?**
   > "Porque la tasa de abandono es del 12,95 %. Un modelo que prediga siempre 'no abandona' tendría 87 % de *accuracy* y 0 % de utilidad. Usé ROC-AUC y especialmente PR-AUC (donde subimos de 0,1295 de línea base a 0,2570 en test), además de Precision, Recall y beneficio neto en pesos."

3. **¿Cómo evitaste el *data leakage* (fuga de información)?**
   > "Separé la limpieza determinística (`clean_data`, como marcar edades > 100 como `NaN`) de las transformaciones que aprenden parámetros (imputación por mediana, `StandardScaler`, `OneHotEncoder`). Esas últimas van dentro de un `ColumnTransformer` en un `Pipeline` que solo hace `fit` sobre `train`. Incluso el umbral óptimo (0,52) lo busqué con predicciones *out-of-fold* de `train`, sin mirar `test`."

4. **¿Por qué ganó la Regresión Logística frente a Random Forest y HistGradientBoosting?**
   > "La Regresión Logística obtuvo mejor PR-AUC en validación cruzada (0,2968 vs. 0,2767 y 0,2745) y mejor ROC-AUC en test (0,6998). Esto ocurre porque la relación entre las variables y el abandono es principalmente aditiva con ruido; los árboles pueden capturar interacciones innecesarias y perder capacidad de generalización. Además, la regresión logística es más rápida y fácil de explicar a negocio."

5. **¿Cómo decides a qué clientes contactar con la campaña de retención?**
   > "No uso el umbral fijo de 0,50 por defecto. Traduje la matriz de confusión a pesos colombianos: cada contacto cuesta \$50.000 COP y retener a un cliente que iba a irse genera un valor neto esperado de \$310.000 COP (30 % de \$1.200.000 menos el costo). Maximizando esa función en *out-of-fold* obtuve el umbral 0,52, que genera \$31,93 millones COP netos en el conjunto de prueba."

6. **¿Por qué aplicaste `log1p` a `balance` y `monthly_income`?**
   > "Porque las variables monetarias tienen fuerte asimetría positiva y saldos atípicos muy altos. Aplicar `log1p` comprime la cola derecha (y maneja sin error el saldo 0, ya que `log(1 + 0) = 0`) antes de estandarizar, ayudando especialmente a la Regresión Logística."

7. **¿Qué variables explican más el abandono según tu modelo?**
   > "Mediante importancia por permutación en `test`, las cuatro variables con mayor impacto en ROC-AUC son `is_active_member` (0,0474), `complaints_12m` (0,0345), `num_products` (0,0334) y `digital_usage_days` (0,0284). En términos de negocio: clientes inactivos, con quejas recientes, un solo producto y bajo uso de la app."

8. **¿Qué harías distinto si este proyecto pasara a producción con datos reales de un banco?**
   > "Primero, usaría una partición temporal (*out-of-time*) en lugar de aleatoria para validar que el modelo predice bien hacia el futuro. Segundo, calibraría las probabilidades (por ejemplo con *Platt scaling* o *isotonic regression*) porque `class_weight='balanced'` desplaza las probabilidades predichas hacia arriba. Tercero, conectaría el *pipeline* a consultas SQL sobre el *data warehouse* y monitorearía *data drift* periódicamente."

9. **¿Cómo manejaste las variables categóricas si llega una ciudad nueva en producción?**
   > "El `OneHotEncoder` está configurado con `handle_unknown='ignore'` y el imputador asigna `'Desconocida'` a nulos, así que la API en FastAPI nunca se cae si llega una ciudad faltante o no vista durante el entrenamiento."
