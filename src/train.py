"""Entrenamiento, evaluación y selección de umbral de negocio para abandono (churn).

Sigue las fases de Modelado y Evaluación de CRISP-DM:
1. Carga y limpieza determinística (`clean_data`).
2. División estratificada train/test (80/20) para evitar fuga de información.
3. Validación cruzada estratificada (5 folds) comparando tres modelos:
   - Regresión Logística (línea base interpretable)
   - Random Forest
   - HistGradientBoosting
4. Selección del umbral de decisión maximizando el beneficio neto esperado
   de la campaña de retención (usando probabilidades out-of-fold en train).
5. Evaluación final en test, importancia por permutación y guardado de
   artefactos (`models/churn_model.joblib`, `reports/metrics.json`, figuras).

Uso:
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CAMPAIGN_COST,
    CUSTOMER_VALUE,
    CV_FOLDS,
    FEATURES,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RETENTION_SUCCESS_RATE,
    TEST_SIZE,
)
from src.generate_data import main as generate_data_main
from src.preprocessing import build_pipeline, clean_data, split_features_target

sns.set_theme(style="whitegrid", context="notebook")


def load_and_prepare_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Carga el CSV crudo (lo genera si no existe) y aplica limpieza fija."""
    if not path.exists():
        generate_data_main()
    df = pd.read_csv(path)
    return clean_data(df)


def get_candidate_models() -> dict[str, Any]:
    """Define los modelos candidatos con balanceo de clases."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def compute_net_benefit(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula el beneficio neto esperado (COP) frente a no hacer campaña.

    - Verdadero Positivo (se iba y lo contactamos):
      ganancia = RETENTION_SUCCESS_RATE * CUSTOMER_VALUE - CAMPAIGN_COST
    - Falso Positivo (no se iba y lo contactamos):
      pérdida = -CAMPAIGN_COST
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    gain_per_tp = RETENTION_SUCCESS_RATE * CUSTOMER_VALUE - CAMPAIGN_COST
    return float(tp * gain_per_tp - fp * CAMPAIGN_COST)


def find_optimal_threshold(
    y_true: np.ndarray, y_proba: np.ndarray
) -> tuple[float, pd.DataFrame]:
    """Busca el umbral que maximiza el beneficio neto esperado."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.02), 2)
    rows = []
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        benefit = compute_net_benefit(y_true, y_pred)
        rows.append(
            {
                "threshold": float(thr),
                "net_benefit_cop": benefit,
                "contacted_pct": float(y_pred.mean()),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_idx = curve_df["net_benefit_cop"].idxmax()
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return best_threshold, curve_df


def evaluate_predictions(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Calcula métricas de clasificación y negocio para un umbral dado."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    net_benefit = compute_net_benefit(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "contacted_pct": float(y_pred.mean()),
        "net_benefit_cop": net_benefit,
        "net_benefit_per_customer_cop": float(net_benefit / len(y_true)),
        "confusion_matrix": cm.tolist(),
    }


def plot_churn_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Guarda gráfico de distribución de la variable objetivo `churn`."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df["churn"].value_counts().sort_index()
    labels = ["Permanece (0)", "Abandona (1)"]
    colors = ["#2b7bba", "#d95f02"]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55)
    total = len(df)
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({count / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Cantidad de clientes")
    ax.set_title("Distribución de abandono de clientes (dataset sintético)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_eda_key_drivers(df: pd.DataFrame, out_path: Path) -> None:
    """Guarda panel EDA con los principales factores asociados al abandono."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))

    # 1. Tasa de abandono por número de quejas (PQRS)
    comp = df.copy()
    comp["complaints_grp"] = comp["complaints_12m"].clip(upper=3).astype(str)
    comp.loc[comp["complaints_12m"] >= 3, "complaints_grp"] = "3+"
    order_c = ["0", "1", "2", "3+"]
    rates_c = comp.groupby("complaints_grp")["churn"].mean().reindex(order_c) * 100
    axes[0].bar(rates_c.index, rates_c.values, color="#d95f02")
    axes[0].set_title("Abandono según quejas (12 meses)")
    axes[0].set_xlabel("Número de PQRS / quejas")
    axes[0].set_ylabel("Tasa de abandono (%)")

    # 2. Tasa de abandono por actividad y productos
    prod_active = (
        df.groupby(["num_products", "is_active_member"])["churn"].mean().unstack() * 100
    )
    prod_active.columns = ["Inactivo (0)", "Activo (1)"]
    prod_active.plot(kind="bar", ax=axes[1], color=["#7570b3", "#1b9e77"])
    axes[1].set_title("Abandono por productos y actividad")
    axes[1].set_xlabel("Número de productos")
    axes[1].set_ylabel("Tasa de abandono (%)")
    axes[1].tick_params(axis="x", rotation=0)

    # 3. Tasa de abandono por ciudad
    city_rates = df.dropna(subset=["city"]).groupby("city")["churn"].mean().sort_values() * 100
    axes[2].barh(city_rates.index, city_rates.values, color="#2b7bba")
    axes[2].set_title("Abandono por ciudad")
    axes[2].set_xlabel("Tasa de abandono (%)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_pr_curves(
    y_test: np.ndarray,
    probas_by_model: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Guarda curvas ROC y Precision-Recall comparando los modelos en test."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for name, proba in probas_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = roc_auc_score(y_test, proba)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        axes[1].plot(rec, prec, lw=2, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_title("Curva ROC (conjunto de prueba)")
    axes[0].set_xlabel("Tasa de Falsos Positivos (FPR)")
    axes[0].set_ylabel("Sensibilidad / Recall (TPR)")
    axes[0].legend(loc="lower right", fontsize=9)

    baseline = y_test.mean()
    axes[1].axhline(baseline, color="k", linestyle="--", lw=1, alpha=0.6, label=f"Azar ({baseline:.2f})")
    axes[1].set_title("Curva Precision-Recall (conjunto de prueba)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_threshold_and_cm(
    curve_df: pd.DataFrame,
    optimal_threshold: float,
    cm: list[list[int]],
    model_name: str,
    out_path: Path,
) -> None:
    """Guarda curva de beneficio neto por umbral y matriz de confusión final."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].plot(
        curve_df["threshold"],
        curve_df["net_benefit_cop"] / 1e6,
        color="#1b9e77",
        lw=2.2,
    )
    axes[0].axvline(
        optimal_threshold,
        color="#d95f02",
        linestyle="--",
        lw=1.8,
        label=f"Umbral óptimo = {optimal_threshold:.2f}",
    )
    axes[0].axhline(0, color="gray", linestyle=":", lw=1)
    axes[0].set_title("Beneficio neto esperado vs. umbral (train OOF)")
    axes[0].set_xlabel("Umbral de probabilidad de abandono")
    axes[0].set_ylabel("Beneficio neto (millones COP)")
    axes[0].legend(loc="best")

    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: Permanece", "Pred: Abandona"],
        yticklabels=["Real: Permanece", "Real: Abandona"],
        ax=axes[1],
    )
    axes[1].set_title(f"Matriz de confusión ({model_name}, umbral={optimal_threshold:.2f})")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    importance_df: pd.DataFrame, model_name: str, out_path: Path
) -> None:
    """Guarda gráfico de importancia por permutación en el conjunto de prueba."""
    top_df = importance_df.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(
        top_df["feature"],
        top_df["importance_mean"],
        xerr=top_df["importance_std"],
        color="#2b7bba",
        ecolor="#444444",
        capsize=3,
    )
    ax.set_title(f"Importancia por permutación en ROC-AUC ({model_name})")
    ax.set_xlabel("Caída promedio en ROC-AUC al permutar la variable")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate() -> dict[str, Any]:
    """Ejecuta el flujo completo de entrenamiento, evaluación y guardado."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare_data()
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidate_models()

    cv_results: dict[str, dict[str, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    test_probas: dict[str, np.ndarray] = {}
    test_comparison: dict[str, dict[str, Any]] = {}

    for name, estimator in candidates.items():
        pipe = build_pipeline(estimator)
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"},
            n_jobs=-1,
        )
        cv_results[name] = {
            "roc_auc_mean": float(scores["test_roc_auc"].mean()),
            "roc_auc_std": float(scores["test_roc_auc"].std()),
            "pr_auc_mean": float(scores["test_pr_auc"].mean()),
            "pr_auc_std": float(scores["test_pr_auc"].std()),
            "f1_mean": float(scores["test_f1"].mean()),
        }

        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe
        proba_test = pipe.predict_proba(X_test)[:, 1]
        test_probas[name] = proba_test
        test_comparison[name] = evaluate_predictions(y_test.to_numpy(), proba_test, threshold=0.50)

    # Seleccionar el mejor modelo según PR-AUC promedio en validación cruzada.
    best_name = max(cv_results, key=lambda k: cv_results[k]["pr_auc_mean"])
    best_pipeline = fitted_pipelines[best_name]

    # Ajuste de umbral sin fuga: predicciones out-of-fold sobre entrenamiento.
    oof_proba = cross_val_predict(
        build_pipeline(get_candidate_models()[best_name]),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    optimal_threshold, curve_df = find_optimal_threshold(y_train.to_numpy(), oof_proba)

    best_test_default = evaluate_predictions(
        y_test.to_numpy(), test_probas[best_name], threshold=0.50
    )
    best_test_optimal = evaluate_predictions(
        y_test.to_numpy(), test_probas[best_name], threshold=optimal_threshold
    )

    # Importancia por permutación sobre variables originales en test.
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    # Guardar figuras.
    plot_churn_distribution(df, FIGURES_DIR / "01_churn_distribution.png")
    plot_eda_key_drivers(df, FIGURES_DIR / "02_eda_key_drivers.png")
    plot_roc_pr_curves(y_test.to_numpy(), test_probas, FIGURES_DIR / "03_roc_pr_curves.png")
    plot_threshold_and_cm(
        curve_df,
        optimal_threshold,
        best_test_optimal["confusion_matrix"],
        best_name,
        FIGURES_DIR / "04_confusion_matrix_threshold.png",
    )
    plot_feature_importance(
        importance_df, best_name, FIGURES_DIR / "05_feature_importance.png"
    )

    # Guardar artefacto del modelo con su umbral óptimo.
    artifact = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "threshold": optimal_threshold,
        "features": FEATURES,
    }
    joblib.dump(artifact, MODEL_PATH)

    metrics = {
        "dataset": {
            "n_rows": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "churn_rate": float(y.mean()),
        },
        "business_assumptions_cop": {
            "campaign_cost": CAMPAIGN_COST,
            "customer_value": CUSTOMER_VALUE,
            "retention_success_rate": RETENTION_SUCCESS_RATE,
        },
        "cv_results": cv_results,
        "test_comparison_threshold_0_50": test_comparison,
        "selected_model": {
            "name": best_name,
            "selection_criterion": "cv_pr_auc_mean",
            "optimal_threshold": optimal_threshold,
            "test_at_0_50": best_test_default,
            "test_at_optimal_threshold": best_test_optimal,
        },
        "permutation_importance": importance_df.to_dict(orient="records"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def main() -> None:
    """Punto de entrada CLI para entrenar y mostrar resumen en consola."""
    metrics = train_and_evaluate()
    sel = metrics["selected_model"]
    opt = sel["test_at_optimal_threshold"]
    print(f"Modelo seleccionado: {sel['name']}")
    print(
        f"Test ROC-AUC: {opt['roc_auc']:.4f} | PR-AUC: {opt['pr_auc']:.4f} | "
        f"Umbral óptimo: {sel['optimal_threshold']:.2f}"
    )
    print(
        f"Con umbral óptimo -> Precision: {opt['precision']:.3f}, "
        f"Recall: {opt['recall']:.3f}, F1: {opt['f1']:.3f}, "
        f"Beneficio neto: {opt['net_benefit_cop']:,.0f} COP"
    )
    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"Métricas guardadas en: {METRICS_PATH}")


if __name__ == "__main__":
    main()
