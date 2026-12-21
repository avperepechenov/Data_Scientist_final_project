"""Модуль анализа данных: статистики, временные ряды, аномалии и базовые ML-модели."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from statsmodels.tsa.seasonal import seasonal_decompose

from src.config import PATHS
from src.logger import get_logger
from src.validator import detect_outliers_zscore

logger = get_logger(__name__)


@dataclass
class TimeSeriesResult:
    """Результат декомпозиции временного ряда."""

    daily_series: pd.Series
    trend: pd.Series
    seasonal: pd.Series
    residual: pd.Series
    period: int
    anomalous_dates: list[str] = field(default_factory=list)


@dataclass
class ModelResult:
    """Результаты обучения и оценки ML-модели."""

    task: str  # "regression" или "classification"
    model_name: str
    target: str
    features: list[str]
    metrics: dict[str, float]
    model_path: Path | None = None
    feature_importance: dict[str, float] = field(default_factory=dict)


def compute_basic_statistics(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Рассчитывает базовые описательные статистики для числовых колонок.

    Для каждого признака вычисляются: ``count``, ``mean`` (среднее),
    ``median`` (медиана), ``mode`` (мода), ``std`` (стандартное отклонение),
    ``min`` и ``max``.

    Args:
        df: Входной DataFrame.
        columns: Список числовых колонок. Если ``None``, выбираются все
            числовые колонки (кроме ``*_scaled`` и бинарных dummy-признаков).

    Returns:
        Таблица со статистиками (индекс — название признака).
    """
    if columns is None:
        all_num = df.select_dtypes(include=[np.number]).columns.tolist()
        columns = [
            c
            for c in all_num
            if not c.endswith("_scaled")
            and not c.endswith("_encoded")
            and not c.startswith("primary_payment_type_")
        ]

    rows: list[dict[str, Any]] = []
    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        mode_vals = series.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        rows.append(
            {
                "column": col,
                "count": int(series.count()),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "mode": round(mode_val, 4) if pd.notna(mode_val) else np.nan,
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
            }
        )

    stats_df = pd.DataFrame(rows).set_index("column") if rows else pd.DataFrame()
    logger.info("[ANALYZER] Посчитаны базовые статистики для %d колонок", len(stats_df))
    return stats_df


def analyze_time_series(
    df: pd.DataFrame,
    date_col: str = "order_purchase_timestamp",
    value_col: str = "total_payment_value",
    period: int = 7,
    start_date: str | None = "2017-01-01",
    end_date: str | None = "2018-08-31",
) -> TimeSeriesResult:
    """Выполняет декомпозицию временного ряда выручки (тренд, сезонность, остатки).

    По умолчанию берется плотный рабочий период Olist с 2017-01-01 по 2018-08-31
    и недельная сезонность (``period=7``), чтобы избежать искажений на редких
    стартовых заказах 2016 года.

    Args:
        df: DataFrame с датами заказов и денежными суммами.
        date_col: Колонка с датой покупки.
        value_col: Целевая числовая метрика для агрегации по дням.
        period: Период сезонности (``7`` для недельной сезонности).
        start_date: Нижняя граница периода (ISO-строка ``YYYY-MM-DD``).
        end_date: Верхняя граница периода (ISO-строка ``YYYY-MM-DD``).

    Returns:
        Экземпляр :class:`TimeSeriesResult`.
    """
    ts_df = df[[date_col, value_col]].copy()
    ts_df[date_col] = pd.to_datetime(ts_df[date_col], errors="coerce")
    ts_df = ts_df.dropna(subset=[date_col, value_col])

    daily = (
        ts_df.set_index(date_col)[value_col]
        .resample("D")
        .sum()
        .fillna(0.0)
    )
    if start_date:
        daily = daily.loc[daily.index >= pd.Timestamp(start_date)]
    if end_date:
        daily = daily.loc[daily.index <= pd.Timestamp(end_date)]

    if len(daily) < 2 * period:
        raise ValueError(
            f"Недостаточно точек ({len(daily)}) для декомпозиции с периодом {period}."
        )

    decomposition = seasonal_decompose(daily, model="additive", period=period)

    # Поиск аномальных дней (резкие всплески вроде Черной пятницы) по Z-score остатков
    resid_clean = decomposition.resid.dropna()
    anomaly_mask = detect_outliers_zscore(resid_clean, threshold=3.0)
    anomalous_dates = [
        d.strftime("%Y-%m-%d") for d in resid_clean.index[anomaly_mask]
    ]

    logger.info(
        "[ANALYZER] Декомпозиция временного ряда (%s..%s, %d дней, период=%d). "
        "Найдено аномальных дней: %d",
        daily.index.min().strftime("%Y-%m-%d"),
        daily.index.max().strftime("%Y-%m-%d"),
        len(daily),
        period,
        len(anomalous_dates),
    )

    return TimeSeriesResult(
        daily_series=daily,
        trend=decomposition.trend,
        seasonal=decomposition.seasonal,
        residual=decomposition.resid,
        period=period,
        anomalous_dates=anomalous_dates,
    )


def detect_anomalies_isolation_forest(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    contamination: float = 0.02,
    random_state: int = 42,
) -> tuple[pd.Series, int]:
    """Выявляет многомерные аномалии с помощью алгоритма Isolation Forest.

    Args:
        df: Входной DataFrame.
        columns: Числовые признаки для поиска аномалий.
        contamination: Ожидаемая доля аномалий (по умолчанию ``0.02`` = 2%).
        random_state: Зерно генератора случайных чисел.

    Returns:
        Кортеж ``(булева_маска_аномалий, количество_аномалий)``.
    """
    target_cols = columns or [
        c
        for c in ["items_price_total", "freight_total", "avg_product_weight_g", "total_payment_value"]
        if c in df.columns
    ]
    data = df[target_cols].apply(pd.to_numeric, errors="coerce")
    data = data.fillna(data.median())

    iso = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100,
    )
    preds = iso.fit_predict(data)
    mask = pd.Series(preds == -1, index=df.index)
    count = int(mask.sum())
    logger.info(
        "[ANALYZER] IsolationForest обнаружил %d аномальных записей (%.2f%%)",
        count,
        (count / len(df)) * 100 if len(df) else 0.0,
    )
    return mask, count


def train_regression_model(
    df: pd.DataFrame,
    target_col: str = "freight_total",
    feature_cols: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    save_model: bool = True,
) -> ModelResult:
    """Обучает базовую модель регрессии (прогноз стоимости доставки заказа).

    Args:
        df: Очищенный DataFrame.
        target_col: Целевая числовая колонка (по умолчанию ``freight_total``).
        feature_cols: Список признаков.
        test_size: Доля тестовой выборки.
        random_state: Зерно случайности.
        save_model: Сохранять ли обученную модель в ``models/``.

    Returns:
        Экземпляр :class:`ModelResult` с метриками RMSE, MAE, R2.
    """
    default_features = [
        "items_price_total",
        "avg_product_weight_g",
        "items_count",
        "customer_state_encoded",
        "main_category_encoded",
        "purchase_month",
    ]
    features = [c for c in (feature_cols or default_features) if c in df.columns]

    model_df = df[features + [target_col]].dropna().copy()
    X = model_df[features]
    y = model_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=60,
        max_depth=12,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    rmse = float(root_mean_squared_error(y_test, preds))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(model.score(X_test, y_test))
    metrics = {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
    }

    importance = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(features, model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    model_path: Path | None = None
    if save_model:
        PATHS.ensure_dirs()
        model_path = PATHS.models_dir / "freight_regressor.joblib"
        joblib.dump(model, model_path)
        logger.info("[ANALYZER] Модель регрессии сохранена: %s", model_path)

    logger.info(
        "[ANALYZER] Регрессия (%s): RMSE=%.4f, MAE=%.4f, R2=%.4f",
        target_col,
        rmse,
        mae,
        r2,
    )
    return ModelResult(
        task="regression",
        model_name="RandomForestRegressor",
        target=target_col,
        features=features,
        metrics=metrics,
        model_path=model_path,
        feature_importance=importance,
    )


def train_classification_model(
    df: pd.DataFrame,
    target_col: str = "is_delayed",
    feature_cols: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    save_model: bool = True,
) -> ModelResult:
    """Обучает модель бинарной классификации (риск задержки доставки).

    Фильтрует строго реально доставленные заказы (где дата доставки не пустая),
    чтобы не обучать модель на искусственно заполненных пропусках.

    Args:
        df: Очищенный DataFrame.
        target_col: Бинарная целевая колонка (``is_delayed``).
        feature_cols: Список признаков.
        test_size: Доля тестовой выборки.
        random_state: Зерно случайности.
        save_model: Сохранять ли обученную модель в ``models/``.

    Returns:
        Экземпляр :class:`ModelResult` с метриками Accuracy, Precision, Recall, F1, ROC-AUC.
    """
    work_df = df.copy()

    # Оставляем только реально доставленные заказы
    if "order_delivered_customer_date" in work_df.columns:
        delivered_ts = pd.to_datetime(
            work_df["order_delivered_customer_date"], errors="coerce"
        )
        work_df = work_df.loc[delivered_ts.notna()].copy()

    # Добавляем плановый срок доставки (на момент заказа он известен)
    if {
        "order_estimated_delivery_date",
        "order_purchase_timestamp",
    }.issubset(work_df.columns):
        est_ts = pd.to_datetime(work_df["order_estimated_delivery_date"], errors="coerce")
        pur_ts = pd.to_datetime(work_df["order_purchase_timestamp"], errors="coerce")
        work_df["estimated_days"] = (est_ts - pur_ts).dt.total_seconds() / 86400.0

    default_features = [
        "items_price_total",
        "freight_total",
        "avg_product_weight_g",
        "customer_state_encoded",
        "main_category_encoded",
        "purchase_month",
        "purchase_dow",
        "estimated_days",
    ]
    features = [c for c in (feature_cols or default_features) if c in work_df.columns]

    model_df = work_df[features + [target_col]].dropna().copy()
    X = model_df[features]
    y = model_df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=60,
        max_depth=10,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_test, probs)), 4),
    }

    importance = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(features, model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    model_path: Path | None = None
    if save_model:
        PATHS.ensure_dirs()
        model_path = PATHS.models_dir / "delay_classifier.joblib"
        joblib.dump(model, model_path)
        logger.info("[ANALYZER] Модель классификации сохранена: %s", model_path)

    logger.info("[ANALYZER] Классификация (%s): %s", target_col, metrics)
    return ModelResult(
        task="classification",
        model_name="RandomForestClassifier",
        target=target_col,
        features=features,
        metrics=metrics,
        model_path=model_path,
        feature_importance=importance,
    )
