"""Юнит-тесты для модуля анализа данных и ML (analyzer.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analyzer import (
    analyze_time_series,
    compute_basic_statistics,
    detect_anomalies_isolation_forest,
    train_classification_model,
    train_regression_model,
)


def _make_synthetic_orders(n_rows: int = 120) -> pd.DataFrame:
    """Генерирует небольшой синтетический набор заказов для быстрых тестов."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2018-01-01", periods=n_rows, freq="D")
    weight = rng.uniform(100, 3000, size=n_rows)
    items = rng.integers(1, 4, size=n_rows)
    price = rng.uniform(30, 250, size=n_rows)
    freight = 8.0 + 0.005 * weight + 2.5 * items + rng.normal(0, 1.0, size=n_rows)
    return pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(n_rows)],
            "order_purchase_timestamp": dates,
            "order_delivered_customer_date": dates + pd.Timedelta(days=10),
            "order_estimated_delivery_date": dates + pd.Timedelta(days=15),
            "items_count": items,
            "items_price_total": price,
            "freight_total": freight,
            "avg_product_weight_g": weight,
            "total_payment_value": price + freight,
            "customer_state_encoded": rng.integers(0, 5, size=n_rows),
            "main_category_encoded": rng.integers(0, 4, size=n_rows),
            "purchase_month": dates.month,
            "purchase_dow": dates.day_of_week,
            "is_delayed": (rng.random(n_rows) > 0.75).astype(int),
        }
    )


def test_compute_basic_statistics() -> None:
    """Проверяет расчет mean, median, mode и std."""
    df = pd.DataFrame({"price": [10.0, 20.0, 20.0, 30.0]})
    stats = compute_basic_statistics(df, columns=["price"])
    assert stats.loc["price", "mean"] == 20.0
    assert stats.loc["price", "median"] == 20.0
    assert stats.loc["price", "mode"] == 20.0
    assert stats.loc["price", "std"] > 0


def test_analyze_time_series() -> None:
    """Проверяет декомпозицию временного ряда на тренд, сезонность и остатки."""
    df = _make_synthetic_orders(60)
    res = analyze_time_series(df, period=7, start_date=None, end_date=None)
    assert len(res.daily_series) == 60
    assert len(res.trend) == 60
    assert len(res.seasonal) == 60


def test_detect_anomalies_isolation_forest() -> None:
    """Проверяет работу IsolationForest и возврат маски нужной длины."""
    df = _make_synthetic_orders(100)
    mask, count = detect_anomalies_isolation_forest(df, contamination=0.05)
    assert len(mask) == 100
    assert count > 0


def test_train_regression_model() -> None:
    """Проверяет обучение регрессии и наличие метрик RMSE, MAE, R2."""
    df = _make_synthetic_orders(120)
    res = train_regression_model(df, save_model=False)
    assert res.task == "regression"
    assert {"RMSE", "MAE", "R2"}.issubset(res.metrics.keys())


def test_train_classification_model() -> None:
    """Проверяет обучение классификации и наличие метрик ROC_AUC, F1 и т.д."""
    df = _make_synthetic_orders(120)
    res = train_classification_model(df, save_model=False)
    assert res.task == "classification"
    assert {"accuracy", "precision", "recall", "F1", "ROC_AUC"}.issubset(
        res.metrics.keys()
    )
