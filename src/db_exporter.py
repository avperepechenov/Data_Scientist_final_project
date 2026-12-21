"""Модуль сохранения результатов анализа и ML-моделей в БД (PostgreSQL / SQLite)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

from src.analyzer import ModelResult, TimeSeriesResult
from src.loader import get_db_engine
from src.logger import get_logger

logger = get_logger(__name__)


def ensure_results_tables(connection_url: str | None = None) -> None:
    """Создает служебные таблицы результатов анализа и реестра моделей, если их нет.

    DDL совместим как с PostgreSQL, так и с SQLite.
    """
    engine = get_db_engine(connection_url)
    ddl_statements = [
        """
        CREATE TABLE IF NOT EXISTS analysis_runs (
            run_timestamp TEXT NOT NULL,
            rows_processed INTEGER NOT NULL,
            total_revenue_brl REAL,
            avg_order_brl REAL,
            peak_date TEXT,
            peak_revenue_brl REAL,
            anomalous_days_count INTEGER,
            metrics_json TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS ml_models_registry (
            saved_at TEXT NOT NULL,
            task TEXT NOT NULL,
            model_name TEXT NOT NULL,
            target_col TEXT NOT NULL,
            model_path TEXT,
            metrics_json TEXT,
            feature_importance_json TEXT
        )
        """,
    ]
    with engine.begin() as conn:
        for stmt in ddl_statements:
            conn.execute(text(stmt))
    logger.info("[DB_EXPORTER] Таблицы результатов (analysis_runs, ml_models_registry) готовы")


def save_analysis_run(
    df: pd.DataFrame,
    ts_result: TimeSeriesResult,
    model_results: list[ModelResult],
    connection_url: str | None = None,
) -> dict[str, Any]:
    """Сохраняет сводку запуска пайплайна в таблицу ``analysis_runs``.

    Args:
        df: Очищенный DataFrame заказов.
        ts_result: Результат декомпозиции временного ряда.
        model_results: Список результатов ML-моделей.
        connection_url: SQLAlchemy URL (опционально).

    Returns:
        Словарь с записанной строкой метаданных.
    """
    ensure_results_tables(connection_url)
    engine = get_db_engine(connection_url)

    now_iso = datetime.now(timezone.utc).isoformat()
    all_metrics = {f"{r.model_name}:{r.target}": r.metrics for r in model_results}

    record = {
        "run_timestamp": now_iso,
        "rows_processed": int(len(df)),
        "total_revenue_brl": round(float(df["total_payment_value"].sum()), 2)
        if "total_payment_value" in df.columns
        else 0.0,
        "avg_order_brl": round(float(df["total_payment_value"].mean()), 2)
        if "total_payment_value" in df.columns
        else 0.0,
        "peak_date": ts_result.daily_series.idxmax().strftime("%Y-%m-%d"),
        "peak_revenue_brl": round(float(ts_result.daily_series.max()), 2),
        "anomalous_days_count": int(len(ts_result.anomalous_dates)),
        "metrics_json": json.dumps(all_metrics, ensure_ascii=False),
    }

    pd.DataFrame([record]).to_sql("analysis_runs", engine, if_exists="append", index=False)
    logger.info("[DB_EXPORTER] Результаты запуска сохранены в 'analysis_runs' (%d строк)", len(df))
    return record


def save_models_registry(
    model_results: list[ModelResult],
    connection_url: str | None = None,
) -> int:
    """Сохраняет метаданные, метрики и пути обученных ML-моделей в БД.

    Args:
        model_results: Список :class:`src.analyzer.ModelResult`.
        connection_url: SQLAlchemy URL (опционально).

    Returns:
        Количество записанных записей моделей.
    """
    if not model_results:
        return 0

    ensure_results_tables(connection_url)
    engine = get_db_engine(connection_url)
    now_iso = datetime.now(timezone.utc).isoformat()

    rows = [
        {
            "saved_at": now_iso,
            "task": r.task,
            "model_name": r.model_name,
            "target_col": r.target,
            "model_path": str(Path(r.model_path)) if r.model_path else None,
            "metrics_json": json.dumps(r.metrics, ensure_ascii=False),
            "feature_importance_json": json.dumps(r.feature_importance, ensure_ascii=False),
        }
        for r in model_results
    ]

    pd.DataFrame(rows).to_sql("ml_models_registry", engine, if_exists="append", index=False)
    logger.info("[DB_EXPORTER] В 'ml_models_registry' сохранено моделей: %d", len(rows))
    return len(rows)


def save_summary_tables_to_db(
    df: pd.DataFrame,
    ts_result: TimeSeriesResult,
    connection_url: str | None = None,
) -> None:
    """Сохраняет агрегированные витрины для BI-систем в БД.

    Создает/обновляет таблицы:
    - ``daily_revenue_summary`` — дневная выручка и тренд;
    - ``states_revenue_summary`` — заказы, выручка и средний чек по штатам.
    """
    engine = get_db_engine(connection_url)

    daily_df = pd.DataFrame(
        {
            "date": ts_result.daily_series.index.strftime("%Y-%m-%d"),
            "daily_revenue_brl": ts_result.daily_series.values.round(2),
            "trend_brl": ts_result.trend.round(2).values,
        }
    )
    daily_df.to_sql("daily_revenue_summary", engine, if_exists="replace", index=False)

    if {"customer_state", "total_payment_value"}.issubset(df.columns):
        states_df = (
            df.groupby("customer_state", as_index=False)
            .agg(
                orders_count=("order_id", "count"),
                total_revenue_brl=("total_payment_value", "sum"),
                avg_check_brl=("total_payment_value", "mean"),
            )
            .sort_values("total_revenue_brl", ascending=False)
            .round(2)
        )
        states_df.to_sql("states_revenue_summary", engine, if_exists="replace", index=False)

    logger.info("[DB_EXPORTER] BI-витрины обновлены (daily_revenue_summary, states_revenue_summary)")
