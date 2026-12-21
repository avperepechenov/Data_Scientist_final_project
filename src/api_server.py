"""REST API (FastAPI) для интеграции результатов анализа с BI-системами.

Запуск сервера:
    uvicorn src.api_server:app --reload --port 8000

Документация Swagger будет доступна по адресу:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException

from src.loader import load_sql
from src.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Olist Data Automation API",
    description=(
        "REST API для выдачи ключевых метрик, прогнозов ML и витрин выручки "
        "в BI-системы (Power BI, Tableau, Metabase, Superset)."
    ),
    version="1.0.0",
)


@app.get("/health", tags=["service"])
def health_check() -> dict[str, str]:
    """Проверка доступности API-сервера."""
    return {"status": "ok"}


@app.get("/metrics/latest", tags=["metrics"])
def get_latest_run() -> dict[str, Any]:
    """Возвращает результаты последнего запуска пайплайна из ``analysis_runs``."""
    try:
        df = load_sql(
            "SELECT * FROM analysis_runs ORDER BY run_timestamp DESC LIMIT 1"
        )
    except Exception as exc:
        logger.error("[API] Ошибка чтения analysis_runs: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Таблица analysis_runs еще не создана. Сначала запустите scripts/run_pipeline.py",
        ) from exc

    if df.empty:
        raise HTTPException(status_code=404, detail="Запуски анализа еще не записаны.")

    row = df.iloc[0].to_dict()
    if isinstance(row.get("metrics_json"), str):
        row["metrics"] = json.loads(row.pop("metrics_json"))
    return row


@app.get("/models", tags=["ml"])
def list_registered_models() -> list[dict[str, Any]]:
    """Возвращает реестр обученных ML-моделей и их метрик."""
    try:
        df = load_sql(
            "SELECT * FROM ml_models_registry ORDER BY saved_at DESC LIMIT 20"
        )
    except Exception as exc:
        logger.error("[API] Ошибка чтения ml_models_registry: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Таблица ml_models_registry еще не создана.",
        ) from exc

    records = df.to_dict(orient="records")
    for rec in records:
        if isinstance(rec.get("metrics_json"), str):
            rec["metrics"] = json.loads(rec.pop("metrics_json"))
        if isinstance(rec.get("feature_importance_json"), str):
            rec["feature_importance"] = json.loads(rec.pop("feature_importance_json"))
    return records


@app.get("/states/top", tags=["bi"])
def get_top_states(limit: int = 10) -> list[dict[str, Any]]:
    """Возвращает топ штатов по выручке для дашбордов BI."""
    safe_limit = max(1, min(limit, 50))
    try:
        df = load_sql(
            "SELECT * FROM states_revenue_summary "
            "ORDER BY total_revenue_brl DESC LIMIT :lim",
            params={"lim": safe_limit},
        )
    except Exception as exc:
        logger.error("[API] Ошибка чтения states_revenue_summary: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Витрина states_revenue_summary еще не создана.",
        ) from exc

    return df.to_dict(orient="records")


@app.get("/revenue/daily", tags=["bi"])
def get_daily_revenue(limit: int = 90) -> list[dict[str, Any]]:
    """Возвращает последние ``limit`` дней выручки и тренда для BI."""
    safe_limit = max(1, min(limit, 1000))
    try:
        df = load_sql(
            "SELECT * FROM daily_revenue_summary "
            "ORDER BY date DESC LIMIT :lim",
            params={"lim": safe_limit},
        )
    except Exception as exc:
        logger.error("[API] Ошибка чтения daily_revenue_summary: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Витрина daily_revenue_summary еще не создана.",
        ) from exc

    return df.sort_values("date").to_dict(orient="records")
