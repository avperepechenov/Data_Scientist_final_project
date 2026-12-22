"""Главный оркестратор пайплайна автоматизации обработки данных Olist.

Выполняет последовательно все этапы:
1. Загрузка данных из БД (при отсутствии таблиц — импорт CSV) и REST API.
2. Валидация качества данных (дубликаты, пропуски, типы, выбросы IQR/Z-score).
3. Очистка, кодирование категорий, масштабирование и генерация признаков.
4. Анализ: статистики, декомпозиция временных рядов, аномалии, обучение ML.
5. Отчетность: графики (Matplotlib, Seaborn, Plotly), Excel, PDF и SMTP.
6. Сохранение результатов анализа, моделей и BI-витрин в БД.

Запуск:
    python -m scripts.run_pipeline
"""

from __future__ import annotations

import time
from pathlib import Path

from src.analyzer import (
    analyze_time_series,
    compute_basic_statistics,
    detect_anomalies_isolation_forest,
    train_classification_model,
    train_regression_model,
)
from src.cleaner import clean_olist_pipeline
from src.config import PATHS
from src.db_exporter import (
    save_analysis_run,
    save_models_registry,
    save_summary_tables_to_db,
)
from src.loader import (
    export_products_to_excel,
    load_excel,
    load_from_api,
    load_sql_from_file,
    olist_tables_ready,
    seed_database_from_olist,
)
from src.logger import get_logger
from src.reporter import (
    generate_excel_report,
    generate_pdf_report,
    generate_text_summary,
    plot_eda_seaborn,
    plot_revenue_plotly,
    plot_time_series_matplotlib,
    send_report_email,
)
from src.validator import validate_dataframe

logger = get_logger("pipeline")

# Ожидаемые типы ключевых колонок витрины для проверки типов в валидаторе.
# Здесь только колонки с одинаковым типом на SQLite и PostgreSQL: даты в SQLite
# приходят строкой (object), а в PostgreSQL уже datetime64, а счётчики бывают
# int64 или float64 в зависимости от пропусков после LEFT JOIN, поэтому их не
# проверяем, чтобы не получать ложных срабатываний.
EXPECTED_DTYPES: dict[str, str] = {
    "order_id": "object",
    "customer_state": "object",
    "main_category": "object",
    "items_price_total": "float",
    "freight_total": "float",
    "avg_product_weight_g": "float",
    "total_payment_value": "float",
}


def run_full_pipeline(
    reseed_db: bool = False,
    fetch_fx_api: bool = True,
    send_email: bool = True,
) -> dict[str, Path]:
    """Запускает полный сквозной цикл обработки данных Olist.

    Args:
        reseed_db: Перезалить ли исходные CSV Olist в БД перед запуском SQL.
        fetch_fx_api: Выполнять ли запрос к внешнему REST API курсов валют.
        send_email: Запускать ли отправку отчета через SMTP (с учетом ``SMTP_DRY_RUN``).

    Returns:
        Словарь с путями к созданным отчетам.
    """
    started = time.perf_counter()
    PATHS.ensure_dirs()
    logger.info("========== СТАРТ АВТОМАТИЧЕСКОГО ПАЙПЛАЙНА OLIST ==========")

    # Этап 1. Загрузка данных (SQL + опционально Excel + REST API)
    if reseed_db or not olist_tables_ready():
        logger.info("[STEP 1] Импорт исходных CSV Olist в базу данных...")
        seed_database_from_olist()
    else:
        logger.info("[STEP 1] Таблицы Olist уже залиты в БД, импорт CSV пропущен")

    raw_df = load_sql_from_file(PATHS.sql_dir / "queries.sql")

    xlsx_path = PATHS.data_raw / "products_catalog.xlsx"
    if not xlsx_path.exists():
        export_products_to_excel(output_path=xlsx_path)
    _ = load_excel(xlsx_path, sheet_name="products")

    if fetch_fx_api:
        try:
            fx_df = load_from_api(records_key="rates")
            usd_row = fx_df.loc[fx_df["key"] == "USD", "value"]
            if not usd_row.empty:
                logger.info("[STEP 1] Курс API BRL -> USD: %.4f", float(usd_row.iloc[0]))
        except Exception as exc:
            logger.warning("[STEP 1] Не удалось получить курсы из REST API: %s", exc)

    # Этап 1б. Валидация
    validate_dataframe(
        raw_df,
        dataset_name="olist_joined_raw",
        expected_dtypes=EXPECTED_DTYPES,
    )

    # Этап 2. Очистка и подготовка данных
    cleaned_df, clean_summary = clean_olist_pipeline(raw_df, save_output=True)
    logger.info(
        "[STEP 2] Очистка завершена: %d -> %d строк, дубликатов удалено=%d",
        clean_summary.rows_before,
        clean_summary.rows_after,
        clean_summary.duplicates_removed,
    )

    # Этап 3. Анализ, временные ряды, аномалии и ML
    stats_df = compute_basic_statistics(
        cleaned_df,
        columns=[
            "items_count",
            "items_price_total",
            "freight_total",
            "avg_product_weight_g",
            "total_payment_value",
            "delivery_days",
        ],
    )
    ts_res = analyze_time_series(cleaned_df)
    _, _ = detect_anomalies_isolation_forest(cleaned_df)
    reg_res = train_regression_model(cleaned_df, save_model=True)
    clf_res = train_classification_model(cleaned_df, save_model=True)
    model_results = [reg_res, clf_res]

    # Этап 4. Отчетность и визуализации
    ts_png = plot_time_series_matplotlib(ts_res)
    eda_png = plot_eda_seaborn(cleaned_df)
    plotly_html = plot_revenue_plotly(ts_res)
    summary_text = generate_text_summary(cleaned_df, ts_res, model_results)

    excel_path = generate_excel_report(cleaned_df, stats_df, ts_res, model_results)
    pdf_path = generate_pdf_report(
        summary_text=summary_text,
        stats_df=stats_df,
        model_results=model_results,
        chart_paths=[ts_png, eda_png],
    )

    if send_email:
        send_report_email(
            subject="Автоматический отчет Olist E-Commerce",
            body=summary_text,
            attachments=[pdf_path, excel_path, plotly_html],
        )

    # Этап 5. Сохранение результатов, моделей и витрин в БД
    save_analysis_run(cleaned_df, ts_res, model_results)
    save_models_registry(model_results)
    save_summary_tables_to_db(cleaned_df, ts_res)

    elapsed = time.perf_counter() - started
    logger.info("========== ПАЙПЛАЙН ЗАВЕРШЕН ЗА %.2f СЕК ==========", elapsed)

    return {
        "timeseries_png": ts_png,
        "eda_png": eda_png,
        "plotly_html": plotly_html,
        "excel_report": excel_path,
        "pdf_report": pdf_path,
    }


if __name__ == "__main__":
    outputs = run_full_pipeline()
    print("\nГотовые отчеты:")
    for key, path in outputs.items():
        print(f"  {key}: {path}")
