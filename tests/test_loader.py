"""Юнит-тесты для модулей загрузки (loader.py) и валидации (validator.py)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.loader import load_csv, load_excel, load_from_api, load_sql
from src.validator import (
    detect_outliers_iqr,
    detect_outliers_zscore,
    validate_dataframe,
)


def test_load_csv_success(tmp_path: Path) -> None:
    """Проверяет корректное чтение CSV-файла."""
    csv_file = tmp_path / "sample.csv"
    pd.DataFrame({"order_id": ["a", "b"], "price": [10.0, 20.0]}).to_csv(
        csv_file, index=False
    )
    df = load_csv(csv_file)
    assert len(df) == 2
    assert list(df.columns) == ["order_id", "price"]


def test_load_csv_not_found(tmp_path: Path) -> None:
    """Проверяет выброс FileNotFoundError для отсутствующего CSV."""
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")


def test_load_excel_success(tmp_path: Path) -> None:
    """Проверяет чтение Excel-файла с заданного листа."""
    xlsx_file = tmp_path / "catalog.xlsx"
    pd.DataFrame({"product_id": ["p1", "p2"], "weight": [100, 250]}).to_excel(
        xlsx_file, sheet_name="products", index=False
    )
    df = load_excel(xlsx_file, sheet_name="products")
    assert df.shape == (2, 2)


def test_load_sql_sqlite(tmp_path: Path) -> None:
    """Проверяет выполнение SQL-запроса через SQLAlchemy на временной SQLite БД."""
    from sqlalchemy import create_engine

    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    engine = create_engine(db_url)
    pd.DataFrame({"id": [1, 2], "val": [100.0, 200.0]}).to_sql(
        "orders", engine, index=False
    )
    df = load_sql("SELECT COUNT(*) AS cnt FROM orders", connection_url=db_url)
    assert int(df.loc[0, "cnt"]) == 2


def test_load_from_api_mocked() -> None:
    """Проверяет парсинг словаря курсов валют из ответа REST API."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"rates": {"USD": 0.18, "EUR": 0.16}}
    mock_resp.raise_for_status.return_value = None

    with patch("src.loader.requests.get", return_value=mock_resp):
        df = load_from_api(url="https://example.com/rates", records_key="rates")

    assert list(df.columns) == ["key", "value"]
    assert len(df) == 2


def test_detect_outliers_iqr_and_zscore() -> None:
    """Проверяет обнаружение очевидного выброса методами IQR и Z-score."""
    s = pd.Series([10.0, 11.0, 9.5, 10.2, 10.5, 9.8, 10.1, 10.3, 10.0, 10.4, 500.0])
    assert int(detect_outliers_iqr(s).sum()) == 1
    assert int(detect_outliers_zscore(s, threshold=2.5).sum()) == 1


def test_validate_dataframe_finds_issues() -> None:
    """Проверяет фиксацию дубликатов, пропусков и ошибок типов в отчете валидации."""
    df = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2"],
            "price": [10.0, 10.0, None],
        }
    )
    report = validate_dataframe(
        df,
        dataset_name="test_orders",
        expected_dtypes={"order_id": str(df["order_id"].dtype), "price": "int"},
    )
    assert report.has_issues is True
    assert report.duplicate_rows == 1
    assert report.missing_values == {"price": 1}
    assert len(report.dtype_issues) == 1
