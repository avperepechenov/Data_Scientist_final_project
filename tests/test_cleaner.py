"""Юнит-тесты для модуля очистки данных (cleaner.py)."""

from __future__ import annotations

import pandas as pd

from src.cleaner import (
    convert_dates,
    encode_categorical,
    handle_missing_values,
    handle_outliers,
    remove_duplicates,
    scale_numeric_features,
)


def test_convert_dates() -> None:
    """Проверяет преобразование строк в datetime и безопасный парсинг ошибок."""
    df = pd.DataFrame({"dt": ["2018-01-10 12:00:00", "invalid-date"]})
    res = convert_dates(df, ["dt"])
    assert pd.api.types.is_datetime64_any_dtype(res["dt"])
    assert res["dt"].isna().sum() == 1


def test_remove_duplicates() -> None:
    """Проверяет удаление дублирующихся строк по ключевой колонке."""
    df = pd.DataFrame({"order_id": ["o1", "o1", "o2"], "val": [1, 2, 3]})
    res, removed = remove_duplicates(df, subset=["order_id"])
    assert removed == 1
    assert len(res) == 2


def test_handle_missing_values_median_and_drop() -> None:
    """Проверяет заполнение медианой и режим удаления строк с пропусками."""
    df = pd.DataFrame(
        {
            "price": [10.0, 20.0, None],
            "cat": ["a", None, "b"],
        }
    )
    filled, counts, dropped = handle_missing_values(df, numeric_strategy="median")
    assert dropped == 0
    assert counts["price"] == 1
    assert counts["cat"] == 1
    assert float(filled.loc[2, "price"]) == 15.0
    assert filled.loc[1, "cat"] == "unknown"

    dropped_df, _, dropped_cnt = handle_missing_values(df, numeric_strategy="drop")
    assert dropped_cnt == 1
    assert len(dropped_df) == 2


def test_handle_outliers_clip_and_drop() -> None:
    """Проверяет обрезку (clip) и удаление (drop) выбросов по IQR."""
    df = pd.DataFrame({"price": [10.0, 11.0, 9.0, 10.5, 10.2, 9.8, 10.1, 1000.0]})
    clipped, handled = handle_outliers(df, ["price"], method="iqr", strategy="clip")
    assert handled["price"] == 1
    assert clipped["price"].max() < 1000.0

    reduced, _ = handle_outliers(df, ["price"], method="iqr", strategy="drop")
    assert len(reduced) == 7


def test_encode_categorical() -> None:
    """Проверяет One-Hot и Label Encoding категориальных колонок."""
    df = pd.DataFrame({"pay": ["card", "boleto", "card"], "state": ["SP", "RJ", "SP"]})
    res, encoders, new_cols = encode_categorical(
        df, one_hot_cols=["pay"], label_cols=["state"]
    )
    assert "state_encoded" in res.columns
    assert "pay_card" in res.columns
    assert "pay_boleto" in res.columns
    assert "state" in encoders
    assert len(new_cols) == 3


def test_scale_numeric_features() -> None:
    """Проверяет StandardScaler и MinMaxScaler."""
    df = pd.DataFrame({"x": [10.0, 20.0, 30.0]})
    std_df, _, std_cols = scale_numeric_features(df, ["x"], method="standard")
    assert std_cols == ["x_scaled"]
    assert abs(std_df["x_scaled"].mean()) < 1e-9

    mm_df, _, _ = scale_numeric_features(df, ["x"], method="minmax")
    assert mm_df["x_scaled"].min() == 0.0
    assert mm_df["x_scaled"].max() == 1.0
