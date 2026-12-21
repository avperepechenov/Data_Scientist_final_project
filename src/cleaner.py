"""Модуль очистки и подготовки данных для анализа и машинного обучения."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from src.config import PATHS
from src.logger import get_logger
from src.validator import detect_outliers_iqr, detect_outliers_zscore

logger = get_logger(__name__)

MissingStrategy = Literal["mean", "median", "mode", "drop"]
OutlierStrategy = Literal["clip", "drop"]
OutlierMethod = Literal["iqr", "zscore"]
ScalerMethod = Literal["standard", "minmax"]


@dataclass
class CleaningSummary:
    """Сводка изменений, выполненных при очистке DataFrame."""

    rows_before: int
    rows_after: int
    duplicates_removed: int = 0
    missing_filled: dict[str, int] = field(default_factory=dict)
    rows_dropped_missing: int = 0
    outliers_handled: dict[str, int] = field(default_factory=dict)
    datetime_columns_converted: list[str] = field(default_factory=list)
    encoded_columns: list[str] = field(default_factory=list)
    scaled_columns: list[str] = field(default_factory=list)


def convert_dates(
    df: pd.DataFrame,
    date_columns: list[str],
    date_format: str | None = None,
) -> pd.DataFrame:
    """Преобразует строковые колонки с датами в тип ``datetime64[ns]``.

    Некорректные строки безопасно превращаются в ``NaT`` (Not a Time).

    Args:
        df: Исходный DataFrame.
        date_columns: Список имен колонок для преобразования.
        date_format: Необязательный явный формат даты (например, ``"%Y-%m-%d"``).

    Returns:
        Копия DataFrame с преобразованными колонками дат.

    Example:
        >>> df = convert_dates(df, ["order_purchase_timestamp"])
    """
    result = df.copy()
    converted: list[str] = []

    for col in date_columns:
        if col not in result.columns:
            logger.warning("[CLEANER] Колонка даты '%s' не найдена, пропуск", col)
            continue
        result[col] = pd.to_datetime(result[col], format=date_format, errors="coerce")
        converted.append(col)

    if converted:
        logger.info("[CLEANER] Преобразованы в datetime: %s", ", ".join(converted))
    return result


def remove_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: Literal["first", "last", False] = "first",
) -> tuple[pd.DataFrame, int]:
    """Удаляет дублирующиеся строки из DataFrame.

    Args:
        df: Исходный DataFrame.
        subset: Список колонок для проверки уникальности (если ``None``,
            проверяются все колонки).
        keep: Какую строку оставлять: ``"first"``, ``"last"`` или ``False``.

    Returns:
        Кортеж ``(очищенный_DataFrame, количество_удаленных_дубликатов)``.
    """
    before = len(df)
    result = df.drop_duplicates(subset=subset, keep=keep).copy()
    removed = before - len(result)
    logger.info("[CLEANER] Удалено дубликатов: %d (было %d, стало %d)", removed, before, len(result))
    return result, removed


def handle_missing_values(
    df: pd.DataFrame,
    numeric_strategy: MissingStrategy = "median",
    categorical_fill: str = "unknown",
    drop_subset: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int], int]:
    """Обрабатывает пропущенные значения в числовых и категориальных колонках.

    Поддерживает стратегии для числовых колонок:
    - ``"mean"`` — заполнение средним значением;
    - ``"median"`` — заполнение медианой (устойчиво к выбросам);
    - ``"mode"`` — заполнение модой;
    - ``"drop"`` — удаление строк с пропусками.

    Args:
        df: Исходный DataFrame.
        numeric_strategy: Стратегия для числовых колонок.
        categorical_fill: Значение для заполнения пропусков в текстовых/категориальных
            колонках (по умолчанию ``"unknown"``).
        drop_subset: Колонки, при пропуске в которых строка удаляется сразу
            (например, ``["order_id"]``).

    Returns:
        Кортеж ``(очищенный_DataFrame, словарь_заполненных_пропусков, удалено_строк)``.
    """
    result = df.copy()
    dropped_rows = 0
    filled_counts: dict[str, int] = {}

    if drop_subset:
        existing_subset = [c for c in drop_subset if c in result.columns]
        if existing_subset:
            before = len(result)
            result = result.dropna(subset=existing_subset).copy()
            dropped_rows += before - len(result)

    num_cols = result.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_strategy == "drop":
        before = len(result)
        result = result.dropna(subset=num_cols).copy()
        dropped_rows += before - len(result)
    else:
        for col in num_cols:
            missing_cnt = int(result[col].isna().sum())
            if missing_cnt == 0:
                continue
            if numeric_strategy == "mean":
                fill_val = result[col].mean()
            elif numeric_strategy == "median":
                fill_val = result[col].median()
            elif numeric_strategy == "mode":
                mode_vals = result[col].mode(dropna=True)
                fill_val = mode_vals.iloc[0] if not mode_vals.empty else 0.0
            else:
                raise ValueError(
                    f"Неизвестная стратегия '{numeric_strategy}'. "
                    "Ожидается: 'mean', 'median', 'mode' или 'drop'."
                )
            if pd.notna(fill_val):
                result[col] = result[col].fillna(fill_val)
                filled_counts[col] = missing_cnt

    # Категориальные/строковые колонки (даты здесь не трогаем)
    cat_cols = result.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for col in cat_cols:
        missing_cnt = int(result[col].isna().sum())
        if missing_cnt == 0:
            continue
        if str(result[col].dtype) == "category" and categorical_fill not in result[col].cat.categories:
            result[col] = result[col].cat.add_categories([categorical_fill])
        result[col] = result[col].fillna(categorical_fill)
        filled_counts[col] = missing_cnt

    logger.info(
        "[CLEANER] Обработка пропусков (стратегия='%s'): заполнено в %d колонках, удалено строк=%d",
        numeric_strategy,
        len(filled_counts),
        dropped_rows,
    )
    return result, filled_counts, dropped_rows


def handle_outliers(
    df: pd.DataFrame,
    columns: list[str],
    method: OutlierMethod = "iqr",
    strategy: OutlierStrategy = "clip",
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Обрабатывает выбросы в числовых колонках методом IQR или Z-score.

    При ``strategy="clip"`` (winsorization) экстремальные значения мягко
    ограничиваются верхней/нижней границей, сохраняя размер выборки.
    При ``strategy="drop"`` строки с выбросами удаляются.

    Args:
        df: Исходный DataFrame.
        columns: Список числовых колонок для обработки.
        method: Метод поиска выбросов: ``"iqr"`` или ``"zscore"``.
        strategy: Способ обработки: ``"clip"`` (ограничение) или ``"drop"`` (удаление).
        iqr_multiplier: Коэффициент размаха для IQR.
        zscore_threshold: Порог для Z-score.

    Returns:
        Кортеж ``(очищенный_DataFrame, {колонка: число_обработанных_выбросов})``.
    """
    result = df.copy()
    handled: dict[str, int] = {}

    for col in columns:
        if col not in result.columns:
            logger.warning("[CLEANER] Колонка '%s' не найдена для обработки выбросов", col)
            continue

        if method == "iqr":
            mask = detect_outliers_iqr(result[col], multiplier=iqr_multiplier)
            q1 = result[col].quantile(0.25)
            q3 = result[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
        elif method == "zscore":
            mask = detect_outliers_zscore(result[col], threshold=zscore_threshold)
            mean = result[col].mean()
            std = result[col].std(ddof=0)
            lower = mean - zscore_threshold * std
            upper = mean + zscore_threshold * std
        else:
            raise ValueError(f"Неизвестный метод '{method}'. Ожидается 'iqr' или 'zscore'.")

        count = int(mask.sum())
        if count == 0:
            handled[col] = 0
            continue

        if strategy == "clip":
            result[col] = result[col].clip(lower=lower, upper=upper)
        elif strategy == "drop":
            result = result.loc[~mask].copy()
        else:
            raise ValueError(f"Неизвестная стратегия '{strategy}'. Ожидается 'clip' или 'drop'.")

        handled[col] = count

    logger.info(
        "[CLEANER] Выбросы (%s, %s): %s",
        method,
        strategy,
        {k: v for k, v in handled.items() if v > 0} or "не обнаружены",
    )
    return result, handled


def encode_categorical(
    df: pd.DataFrame,
    one_hot_cols: list[str] | None = None,
    label_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder], list[str]]:
    """Кодирует категориальные признаки методами One-Hot и Label Encoding.

    - Для **One-Hot Encoding** создаются бинарные колонки (исходная колонка сохраняется
      с суффиксом или заменяется — здесь создаются ``col_value`` через ``pd.get_dummies``).
    - Для **Label Encoding** рядом с исходной создается колонка ``<col>_encoded``.

    Args:
        df: Исходный DataFrame.
        one_hot_cols: Колонки с небольшим числом уникальных значений (например,
            ``primary_payment_type``).
        label_cols: Колонки с большим числом категорий (например,
            ``customer_state``, ``main_category``).

    Returns:
        Кортеж ``(DataFrame, словарь_LabelEncoder, список_новых_колонок)``.
    """
    result = df.copy()
    encoders: dict[str, LabelEncoder] = {}
    new_cols: list[str] = []

    if label_cols:
        for col in label_cols:
            if col not in result.columns:
                logger.warning("[CLEANER] Колонка '%s' не найдена для Label Encoding", col)
                continue
            encoder = LabelEncoder()
            encoded_name = f"{col}_encoded"
            result[encoded_name] = encoder.fit_transform(result[col].astype(str))
            encoders[col] = encoder
            new_cols.append(encoded_name)

    if one_hot_cols:
        existing_ohe = [c for c in one_hot_cols if c in result.columns]
        if existing_ohe:
            dummies = pd.get_dummies(
                result[existing_ohe],
                prefix=existing_ohe,
                dtype=int,
            )
            result = pd.concat([result, dummies], axis=1)
            new_cols.extend(dummies.columns.tolist())

    logger.info(
        "[CLEANER] Закодировано категориальных признаков (новых колонок=%d)",
        len(new_cols),
    )
    return result, encoders, new_cols


def scale_numeric_features(
    df: pd.DataFrame,
    columns: list[str],
    method: ScalerMethod = "standard",
) -> tuple[pd.DataFrame, Any, list[str]]:
    """Масштабирует числовые признаки (StandardScaler или MinMaxScaler).

    Создает новые колонки с суффиксом ``_scaled``, чтобы сохранить исходные
    величины в рублях/реалах/граммах для графиков и бизнес-отчетов.

    Args:
        df: Исходный DataFrame.
        columns: Числовые колонки для масштабирования.
        method: ``"standard"`` (Z-нормализация, mean=0, std=1) или
            ``"minmax"`` (диапазон [0, 1]).

    Returns:
        Кортеж ``(DataFrame, обученный_scaler, список_созданных_колонок)``.
    """
    result = df.copy()
    existing = [c for c in columns if c in result.columns]
    if not existing:
        logger.warning("[CLEANER] Нет подходящих колонок для масштабирования")
        return result, None, []

    if method == "standard":
        scaler: StandardScaler | MinMaxScaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Неизвестный метод масштабирования '{method}'. Ожидается 'standard' или 'minmax'.")

    scaled_values = scaler.fit_transform(result[existing].astype(float))
    scaled_cols = [f"{col}_scaled" for col in existing]
    for idx, scaled_col in enumerate(scaled_cols):
        result[scaled_col] = scaled_values[:, idx]

    logger.info(
        "[CLEANER] Масштабированы признаки (%s): %s",
        method,
        ", ".join(existing),
    )
    return result, scaler, scaled_cols


def engineer_olist_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создает полезные бизнес-признаки из дат заказа и доставки Olist.

    Добавляет:
    - ``purchase_year``, ``purchase_month``, ``purchase_dow`` — для временных рядов;
    - ``delivery_days`` — фактический срок доставки в днях;
    - ``is_delayed`` — бинарный флаг опоздания (1, если доставка позже обещанной).

    Args:
        df: DataFrame с колонками дат ``datetime64[ns]``.

    Returns:
        DataFrame с добавленными признаками.
    """
    result = df.copy()

    if "order_purchase_timestamp" in result.columns:
        ts = result["order_purchase_timestamp"]
        result["purchase_year"] = ts.dt.year
        result["purchase_month"] = ts.dt.month
        result["purchase_dow"] = ts.dt.dayofweek

    if {
        "order_purchase_timestamp",
        "order_delivered_customer_date",
    }.issubset(result.columns):
        delta = (
            result["order_delivered_customer_date"] - result["order_purchase_timestamp"]
        ).dt.total_seconds() / 86400.0
        result["delivery_days"] = delta.round(2)

    if {
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    }.issubset(result.columns):
        delivered = result["order_delivered_customer_date"]
        estimated = result["order_estimated_delivery_date"]
        result["is_delayed"] = np.where(
            delivered.notna() & estimated.notna(),
            (delivered > estimated).astype(int),
            np.nan,
        )

    logger.info("[CLEANER] Добавлены бизнес-признаки из дат (год/месяц/день недели/доставка)")
    return result


def clean_olist_pipeline(
    df: pd.DataFrame,
    missing_strategy: MissingStrategy = "median",
    outlier_method: OutlierMethod = "iqr",
    outlier_strategy: OutlierStrategy = "clip",
    scaler_method: ScalerMethod = "standard",
    save_output: bool = False,
    output_path: str | Path | None = None,
) -> tuple[pd.DataFrame, CleaningSummary]:
    """Запускает полный цикл очистки объединенной таблицы Olist.

    Args:
        df: Объединенный DataFrame из SQL-запроса ``sql/queries.sql``.
        missing_strategy: Стратегия заполнения числовых пропусков.
        outlier_method: Метод поиска выбросов (``"iqr"`` или ``"zscore"``).
        outlier_strategy: ``"clip"`` (ограничение) или ``"drop"`` (удаление).
        scaler_method: ``"standard"`` или ``"minmax"``.
        save_output: Сохранять ли очищенный CSV в ``data/processed/``.
        output_path: Необязательный путь для сохранения очищенного CSV.

    Returns:
        Кортеж ``(очищенный_DataFrame, CleaningSummary)``.
    """
    rows_before = len(df)

    # 1. Даты → datetime + производные признаки
    date_cols = [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    cleaned = convert_dates(df, date_cols)
    cleaned = engineer_olist_features(cleaned)

    # 2. Удаление дубликатов по order_id
    dup_subset = ["order_id"] if "order_id" in cleaned.columns else None
    cleaned, dups_removed = remove_duplicates(cleaned, subset=dup_subset)

    # 3. Пропущенные значения
    cleaned, filled_counts, dropped_missing = handle_missing_values(
        cleaned,
        numeric_strategy=missing_strategy,
        categorical_fill="unknown",
        drop_subset=["order_id"] if "order_id" in cleaned.columns else None,
    )

    # 4. Выбросы в ключевых денежных и весовых колонках
    outlier_cols = [
        c
        for c in [
            "items_price_total",
            "freight_total",
            "avg_product_weight_g",
            "total_payment_value",
        ]
        if c in cleaned.columns
    ]
    cleaned, outliers_handled = handle_outliers(
        cleaned,
        columns=outlier_cols,
        method=outlier_method,
        strategy=outlier_strategy,
    )

    # 5. Кодирование категорий (One-Hot + Label Encoding)
    cleaned, _, encoded_cols = encode_categorical(
        cleaned,
        one_hot_cols=["primary_payment_type"],
        label_cols=["customer_state", "main_category"],
    )

    # 6. Масштабирование числовых признаков
    scale_cols = [
        c
        for c in [
            "items_count",
            "items_price_total",
            "freight_total",
            "avg_product_weight_g",
            "total_payment_value",
        ]
        if c in cleaned.columns
    ]
    cleaned, _, scaled_cols = scale_numeric_features(
        cleaned, columns=scale_cols, method=scaler_method
    )

    if save_output:
        PATHS.ensure_dirs()
        target = Path(output_path) if output_path else PATHS.data_processed / "olist_cleaned.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(target, index=False)
        logger.info("[CLEANER] Очищенные данные сохранены: %s (%d строк)", target, len(cleaned))

    summary = CleaningSummary(
        rows_before=rows_before,
        rows_after=len(cleaned),
        duplicates_removed=dups_removed,
        missing_filled=filled_counts,
        rows_dropped_missing=dropped_missing,
        outliers_handled=outliers_handled,
        datetime_columns_converted=[c for c in date_cols if c in cleaned.columns],
        encoded_columns=encoded_cols,
        scaled_columns=scaled_cols,
    )
    return cleaned, summary
