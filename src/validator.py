"""Модуль валидации данных: дубликаты, пропуски, типы и выбросы (IQR, Z-score)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    """Структурированный отчет о результатах валидации набора данных."""

    dataset_name: str
    row_count: int
    column_count: int
    duplicate_rows: int
    missing_values: dict[str, int] = field(default_factory=dict)
    missing_pct: dict[str, float] = field(default_factory=dict)
    dtypes: dict[str, str] = field(default_factory=dict)
    dtype_issues: list[str] = field(default_factory=list)
    outliers_iqr: dict[str, int] = field(default_factory=dict)
    outliers_zscore: dict[str, int] = field(default_factory=dict)

    @property
    def has_issues(self) -> bool:
        """Возвращает ``True``, если найдены дубликаты, пропуски, ошибки типов или выбросы."""
        return any(
            [
                self.duplicate_rows > 0,
                bool(self.missing_values),
                bool(self.dtype_issues),
                any(count > 0 for count in self.outliers_iqr.values()),
                any(count > 0 for count in self.outliers_zscore.values()),
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        """Преобразует отчет в словарь для логирования, JSON или сохранения в БД."""
        return asdict(self)


def detect_outliers_iqr(
    series: pd.Series,
    multiplier: float = 1.5,
) -> pd.Series:
    """Определяет выбросы в числовом столбце методом межквартильного размаха (IQR).

    Значение считается выбросом, если оно меньше ``Q1 - multiplier * IQR``
    или больше ``Q3 + multiplier * IQR``.

    Args:
        series: Числовой pandas Series.
        multiplier: Коэффициент размаха (стандартно ``1.5``).

    Returns:
        Булева маска ``pd.Series``, где ``True`` означает выброс.
    """
    clean = pd.to_numeric(series, errors="coerce")
    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1

    if pd.isna(iqr) or iqr == 0:
        return pd.Series(False, index=series.index)

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (clean < lower) | (clean > upper)


def detect_outliers_zscore(
    series: pd.Series,
    threshold: float = 3.0,
) -> pd.Series:
    """Определяет выбросы в числовом столбце методом Z-score.

    Значение считается выбросом, если ``|(x - mean) / std| > threshold``.

    Args:
        series: Числовой pandas Series.
        threshold: Порог абсолютного значения Z-оценки (по умолчанию ``3.0``).

    Returns:
        Булева маска ``pd.Series``, где ``True`` означает выброс.
    """
    clean = pd.to_numeric(series, errors="coerce")
    std = clean.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(False, index=series.index)

    z_scores = (clean - clean.mean()) / std
    return z_scores.abs() > threshold


def validate_dataframe(
    df: pd.DataFrame,
    dataset_name: str = "dataset",
    expected_dtypes: dict[str, str] | None = None,
    numeric_cols: list[str] | None = None,
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
    subset_duplicates: list[str] | None = None,
) -> ValidationReport:
    """Выполняет комплексную валидацию DataFrame и логирует результаты.

    Проверяет:
    1. Количество дублирующихся строк.
    2. Количество и процент пропущенных значений по каждой колонке.
    3. Фактические и ожидаемые типы данных.
    4. Выбросы в числовых колонках методами IQR и Z-score.

    Args:
        df: Проверяемый DataFrame.
        dataset_name: Название набора данных для отчета и логов.
        expected_dtypes: Словарь ``{колонка: ожидаемый_префикс_dtype}``,
            например ``{"price": "float", "order_id": "object"}``.
        numeric_cols: Явный список числовых колонок для поиска выбросов.
            Если ``None``, выбираются все числовые колонки автоматически.
        iqr_multiplier: Множитель для метода IQR (по умолчанию ``1.5``).
        zscore_threshold: Порог для метода Z-score (по умолчанию ``3.0``).
        subset_duplicates: Колонки, по которым искать дубликаты.

    Returns:
        Экземпляр :class:`ValidationReport`.

    Example:
        >>> report = validate_dataframe(orders_df, dataset_name="orders")
        >>> print(report.duplicate_rows, report.missing_values)
    """
    row_count, col_count = df.shape

    # 1. Дубликаты
    duplicate_rows = int(df.duplicated(subset=subset_duplicates).sum())

    # 2. Пропущенные значения
    missing_raw = df.isna().sum()
    missing_values = {
        col: int(cnt) for col, cnt in missing_raw.items() if cnt > 0
    }
    missing_pct = {
        col: round((cnt / row_count) * 100, 2) if row_count > 0 else 0.0
        for col, cnt in missing_values.items()
    }

    # 3. Типы данных
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    dtype_issues: list[str] = []
    if expected_dtypes:
        for col, expected_prefix in expected_dtypes.items():
            if col not in df.columns:
                dtype_issues.append(f"Отсутствует ожидаемая колонка '{col}'")
                continue
            actual = str(df[col].dtype)
            if not actual.startswith(expected_prefix):
                dtype_issues.append(
                    f"Колонка '{col}': ожидался тип '{expected_prefix}*', "
                    f"фактический '{actual}'"
                )

    # 4. Выбросы (IQR и Z-score)
    target_num_cols = (
        numeric_cols
        if numeric_cols is not None
        else df.select_dtypes(include=[np.number]).columns.tolist()
    )
    outliers_iqr: dict[str, int] = {}
    outliers_zscore: dict[str, int] = {}
    for col in target_num_cols:
        if col not in df.columns:
            continue
        outliers_iqr[col] = int(
            detect_outliers_iqr(df[col], multiplier=iqr_multiplier).sum()
        )
        outliers_zscore[col] = int(
            detect_outliers_zscore(df[col], threshold=zscore_threshold).sum()
        )

    report = ValidationReport(
        dataset_name=dataset_name,
        row_count=row_count,
        column_count=col_count,
        duplicate_rows=duplicate_rows,
        missing_values=missing_values,
        missing_pct=missing_pct,
        dtypes=dtypes,
        dtype_issues=dtype_issues,
        outliers_iqr=outliers_iqr,
        outliers_zscore=outliers_zscore,
    )

    _log_validation_report(report)
    return report


def _log_validation_report(report: ValidationReport) -> None:
    """Записывает подробную сводку валидации в лог."""
    logger.info(
        "[VALIDATOR] '%s': строк=%d, колонок=%d, дубликатов=%d",
        report.dataset_name,
        report.row_count,
        report.column_count,
        report.duplicate_rows,
    )
    if report.missing_values:
        formatted = ", ".join(
            f"{col}: {cnt} ({report.missing_pct[col]}%)"
            for col, cnt in report.missing_values.items()
        )
        logger.warning("[VALIDATOR] Пропуски в '%s': %s", report.dataset_name, formatted)
    else:
        logger.info("[VALIDATOR] Пропуски в '%s' отсутствуют", report.dataset_name)

    for issue in report.dtype_issues:
        logger.warning("[VALIDATOR] Тип данных в '%s': %s", report.dataset_name, issue)

    iqr_nonzero = {k: v for k, v in report.outliers_iqr.items() if v > 0}
    if iqr_nonzero:
        logger.warning(
            "[VALIDATOR] Выбросы IQR в '%s': %s", report.dataset_name, iqr_nonzero
        )

    z_nonzero = {k: v for k, v in report.outliers_zscore.items() if v > 0}
    if z_nonzero:
        logger.warning(
            "[VALIDATOR] Выбросы Z-score в '%s': %s", report.dataset_name, z_nonzero
        )
