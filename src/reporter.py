"""Модуль отчетности: графики (Matplotlib, Seaborn, Plotly), PDF, Excel и SMTP."""

from __future__ import annotations

import mimetypes
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import matplotlib

# Безголовый бэкенд, чтобы графики сохранялись в файлы без всплывающих окон
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from openpyxl.styles import Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.analyzer import ModelResult, TimeSeriesResult
from src.config import PATHS
from src.logger import get_logger

logger = get_logger(__name__)


def _register_cyrillic_font() -> str:
    """Регистрирует TTF-шрифт с поддержкой кириллицы для ReportLab.

    Ищет ``DejaVuSans.ttf`` внутри установленного ``matplotlib`` (работает
    одинаково на Windows, Linux и в Google Colab), либо ``Arial`` в Windows.

    Returns:
        Имя зарегистрированного шрифта для стилей ReportLab.
    """
    font_name = "CyrillicSans"
    if font_name in pdfmetrics.getRegisteredFontNames():
        return font_name

    candidates: list[Path] = []
    # 1. Шрифт DejaVuSans из комплекта matplotlib (есть везде)
    mpl_font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    candidates.append(mpl_font)
    # 2. Системные шрифты Windows / Linux
    candidates.extend(
        [
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
    )

    for path in candidates:
        if path.exists():
            pdfmetrics.registerFont(TTFont(font_name, str(path)))
            logger.info("[REPORTER] Зарегистрирован шрифт PDF: %s", path)
            return font_name

    logger.warning("[REPORTER] Шрифт с кириллицей не найден, используется Helvetica")
    return "Helvetica"


def plot_time_series_matplotlib(
    ts_result: TimeSeriesResult,
    output_path: str | Path | None = None,
) -> Path:
    """Строит 4-панельный график декомпозиции временного ряда (Matplotlib).

    Args:
        ts_result: Результат работы :func:`src.analyzer.analyze_time_series`.
        output_path: Путь сохранения PNG.

    Returns:
        Путь к сохраненному PNG-файлу.
    """
    PATHS.ensure_dirs()
    target = Path(output_path) if output_path else PATHS.reports_dir / "timeseries_decomposition.png"
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(
        "Декомпозиция дневной выручки Olist (BRL)", fontsize=14, fontweight="bold"
    )

    axes[0].plot(ts_result.daily_series.index, ts_result.daily_series.values, color="#1f77b4", lw=1.0)
    axes[0].set_ylabel("Факт (BRL)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(ts_result.trend.index, ts_result.trend.values, color="#d62728", lw=1.5)
    axes[1].set_ylabel("Тренд")
    axes[1].grid(alpha=0.3)

    axes[2].plot(ts_result.seasonal.index, ts_result.seasonal.values, color="#2ca02c", lw=0.9)
    axes[2].set_ylabel("Сезонность")
    axes[2].grid(alpha=0.3)

    axes[3].plot(ts_result.residual.index, ts_result.residual.values, color="#7f7f7f", lw=0.8)
    axes[3].axhline(0, color="black", lw=0.7, linestyle="--")
    axes[3].set_ylabel("Остатки")
    axes[3].set_xlabel("Дата")
    axes[3].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(target, dpi=150)
    plt.close(fig)

    logger.info("[REPORTER] Сохранен график Matplotlib: %s", target)
    return target


def plot_eda_seaborn(
    df: pd.DataFrame,
    output_path: str | Path | None = None,
) -> Path:
    """Строит сводный график распределений и топ-штатов по выручке (Seaborn).

    Args:
        df: Очищенный DataFrame заказов Olist.
        output_path: Путь сохранения PNG.

    Returns:
        Путь к сохраненному PNG-файлу.
    """
    PATHS.ensure_dirs()
    target = Path(output_path) if output_path else PATHS.reports_dir / "eda_distributions.png"
    target.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Левый график: распределение стоимости доставки
    if "freight_total" in df.columns:
        sns.histplot(
            df["freight_total"].dropna(),
            bins=35,
            kde=True,
            color="#3b82f6",
            ax=axes[0],
        )
        axes[0].set_title("Распределение стоимости доставки (BRL)")
        axes[0].set_xlabel("Стоимость доставки (BRL)")
        axes[0].set_ylabel("Количество заказов")

    # Правый график: топ-10 штатов по суммарной выручке
    if {"customer_state", "total_payment_value"}.issubset(df.columns):
        top_states = (
            df.groupby("customer_state", as_index=False)["total_payment_value"]
            .sum()
            .sort_values("total_payment_value", ascending=False)
            .head(10)
        )
        sns.barplot(
            data=top_states,
            x="customer_state",
            y="total_payment_value",
            color="#10b981",
            ax=axes[1],
        )
        axes[1].set_title("Топ-10 штатов по выручке (BRL)")
        axes[1].set_xlabel("Штат")
        axes[1].set_ylabel("Суммарная выручка (BRL)")

    plt.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)

    logger.info("[REPORTER] Сохранен график Seaborn: %s", target)
    return target


def plot_revenue_plotly(
    ts_result: TimeSeriesResult,
    output_path: str | Path | None = None,
) -> Path:
    """Строит интерактивный HTML-график дневной выручки с аномальными днями (Plotly).

    Args:
        ts_result: Результат декомпозиции временного ряда.
        output_path: Путь сохранения HTML.

    Returns:
        Путь к интерактивному HTML-файлу.
    """
    PATHS.ensure_dirs()
    target = Path(output_path) if output_path else PATHS.reports_dir / "revenue_interactive.html"
    target.parent.mkdir(parents=True, exist_ok=True)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts_result.daily_series.index,
            y=ts_result.daily_series.values,
            mode="lines",
            name="Дневная выручка (BRL)",
            line=dict(color="#2563eb", width=1.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts_result.trend.index,
            y=ts_result.trend.values,
            mode="lines",
            name="Тренд",
            line=dict(color="#dc2626", width=2.2),
        )
    )

    # Подсветка аномальных дней (например, Черная пятница)
    if ts_result.anomalous_dates:
        anom_idx = pd.to_datetime(ts_result.anomalous_dates)
        anom_vals = ts_result.daily_series.reindex(anom_idx).dropna()
        if not anom_vals.empty:
            fig.add_trace(
                go.Scatter(
                    x=anom_vals.index,
                    y=anom_vals.values,
                    mode="markers",
                    name="Аномальные дни (Z-score > 3)",
                    marker=dict(color="#f59e0b", size=9, symbol="diamond"),
                )
            )

    fig.update_layout(
        title="Интерактивная динамика выручки Olist (BRL)",
        xaxis_title="Дата",
        yaxis_title="Выручка (BRL)",
        template="plotly_white",
        hovermode="x unified",
    )
    fig.write_html(str(target), include_plotlyjs="cdn")

    logger.info("[REPORTER] Сохранен интерактивный график Plotly: %s", target)
    return target


def generate_text_summary(
    df: pd.DataFrame,
    ts_result: TimeSeriesResult,
    model_results: list[ModelResult],
) -> str:
    """Формирует текстовую аналитическую сводку с ключевыми KPI и метриками ML.

    Args:
        df: Очищенный DataFrame заказов.
        ts_result: Результат анализа временного ряда.
        model_results: Список результатов обученных ML-моделей.

    Returns:
        Готовый многострочный текст отчета.
    """
    total_orders = len(df)
    total_revenue = float(df["total_payment_value"].sum()) if "total_payment_value" in df.columns else 0.0
    avg_order = float(df["total_payment_value"].mean()) if "total_payment_value" in df.columns else 0.0
    peak_date = ts_result.daily_series.idxmax().strftime("%Y-%m-%d")
    peak_value = float(ts_result.daily_series.max())

    lines = [
        "=== АНАЛИТИЧЕСКИЙ ОТЧЕТ OLIST E-COMMERCE ===",
        f"Обработано заказов: {total_orders:,}".replace(",", " "),
        f"Суммарная выручка (после clip): {total_revenue:,.2f} BRL".replace(",", " "),
        f"Средний чек заказа: {avg_order:,.2f} BRL".replace(",", " "),
        f"Пиковый день продаж: {peak_date} ({peak_value:,.2f} BRL)".replace(",", " "),
        f"Аномальных дней (Z-score > 3): {len(ts_result.anomalous_dates)}",
        "",
        "Метрики ML-моделей:",
    ]
    for res in model_results:
        metrics_str = ", ".join(f"{k}={v}" for k, v in res.metrics.items())
        lines.append(f"- {res.model_name} ({res.target}): {metrics_str}")

    return "\n".join(lines)


def generate_excel_report(
    df: pd.DataFrame,
    stats_df: pd.DataFrame,
    ts_result: TimeSeriesResult,
    model_results: list[ModelResult],
    output_path: str | Path | None = None,
) -> Path:
    """Создает форматированный многолистовой отчет Excel (openpyxl).

    Листы книги:
    - ``Summary`` — ключевые KPI и метрики ML-моделей;
    - ``Statistics`` — описательные статистики;
    - ``Top_States`` — выручка и число заказов по штатам;
    - ``Daily_Revenue`` — дневная выручка.

    Args:
        df: Очищенный DataFrame заказов.
        stats_df: Таблица базовых статистик.
        ts_result: Результат декомпозиции временного ряда.
        model_results: Результаты ML-моделей.
        output_path: Путь к ``.xlsx`` файлу.

    Returns:
        Путь к созданному Excel-файлу.
    """
    PATHS.ensure_dirs()
    target = Path(output_path) if output_path else PATHS.reports_dir / "olist_report.xlsx"
    target.parent.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = [
        {"Метрика": "Обработано заказов", "Значение": len(df)},
        {
            "Метрика": "Суммарная выручка (BRL)",
            "Значение": round(float(df["total_payment_value"].sum()), 2)
            if "total_payment_value" in df.columns
            else 0.0,
        },
        {
            "Метрика": "Средний чек (BRL)",
            "Значение": round(float(df["total_payment_value"].mean()), 2)
            if "total_payment_value" in df.columns
            else 0.0,
        },
        {
            "Метрика": "Пиковый день продаж",
            "Значение": ts_result.daily_series.idxmax().strftime("%Y-%m-%d"),
        },
        {
            "Метрика": "Выручка в пиковый день (BRL)",
            "Значение": round(float(ts_result.daily_series.max()), 2),
        },
        {"Метрика": "Аномальных дней", "Значение": len(ts_result.anomalous_dates)},
    ]
    for res in model_results:
        for metric_name, metric_val in res.metrics.items():
            summary_rows.append(
                {
                    "Метрика": f"{res.model_name} ({res.target}) — {metric_name}",
                    "Значение": metric_val,
                }
            )
    summary_df = pd.DataFrame(summary_rows)

    if {"customer_state", "total_payment_value"}.issubset(df.columns):
        top_states_df = (
            df.groupby("customer_state", as_index=False)
            .agg(
                orders_count=("order_id", "count"),
                total_revenue=("total_payment_value", "sum"),
                avg_check=("total_payment_value", "mean"),
            )
            .sort_values("total_revenue", ascending=False)
            .round(2)
        )
    else:
        top_states_df = pd.DataFrame()

    daily_df = ts_result.daily_series.reset_index()
    daily_df.columns = ["date", "daily_revenue_brl"]
    daily_df["date"] = daily_df["date"].dt.strftime("%Y-%m-%d")

    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        stats_df.reset_index().to_excel(writer, sheet_name="Statistics", index=False)
        if not top_states_df.empty:
            top_states_df.to_excel(writer, sheet_name="Top_States", index=False)
        daily_df.to_excel(writer, sheet_name="Daily_Revenue", index=False)

        # Простое оформление заголовков и автоподбор ширины колонок
        header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for sheet in writer.book.worksheets:
            for cell in sheet[1]:
                cell.fill = header_fill
                cell.font = header_font
            for col_cells in sheet.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells)
                sheet.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 48)

    logger.info("[REPORTER] Сохранен Excel-отчет: %s", target)
    return target


def generate_pdf_report(
    summary_text: str,
    stats_df: pd.DataFrame,
    model_results: list[ModelResult],
    chart_paths: list[Path],
    output_path: str | Path | None = None,
) -> Path:
    """Генерирует PDF-отчет с кириллицей, таблицами и графиками (ReportLab).

    Args:
        summary_text: Текстовая сводка ключевых показателей.
        stats_df: Таблица описательных статистик.
        model_results: Результаты ML-моделей.
        chart_paths: Список путей к PNG-графикам для вставки в PDF.
        output_path: Путь сохранения PDF.

    Returns:
        Путь к созданному PDF-файлу.
    """
    PATHS.ensure_dirs()
    target = Path(output_path) if output_path else PATHS.reports_dir / "olist_report.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)

    font_name = _register_cyrillic_font()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CyrTitle",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=16,
        spaceAfter=10,
    )
    heading_style = ParagraphStyle(
        "CyrHeading",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=12,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "CyrBody",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=13,
    )

    doc = SimpleDocTemplate(
        str(target),
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    story: list[Any] = [
        Paragraph("Итоговый аналитический отчет: Olist E-Commerce", title_style),
        Paragraph("1. Ключевые показатели", heading_style),
    ]

    for line in summary_text.splitlines():
        if line.strip():
            story.append(Paragraph(line, body_style))

    # Таблица базовых статистик
    if not stats_df.empty:
        story.append(Spacer(1, 0.35 * cm))
        story.append(Paragraph("2. Базовые статистики", heading_style))
        table_data = [["Признак", "Кол-во", "Среднее", "Медиана", "Мода", "Std"]]
        for col_name, row in stats_df.iterrows():
            table_data.append(
                [
                    str(col_name),
                    str(int(row["count"])),
                    f"{row['mean']:.2f}",
                    f"{row['median']:.2f}",
                    f"{row['mode']:.2f}",
                    f"{row['std']:.2f}",
                ]
            )
        t = Table(table_data, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), font_name),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t)

    # Таблица метрик ML
    if model_results:
        story.append(Spacer(1, 0.35 * cm))
        story.append(Paragraph("3. Метрики качества ML-моделей", heading_style))
        cell_style = ParagraphStyle(
            "CyrTableCell",
            parent=styles["Normal"],
            fontName=font_name,
            fontSize=8,
            leading=11,
        )
        ml_data = [["Модель", "Целевая переменная", "Метрики"]]
        for res in model_results:
            metrics_str = ", ".join(f"{k}: {v}" for k, v in res.metrics.items())
            ml_data.append([
                Paragraph(res.model_name, cell_style),
                Paragraph(res.target, cell_style),
                Paragraph(metrics_str, cell_style),
            ])
        ml_table = Table(ml_data, colWidths=[4.6 * cm, 3.4 * cm, 9.6 * cm])
        ml_table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), font_name),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#065F46")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ml_table)

    # Графики
    existing_charts = [p for p in chart_paths if Path(p).exists()]
    if existing_charts:
        story.append(Spacer(1, 0.4 * cm))
        story.append(Paragraph("4. Визуализации", heading_style))
        for chart_path in existing_charts:
            img = RLImage(str(chart_path), width=17.2 * cm, height=8.2 * cm, kind="proportional")
            story.append(img)
            story.append(Spacer(1, 0.3 * cm))

    doc.build(story)
    logger.info("[REPORTER] Сохранен PDF-отчет: %s", target)
    return target


def send_report_email(
    subject: str,
    body: str,
    attachments: list[Path] | None = None,
    receiver: str | None = None,
    dry_run: bool | None = None,
) -> bool:
    """Отправляет сформированные отчеты по электронной почте через SMTP.

    Параметры берутся из переменных окружения ``.env``:
    ``SMTP_HOST``, ``SMTP_PORT``, ``SMTP_USER``, ``SMTP_PASSWORD``,
    ``SMTP_RECEIVER``, ``SMTP_DRY_RUN``.

    Если включен режим ``SMTP_DRY_RUN=true`` (по умолчанию), реальное письмо
    не отправляется — в лог пишется подробная имитация отправки.

    Args:
        subject: Тема письма.
        body: Текст письма.
        attachments: Список файлов для вложения (PDF, Excel, HTML).
        receiver: Адрес получателя (переопределяет ``SMTP_RECEIVER``).
        dry_run: Явное включение/выключение тестового режима.

    Returns:
        ``True``, если отправка (или симуляция dry-run) прошла успешно.
    """
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "")
    smtp_password = os.getenv("SMTP_PASSWORD", "")
    target_email = receiver or os.getenv("SMTP_RECEIVER", "")
    is_dry_run = (
        dry_run
        if dry_run is not None
        else os.getenv("SMTP_DRY_RUN", "true").strip().lower() in ("1", "true", "yes")
    )

    files = [Path(p) for p in (attachments or []) if Path(p).exists()]

    if is_dry_run:
        logger.info(
            "[REPORTER][DRY_RUN] Письмо НЕ отправлено (тестовый режим). "
            "Кому: %s | Тема: '%s' | Вложения: %s",
            target_email or "не указан",
            subject,
            [f.name for f in files],
        )
        return True

    if not all([smtp_user, smtp_password, target_email]):
        raise ValueError(
            "Для реальной отправки email заполните SMTP_USER, SMTP_PASSWORD и SMTP_RECEIVER в .env"
        )

    msg = EmailMessage()
    msg["From"] = smtp_user
    msg["To"] = target_email
    msg["Subject"] = subject
    msg.set_content(body)

    for file_path in files:
        mime_type, _ = mimetypes.guess_type(str(file_path))
        maintype, subtype = (mime_type or "application/octet-stream").split("/", 1)
        msg.add_attachment(
            file_path.read_bytes(),
            maintype=maintype,
            subtype=subtype,
            filename=file_path.name,
        )

    with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.send_message(msg)

    logger.info(
        "[REPORTER] Email успешно отправлен на %s (вложений: %d)",
        target_email,
        len(files),
    )
    return True
