#!/usr/bin/env python3
"""Показывает расхождение между sql/init_schema.sql и тем, что пишет src/db_exporter.py.

Запуск из корня проекта:

    python check_schema.py

Скрипт ничего не меняет: работает на базе в памяти.
"""
from __future__ import annotations

import pathlib
import sqlite3
import sys

SCHEMA = pathlib.Path("sql/init_schema.sql")

# Ровно те колонки, которые db_exporter.save_analysis_run() кладёт в analysis_runs
CODE_COLS = [
    "run_timestamp",
    "rows_processed",
    "total_revenue_brl",
    "avg_order_brl",
    "peak_date",
    "peak_revenue_brl",
    "anomalous_days_count",
    "metrics_json",
]

# DDL из ensure_results_tables() — то, что код создаёт сам, если таблицы нет
CODE_DDL = """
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
"""

ROW = ("2026-12-21T00:00:00+00:00", 99441, 13254211.0, 133.4,
       "2017-11-24", 149982.0, 12, '{"reg:freight": {"rmse": 5.06}}')


def cols(conn: sqlite3.Connection, table: str = "analysis_runs") -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def scenario(title: str, use_file_schema: bool) -> bool:
    conn = sqlite3.connect(":memory:")
    if use_file_schema:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    else:
        conn.execute(CODE_DDL)

    print(title)
    print("  колонки в базе:", ", ".join(cols(conn)) or "—")

    placeholders = ", ".join("?" * len(CODE_COLS))
    sql = f"INSERT INTO analysis_runs ({', '.join(CODE_COLS)}) VALUES ({placeholders})"
    try:
        conn.execute(sql, ROW)
        print("  запись строки из db_exporter: OK\n")
        return True
    except sqlite3.Error as exc:
        print(f"  запись строки из db_exporter: ОШИБКА — {exc}\n")
        return False


def main() -> int:
    if not SCHEMA.exists():
        print(f"Нет файла {SCHEMA}. Запусти из корня проекта.", file=sys.stderr)
        return 1

    print("Сравниваем, что объявляет sql/init_schema.sql и что реально пишет код.\n")

    ok_with = scenario("1) Как велит README: сначала применили sql/init_schema.sql", True)
    ok_without = scenario("2) Как идёт пайплайн сейчас: схему не применяли, таблицу создал код", False)

    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    in_schema = set(cols(conn))
    in_code = set(CODE_COLS)

    print("Чего не хватает в sql/init_schema.sql:")
    for c in [c for c in CODE_COLS if c not in in_schema]:
        print(f"  - {c}")
    extra = sorted(in_schema - in_code)
    if extra:
        print("Лишние колонки в схеме (код их не пишет):")
        for c in extra:
            print(f"  - {c}")

    print()
    if not ok_with and ok_without:
        print("Итог: с применённой схемой запись падает, без схемы всё работает.")
        print("Значит, README и код расходятся. Пока схему не применяют — баг не виден.")
    elif ok_with and ok_without:
        print("Итог: обе схемы совместимы.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
