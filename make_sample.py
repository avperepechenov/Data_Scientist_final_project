#!/usr/bin/env python3
"""Собирает маленький сэмпл из локальных CSV Olist для репозитория.

Кладёт первые N строк каждой таблицы в data/raw/sample/ и печатает,
сколько получилось и сколько весит. Запускать из корня проекта:

    python make_sample.py
    python make_sample.py --rows 300
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

DEFAULT_SRC = Path("data/raw")
DEFAULT_DST = Path("data/raw/sample")


def sample_file(src: Path, dst: Path, rows: int) -> tuple[int, int]:
    """Копирует header и первые `rows` строк. Возвращает (строк, байт)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("r", encoding="utf-8", newline="") as fin, \
            dst.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        try:
            header = next(reader)
        except StopIteration:
            return 0, 0
        writer.writerow(header)
        written = 0
        for row in reader:
            if written >= rows:
                break
            writer.writerow(row)
            written += 1
    return written, dst.stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser(description="Сделать сэмпл CSV для репозитория")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help="папка с исходными CSV")
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST, help="куда класть сэмпл")
    ap.add_argument("--rows", type=int, default=200, help="строк на файл (по умолчанию 200)")
    args = ap.parse_args()

    if not args.src.is_dir():
        print(f"Нет папки {args.src}. Запусти из корня проекта.", file=sys.stderr)
        return 1

    files = sorted(p for p in args.src.glob("*.csv") if p.is_file())
    if not files:
        print(f"В {args.src} нет CSV-файлов.", file=sys.stderr)
        return 1

    total_rows = total_bytes = 0
    for path in files:
        rows, size = sample_file(path, args.dst / path.name, args.rows)
        total_rows += rows
        total_bytes += size
        print(f"{path.name:45s} {rows:5d} строк  {size/1024:8.1f} КБ")

    print(f"\nИтого: {len(files)} файлов, {total_rows} строк, {total_bytes/1024/1024:.2f} МБ")
    print(f"Сэмпл лежит в {args.dst}")
    print("Теперь убери эту папку из .gitignore и закоммить её.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
