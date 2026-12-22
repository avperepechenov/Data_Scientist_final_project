#!/usr/bin/env python3
"""Скачивает датасет Olist в data/raw.

Нужен бесплатный аккаунт Kaggle и API-токен:
  1. kaggle.com -> Settings -> API -> Create New Token (скачается kaggle.json)
  2. положить его в ~/.kaggle/kaggle.json (Windows: C:\\Users\\<имя>\\.kaggle\\kaggle.json)
  3. pip install kaggle

Запуск из корня проекта:
    python scripts/download_data.py
    python scripts/download_data.py --sample     # только сэмпл, без скачивания
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "olistbr/brazilian-ecommerce"
RAW = Path("data/raw")
SAMPLE = RAW / "sample"


def have_kaggle() -> bool:
    if shutil.which("kaggle"):
        return True
    try:
        import kaggle  # noqa: F401
        return True
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=RAW)
    ap.add_argument("--sample", action="store_true",
                    help="не скачивать, только разложить сэмпл как рабочие данные")
    args = ap.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)

    if args.sample:
        if not SAMPLE.is_dir():
            print(f"Нет папки {SAMPLE}. Сначала собери сэмпл: python make_sample.py", file=sys.stderr)
            return 1
        copied = skipped = 0
        for f in SAMPLE.glob("*.csv"):
            target = args.dest / f.name
            if target.exists() and target.stat().st_size > f.stat().st_size:
                print(f"Пропускаю {target.name}: там уже лежит полный файл")
                skipped += 1
                continue
            shutil.copy2(f, target)
            copied += 1
        print(f"Скопировал {copied} файлов из {SAMPLE} в {args.dest}" + (f", пропустил {skipped}" if skipped else ""))
        return 0

    if not have_kaggle():
        print("Пакет kaggle не установлен.\n"
              "  pip install kaggle\n"
              "и положи kaggle.json в ~/.kaggle/ (инструкция в шапке файла).", file=sys.stderr)
        return 1

    cmd = [sys.executable, "-m", "kaggle", "datasets", "download",
           "-d", DATASET, "-p", str(args.dest), "--unzip"]
    print("Запускаю:", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("\nНе получилось. Проверь kaggle.json и что датасет доступен без принятия правил.", file=sys.stderr)
        return result.returncode

    csvs = sorted(args.dest.glob("*.csv"))
    print(f"\nГотово: {len(csvs)} CSV в {args.dest}")
    for f in csvs:
        print(f"  {f.name:45s} {f.stat().st_size/1024/1024:6.1f} МБ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
