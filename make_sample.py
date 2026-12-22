#!/usr/bin/env python3
"""Собирает маленький сэмпл из локальных CSV Olist для репозитория.

Сэмпл собирается по заказам: берём N заказов и оставляем в остальных таблицах
только те строки, которые к ним относятся. Если резать каждый файл отдельно по
первым строкам, JOIN в sql/queries.sql не находит связей и пайплайн получает
пустую витрину.

Кладёт результат в data/raw/sample/ и печатает, сколько получилось и сколько
весит. Запускать из корня проекта:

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

ORDERS = "olist_orders_dataset.csv"
CUSTOMERS = "olist_customers_dataset.csv"
ITEMS = "olist_order_items_dataset.csv"
PAYMENTS = "olist_order_payments_dataset.csv"
REVIEWS = "olist_order_reviews_dataset.csv"
PRODUCTS = "olist_products_dataset.csv"
SELLERS = "olist_sellers_dataset.csv"


def read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Читает CSV в список словарей, сохраняя порядок колонок.

    Args:
        path: Путь к CSV-файлу.

    Returns:
        Кортеж ``(заголовок, строки)``.
    """
    with path.open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin)
        rows = list(reader)
        header = list(reader.fieldnames or [])
    return header, rows


def write_table(path: Path, header: list[str], rows: list[dict[str, str]]) -> int:
    """Пишет строки в CSV с тем же заголовком.

    Args:
        path: Куда сохранить файл.
        header: Список колонок в исходном порядке.
        rows: Строки для записи.

    Returns:
        Количество записанных строк.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def pick_every(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    """Берёт ``count`` строк, равномерно распределенных по всему файлу.

    Равномерная выборка, а не первые строки: так в сэмпл попадают заказы за
    весь период датасета, иначе временной ряд получается из одного месяца.

    Args:
        rows: Все строки таблицы.
        count: Сколько строк нужно.

    Returns:
        Список выбранных строк.
    """
    if len(rows) <= count:
        return list(rows)
    step = len(rows) / count
    return [rows[int(i * step)] for i in range(count)]


def filter_by(
    rows: list[dict[str, str]], key: str, allowed: set[str]
) -> list[dict[str, str]]:
    """Оставляет строки, у которых значение в колонке ``key`` есть в ``allowed``.

    Args:
        rows: Все строки таблицы.
        key: Колонка-ключ (например, ``order_id``).
        allowed: Допустимые значения ключа.

    Returns:
        Отфильтрованные строки.
    """
    return [row for row in rows if row.get(key) in allowed]


def main() -> int:
    ap = argparse.ArgumentParser(description="Сделать сэмпл CSV для репозитория")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help="папка с исходными CSV")
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST, help="куда класть сэмпл")
    ap.add_argument("--rows", type=int, default=200, help="заказов в сэмпле (по умолчанию 200)")
    args = ap.parse_args()

    if not args.src.is_dir():
        print(f"Нет папки {args.src}. Запусти из корня проекта.", file=sys.stderr)
        return 1

    orders_path = args.src / ORDERS
    if not orders_path.exists():
        print(f"Нет файла {orders_path}. Сначала скачай датасет.", file=sys.stderr)
        return 1

    # 1. Заказы: равномерная выборка по всему файлу
    orders_header, all_orders = read_table(orders_path)
    picked_orders = pick_every(all_orders, args.rows)

    # 2. Покупатели: только те, на которых ссылаются выбранные заказы.
    #    Заказы без покупателя выбрасываем, иначе INNER JOIN в queries.sql
    #    молча теряет строки.
    customers_header, all_customers = read_table(args.src / CUSTOMERS)
    known_customers = {row["customer_id"] for row in all_customers}
    picked_orders = [
        row for row in picked_orders if row.get("customer_id") in known_customers
    ]
    order_ids = {row["order_id"] for row in picked_orders}
    customer_ids = {row["customer_id"] for row in picked_orders}
    picked_customers = filter_by(all_customers, "customer_id", customer_ids)

    # 3. Позиции заказов, платежи и отзывы: по выбранным заказам
    items_header, all_items = read_table(args.src / ITEMS)
    picked_items = filter_by(all_items, "order_id", order_ids)
    product_ids = {row["product_id"] for row in picked_items}
    seller_ids = {row["seller_id"] for row in picked_items}

    payments_header, all_payments = read_table(args.src / PAYMENTS)
    picked_payments = filter_by(all_payments, "order_id", order_ids)

    tables: dict[str, tuple[list[str], list[dict[str, str]]]] = {
        ORDERS: (orders_header, picked_orders),
        CUSTOMERS: (customers_header, picked_customers),
        ITEMS: (items_header, picked_items),
        PAYMENTS: (payments_header, picked_payments),
    }

    reviews_path = args.src / REVIEWS
    if reviews_path.exists():
        reviews_header, all_reviews = read_table(reviews_path)
        tables[REVIEWS] = (reviews_header, filter_by(all_reviews, "order_id", order_ids))

    # 4. Товары и продавцы: только те, что встречаются в позициях
    products_path = args.src / PRODUCTS
    if products_path.exists():
        products_header, all_products = read_table(products_path)
        tables[PRODUCTS] = (products_header, filter_by(all_products, "product_id", product_ids))

    sellers_path = args.src / SELLERS
    if sellers_path.exists():
        sellers_header, all_sellers = read_table(sellers_path)
        tables[SELLERS] = (sellers_header, filter_by(all_sellers, "seller_id", seller_ids))

    # 5. Справочники и служебные таблицы: небольшой равномерный срез
    for path in sorted(args.src.glob("*.csv")):
        if path.name in tables:
            continue
        header, rows = read_table(path)
        tables[path.name] = (header, pick_every(rows, args.rows))

    total_rows = total_bytes = 0
    for name in sorted(tables):
        header, rows = tables[name]
        target = args.dst / name
        written = write_table(target, header, rows)
        total_rows += written
        total_bytes += target.stat().st_size
        print(f"{name:45s} {written:5d} строк  {target.stat().st_size/1024:8.1f} КБ")

    print(
        f"\nЗаказов в сэмпле: {len(picked_orders)} "
        f"(с покупателем {len(picked_customers)}, с позициями "
        f"{len({row['order_id'] for row in picked_items})})"
    )
    print(f"Итого: {len(tables)} файлов, {total_rows} строк, {total_bytes/1024/1024:.2f} МБ")
    print(f"Сэмпл лежит в {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
