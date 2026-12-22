"""Модуль загрузки данных из CSV, Excel, SQL-БД (PostgreSQL/SQLite) и REST API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine

from src.config import API_CONFIG, DB_CONFIG, OLIST_FILES, PATHS
from src.logger import get_logger

logger = get_logger(__name__)

# Порядок удаления таблиц Olist: от дочерних к родительским. Если схему
# применили из sql/init_schema.sql, DROP родительской таблицы падает на
# внешних ключах дочерних, а в этом порядке удаление проходит.
OLIST_DROP_ORDER: list[str] = [
    "order_items",
    "order_payments",
    "reviews",
    "orders",
    "products",
    "sellers",
    "customers",
    "category_translation",
]

# Обратный порядок задает порядок заливки: сначала справочники и покупатели,
# потом заказы и все, кто на них ссылается.
OLIST_LOAD_ORDER: list[str] = list(reversed(OLIST_DROP_ORDER))


def load_csv(
    file_path: str | Path,
    encoding: str = "utf-8",
    sep: str = ",",
    parse_dates: list[str] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Загружает табличные данные из CSV-файла.

    Args:
        file_path: Путь к CSV-файлу.
        encoding: Кодировка файла (по умолчанию ``utf-8``).
        sep: Разделитель колонок (по умолчанию ``,``).
        parse_dates: Список колонок для автоматического парсинга дат.
        **kwargs: Дополнительные параметры для :func:`pandas.read_csv`.

    Returns:
        DataFrame с загруженными данными.

    Raises:
        FileNotFoundError: Если файл по указанному пути не найден.

    Example:
        >>> df = load_csv("data/raw/olist_orders_dataset.csv")
    """
    path = Path(file_path)
    if not path.exists():
        logger.error("CSV-файл не найден: %s", path)
        raise FileNotFoundError(f"CSV-файл не найден: {path}")

    df = pd.read_csv(path, encoding=encoding, sep=sep, parse_dates=parse_dates, **kwargs)
    logger.info(
        "Загружен CSV '%s': %d строк, %d колонок", path.name, len(df), df.shape[1]
    )
    return df


def load_excel(
    file_path: str | Path,
    sheet_name: str | int = 0,
    **kwargs: Any,
) -> pd.DataFrame:
    """Загружает табличные данные из файла Excel (.xlsx / .xls).

    Args:
        file_path: Путь к Excel-файлу.
        sheet_name: Имя или индекс листа (по умолчанию первый лист ``0``).
        **kwargs: Дополнительные параметры для :func:`pandas.read_excel`.

    Returns:
        DataFrame с загруженными данными.

    Raises:
        FileNotFoundError: Если Excel-файл не найден.

    Example:
        >>> df = load_excel("data/raw/products_catalog.xlsx", sheet_name="products")
    """
    path = Path(file_path)
    if not path.exists():
        logger.error("Excel-файл не найден: %s", path)
        raise FileNotFoundError(f"Excel-файл не найден: {path}")

    df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl", **kwargs)
    logger.info(
        "Загружен Excel '%s' (лист=%s): %d строк, %d колонок",
        path.name,
        sheet_name,
        len(df),
        df.shape[1],
    )
    return df


def _enable_sqlite_foreign_keys(dbapi_connection: Any, connection_record: Any) -> None:
    """Включает проверку внешних ключей на каждом соединении SQLite.

    SQLite по умолчанию внешние ключи не проверяет, пока их не включат на
    соединении, поэтому без этого хука ключи из схемы остаются декоративными.

    Args:
        dbapi_connection: Соединение DB-API, которое открыла SQLAlchemy.
        connection_record: Запись пула соединений (не используется).
    """
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def get_db_engine(connection_url: str | None = None) -> Engine:
    """Создает движок SQLAlchemy для PostgreSQL или SQLite.

    Args:
        connection_url: Явный SQLAlchemy URL. Если не передан, берется из
            ``DB_CONFIG.connection_url``.

    Returns:
        Экземпляр :class:`sqlalchemy.engine.Engine`.
    """
    url = connection_url or DB_CONFIG.connection_url
    masked_url = url.split("@")[-1] if "@" in url else url
    logger.info("Создание подключения к БД: %s", masked_url)
    engine = create_engine(url, future=True)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


def load_sql(
    query: str,
    connection_url: str | None = None,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Выполняет SQL-запрос (включая JOIN и агрегаты) и возвращает DataFrame.

    Args:
        query: Текст SQL-запроса (SELECT).
        connection_url: SQLAlchemy URL. Если ``None``, берется из конфигурации.
        params: Именованные параметры для безопасной подстановки в запрос.

    Returns:
        DataFrame с результатом SQL-запроса.

    Example:
        >>> df = load_sql(
        ...     "SELECT customer_state, COUNT(*) AS cnt FROM customers GROUP BY customer_state"
        ... )
    """
    engine = get_db_engine(connection_url)
    with engine.connect() as conn:
        df = pd.read_sql_query(text(query), conn, params=params)
    logger.info(
        "Выполнен SQL-запрос: получено %d строк, %d колонок", len(df), df.shape[1]
    )
    return df


def load_sql_from_file(
    sql_file: str | Path,
    connection_url: str | None = None,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Читает SQL-запрос из файла и выполняет его через :func:`load_sql`.

    Args:
        sql_file: Путь к ``.sql`` файлу.
        connection_url: SQLAlchemy URL (опционально).
        params: Параметры для подстановки в запрос (опционально).

    Returns:
        DataFrame с результатом выполнения запроса.

    Raises:
        FileNotFoundError: Если SQL-файл не найден.
    """
    path = Path(sql_file)
    if not path.exists():
        logger.error("SQL-файл не найден: %s", path)
        raise FileNotFoundError(f"SQL-файл не найден: {path}")

    query = path.read_text(encoding="utf-8")
    logger.info("Чтение SQL-запроса из '%s'", path.name)
    return load_sql(query, connection_url=connection_url, params=params)


def load_from_api(
    url: str | None = None,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int | None = None,
    records_key: str | None = None,
) -> pd.DataFrame:
    """Загружает данные из внешнего REST API в формате JSON и преобразует в DataFrame.

    По умолчанию обращается к публичному API курсов валют для BRL
    (``open.er-api.com``), чтобы обогащать заказы Olist курсами USD/EUR/RUB.

    Args:
        url: URL эндпоинта REST API. Если ``None``, используется ``API_CONFIG.fx_api_url``.
        params: Query-параметры GET-запроса.
        headers: HTTP-заголовки запроса.
        timeout: Таймаут ожидания ответа в секундах.
        records_key: Ключ JSON-объекта со списком записей или словарем
            (например, ``"rates"`` для ответа API курсов валют).

    Returns:
        DataFrame с данными из API.

    Raises:
        requests.RequestException: При сетевой ошибке или HTTP-статусе >= 400.
        ValueError: Если ответ API нельзя преобразовать в таблицу.

    Example:
        >>> rates_df = load_from_api(records_key="rates")
    """
    target_url = url or API_CONFIG.fx_api_url
    req_timeout = timeout or API_CONFIG.timeout_seconds

    logger.info("Запрос к REST API: %s", target_url)
    response = requests.get(
        target_url, params=params, headers=headers, timeout=req_timeout
    )
    response.raise_for_status()
    payload = response.json()

    data = payload.get(records_key) if (records_key and isinstance(payload, dict)) else payload

    if isinstance(data, list):
        df = pd.json_normalize(data)
    elif isinstance(data, dict):
        # Поддержка плоского словаря вида {"USD": 0.18, "EUR": 0.17}
        if data and all(not isinstance(v, (dict, list)) for v in data.values()):
            df = pd.DataFrame(
                [{"key": k, "value": v} for k, v in data.items()]
            )
        else:
            df = pd.json_normalize(data)
    else:
        raise ValueError(f"Неожиданный формат ответа API: {type(data).__name__}")

    logger.info(
        "Получены данные из REST API: %d строк, %d колонок", len(df), df.shape[1]
    )
    return df


def olist_tables_ready(connection_url: str | None = None) -> bool:
    """Проверяет, что таблицы Olist уже созданы и в них есть данные.

    Решение «заливать ли CSV» принимается по состоянию таблиц, а не по наличию
    файла базы: иначе пустая схема из ``sql/init_schema.sql`` (файл базы уже
    есть, таблицы пустые) блокирует импорт, а на PostgreSQL проверки файла
    вообще не работают.

    Args:
        connection_url: SQLAlchemy URL. Если ``None``, берется из ``DB_CONFIG``.

    Returns:
        ``True``, если все таблицы из ``OLIST_FILES`` существуют, таблица
        ``orders`` не пуста и внешние ключи из схемы на месте.
    """
    engine = get_db_engine(connection_url)
    inspector = inspect(engine)
    existing = set(inspector.get_table_names())
    if not set(OLIST_FILES).issubset(existing):
        return False

    # База, залитая старой версией, внешних ключей не имеет: такие таблицы
    # создавала pandas по своим типам. Считаем базу неготовой, чтобы один
    # перезалив вернул структуру из схемы.
    if not inspector.get_foreign_keys("orders"):
        return False

    with engine.connect() as conn:
        orders_count = conn.execute(text("SELECT COUNT(*) FROM orders")).scalar()
    return bool(orders_count)


def create_schema(connection_url: str | None = None) -> int:
    """Создает таблицы из ``sql/init_schema.sql``, если их еще нет.

    Схема служит единственным источником структуры таблиц: иначе таблицы
    создает pandas по своим типам, и внешние ключи из схемы теряются после
    первой же перезаливки.

    Args:
        connection_url: SQLAlchemy URL. Если ``None``, берется из ``DB_CONFIG``.

    Returns:
        Количество выполненных DDL-операторов.
    """
    engine = get_db_engine(connection_url)
    ddl_path = PATHS.sql_dir / "init_schema.sql"
    ddl_text = "\n".join(
        line
        for line in ddl_path.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("--")
    )
    statements = [stmt.strip() for stmt in ddl_text.split(";") if stmt.strip()]

    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))

    logger.info("[LOADER] Схема из '%s' применена: %d таблиц", ddl_path.name, len(statements))
    return len(statements)


def seed_database_from_olist(
    raw_dir: str | Path | None = None,
    connection_url: str | None = None,
    tables: list[str] | None = None,
    if_exists: str = "replace",
) -> list[str]:
    """Загружает CSV-таблицы Olist в БД (SQLite или PostgreSQL) для SQL-запросов.

    Args:
        raw_dir: Папка с исходными CSV Olist. По умолчанию ``data/raw``.
        connection_url: SQLAlchemy URL. По умолчанию из ``DB_CONFIG``.
        tables: Список ключей из ``OLIST_FILES`` для загрузки. Если ``None``,
            загружаются все найденные таблицы.
        if_exists: Поведение при существующей таблице (``replace`` / ``append``).
            При ``replace`` таблицы пересоздаются по ``sql/init_schema.sql``,
            поэтому внешние ключи остаются.

    Returns:
        Список успешно загруженных имен таблиц в БД.
    """
    source_dir = Path(raw_dir) if raw_dir else PATHS.data_raw
    selected = tables or list(OLIST_FILES.keys())
    engine = get_db_engine(connection_url)
    load_order = [name for name in OLIST_LOAD_ORDER if name in set(selected)]

    # Пересоздаем таблицы в безопасном порядке: pandas.to_sql(replace) удаляет
    # каждую таблицу по отдельности и на схеме с внешними ключами падает.
    # После удаления схема накатывается заново, чтобы ключи вернулись.
    write_mode = if_exists
    if if_exists == "replace":
        drop_targets = [name for name in OLIST_DROP_ORDER if name in set(load_order)]
        with engine.begin() as conn:
            for table_name in drop_targets:
                conn.execute(text(f"DROP TABLE IF EXISTS {table_name}"))
        create_schema(connection_url)
        write_mode = "append"

    loaded_tables: list[str] = []
    for table_name in load_order:
        filename = OLIST_FILES.get(table_name)
        if not filename:
            logger.warning("Неизвестный ключ таблицы '%s', пропуск", table_name)
            continue
        file_path = source_dir / filename
        if not file_path.exists():
            logger.warning("Файл '%s' не найден в %s, пропуск", filename, source_dir)
            continue

        df = load_csv(file_path)
        df.to_sql(table_name, engine, if_exists=write_mode, index=False)
        logger.info("Таблица '%s' записана в БД (%d строк)", table_name, len(df))
        loaded_tables.append(table_name)

    return loaded_tables


def export_products_to_excel(
    raw_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """Формирует Excel-справочник товаров с переводом категорий для проверки load_excel.

    Args:
        raw_dir: Директория с CSV Olist (по умолчанию ``data/raw``).
        output_path: Путь для сохранения ``.xlsx``.

    Returns:
        Путь к созданному Excel-файлу.
    """
    source_dir = Path(raw_dir) if raw_dir else PATHS.data_raw
    target_path = Path(output_path) if output_path else source_dir / "products_catalog.xlsx"

    products_df = load_csv(source_dir / OLIST_FILES["products"])
    translation_path = source_dir / OLIST_FILES["category_translation"]
    if translation_path.exists():
        trans_df = load_csv(translation_path)
        products_df = products_df.merge(
            trans_df, on="product_category_name", how="left"
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    products_df.to_excel(target_path, index=False, sheet_name="products", engine="openpyxl")
    logger.info("Excel-справочник товаров сохранен: %s (%d строк)", target_path, len(products_df))
    return target_path
