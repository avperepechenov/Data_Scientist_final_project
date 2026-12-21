"""Централизованная конфигурация проекта и загрузка переменных окружения."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Корневая директория проекта (родительская папка для src/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Загружаем переменные из .env, если файл существует
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class PathsConfig:
    """Пути к рабочим директориям и файлам данных."""

    root: Path = PROJECT_ROOT
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    logs_dir: Path = PROJECT_ROOT / "logs"
    reports_dir: Path = PROJECT_ROOT / "reports"
    models_dir: Path = PROJECT_ROOT / "models"
    sql_dir: Path = PROJECT_ROOT / "sql"

    def ensure_dirs(self) -> None:
        """Создает недостающие рабочие директории проекта."""
        for directory in (
            self.data_raw,
            self.data_processed,
            self.logs_dir,
            self.reports_dir,
            self.models_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DatabaseConfig:
    """Параметры подключения к PostgreSQL или SQLite."""

    backend: str = os.getenv("DB_BACKEND", "sqlite").strip().lower()
    sqlite_path: Path = PROJECT_ROOT / os.getenv("SQLITE_PATH", "data/olist.db")
    pg_host: str = os.getenv("PG_HOST", "localhost")
    pg_port: int = int(os.getenv("PG_PORT", "5432"))
    pg_database: str = os.getenv("PG_DATABASE", "olist_analytics")
    pg_user: str = os.getenv("PG_USER", "postgres")
    pg_password: str = os.getenv("PG_PASSWORD", "")

    @property
    def connection_url(self) -> str:
        """Формирует SQLAlchemy URL для выбранной СУБД.

        Returns:
            Строка подключения SQLAlchemy.

        Raises:
            ValueError: Если указан неподдерживаемый тип СУБД.
        """
        if self.backend == "postgresql":
            return (
                f"postgresql+psycopg2://{self.pg_user}:{self.pg_password}"
                f"@{self.pg_host}:{self.pg_port}/{self.pg_database}"
            )
        if self.backend == "sqlite":
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{self.sqlite_path}"
        raise ValueError(
            f"Неподдерживаемый DB_BACKEND='{self.backend}'. "
            "Ожидается 'postgresql' или 'sqlite'."
        )


@dataclass(frozen=True)
class APIConfig:
    """Настройки подключения к внешнему REST API."""

    fx_api_url: str = os.getenv(
        "FX_API_URL", "https://open.er-api.com/v6/latest/BRL"
    )
    timeout_seconds: int = int(os.getenv("API_TIMEOUT_SECONDS", "15"))


# Глобальные экземпляры конфигурации
PATHS = PathsConfig()
DB_CONFIG = DatabaseConfig()
API_CONFIG = APIConfig()
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

# Основные файлы датасета Olist
OLIST_FILES: dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}
