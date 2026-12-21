"""Настройка единого логирования для всех этапов пайплайна."""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import LOG_LEVEL, PATHS


def get_logger(
    name: str = "pipeline",
    log_file: Path | str | None = None,
    level: str | None = None,
) -> logging.Logger:
    """Возвращает настроенный логгер с выводом в консоль и файл.

    Повторные вызовы с тем же именем не дублируют обработчики (handlers).

    Args:
        name: Имя логгера (обычно ``__name__`` или название модуля).
        log_file: Путь к файлу логов. Если ``None``, используется
            ``logs/pipeline.log``.
        level: Уровень логирования (``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``).
            По умолчанию берется из ``LOG_LEVEL`` в конфигурации.

    Returns:
        Настроенный экземпляр :class:`logging.Logger`.

    Example:
        >>> logger = get_logger("loader")
        >>> logger.info("Загрузка CSV завершена")
    """
    logger = logging.getLogger(name)
    resolved_level = getattr(logging, (level or LOG_LEVEL).upper(), logging.INFO)
    logger.setLevel(resolved_level)

    if logger.handlers:
        return logger

    PATHS.ensure_dirs()
    target_log_file = Path(log_file) if log_file else PATHS.logs_dir / "pipeline.log"
    target_log_file.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(target_log_file, encoding="utf-8")
    file_handler.setLevel(resolved_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger
