"""Настройка файлового логирования приложения."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_application_logging(log_dir: str | Path) -> Path:
    """Настроить root-логгер на вывод в консоль и файл с ротацией."""
    target_dir = Path(log_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / "app.log"

    root_logger = logging.getLogger()
    if getattr(root_logger, "_whisperx_logging_ready", False):
        return log_path

    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    root_logger._whisperx_logging_ready = True  # type: ignore[attr-defined]
    root_logger.info("Логирование инициализировано. Файл лога: %s", log_path)
    return log_path
