"""Точка входа локального приложения.

Запуск специально сделан строгим: если приложение стартует не из локального
``.venv``, оно завершается сразу, чтобы зависимости всегда брались из
окружения проекта.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
EXPECTED_VENV = (PROJECT_ROOT / ".venv").resolve()


def _running_inside_project_venv() -> bool:
    current_prefix = Path(sys.prefix).resolve()
    executable = Path(sys.executable).resolve()
    return current_prefix == EXPECTED_VENV or EXPECTED_VENV in executable.parents


def _ensure_project_venv() -> None:
    # Оставляем явный обходной путь для продвинутых сценариев, но по умолчанию
    # жестко привязываем запуск к локальному окружению проекта.
    if os.getenv("WHISPERX_SKIP_VENV_CHECK") == "1":
        return
    if _running_inside_project_venv():
        return

    expected_python = EXPECTED_VENV / "Scripts" / "python.exe"
    raise RuntimeError(
        "Run the project from the local virtual environment.\n"
        f"Expected interpreter: {expected_python}\n"
        f"Current interpreter: {Path(sys.executable).resolve()}\n"
        f"Use: {expected_python} main.py"
    )


logger = logging.getLogger(__name__)


def main() -> None:
    """Создать интерфейс и поднять локальный сервер на настроенном порту."""
    _ensure_project_venv()
    from src.local_whisperx_app import create_ui, load_app_config
    from src.local_whisperx_app.ui import APP_CSS, APP_THEME
    from src.local_whisperx_app.utils.logging import setup_application_logging

    config = load_app_config()
    log_path = setup_application_logging(config.log_dir)
    logger.info("Запуск приложения. Конфиг: %s", config.config_path)
    logger.info("Логи будут записываться в: %s", log_path)
    app = create_ui()
    app.queue(default_concurrency_limit=1).launch(
        server_name=config.server_name,
        server_port=config.server_port,
        inbrowser=config.auto_open_browser,
        share=False,
        css=APP_CSS,
        theme=APP_THEME,
    )


if __name__ == "__main__":
    main()
