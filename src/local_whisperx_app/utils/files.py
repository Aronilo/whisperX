"""Файловые утилиты для временных папок и каталогов экспорта."""

from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
SUPPORTED_MEDIA_EXTENSIONS = SUPPORTED_AUDIO_EXTENSIONS | SUPPORTED_VIDEO_EXTENSIONS


def is_supported_media(path: str | Path) -> bool:
    """Вернуть True, если расширение файла поддерживается UI и пайплайном."""
    return Path(path).suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS


def is_video_file(path: str | Path) -> bool:
    """Отличить видео-контейнер от чисто аудиофайла."""
    return Path(path).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def ensure_directory(path: str | Path) -> Path:
    """Создать каталог при необходимости и вернуть объект Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def sanitize_filename(value: str) -> str:
    """Преобразовать произвольное имя в безопасное имя файла."""
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return sanitized.strip("._") or "result"


def create_session_dir(base_dir: str | Path) -> Path:
    """Создать изолированную временную папку для обработки одного файла."""
    session_dir = Path(base_dir) / f"session_{uuid.uuid4().hex[:10]}"
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def clean_directory(path: str | Path) -> None:
    """Удалить временную папку, не падая на ошибках очистки."""
    directory = Path(path)
    if directory.exists():
        shutil.rmtree(directory, ignore_errors=True)


def result_directory(output_root: str | Path, source_name: str) -> Path:
    """Создать предсказуемую папку экспорта для одного исходного файла."""
    target = Path(output_root) / sanitize_filename(Path(source_name).stem)
    target.mkdir(parents=True, exist_ok=True)
    return target
