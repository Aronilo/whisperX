"""Помощники для проверки и конвертации аудио через FFmpeg."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from ..exceptions import DependencyError, ProcessingError, UnsupportedFileError
from ..models import MediaFileInfo
from .files import SUPPORTED_MEDIA_EXTENSIONS, is_video_file


def _candidate_ffmpeg_dirs() -> list[Path]:
    """Проверить типичные пути установки WinGet, если FFmpeg не в PATH."""
    local_app_data = Path(os.getenv("LOCALAPPDATA", ""))
    candidates: list[Path] = []
    if local_app_data:
        winget_packages = local_app_data / "Microsoft" / "WinGet" / "Packages"
        if winget_packages.exists():
            for package_dir in winget_packages.glob("Gyan.FFmpeg_*"):
                for nested_dir in package_dir.glob("ffmpeg-*-full_build/bin"):
                    if nested_dir.exists():
                        candidates.append(nested_dir)
    return candidates


def _resolve_executable(name: str) -> str | None:
    """Найти утилиту FFmpeg и при необходимости временно расширить PATH."""
    existing = shutil.which(name)
    if existing:
        return existing

    for directory in _candidate_ffmpeg_dirs():
        candidate = directory / f"{name}.exe"
        if candidate.exists():
            os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
            return str(candidate)
    return None


def ensure_ffmpeg_available() -> None:
    """Завершиться с понятной ошибкой, если FFmpeg недоступен."""
    ffmpeg = _resolve_executable("ffmpeg")
    ffprobe = _resolve_executable("ffprobe")
    if not ffmpeg or not ffprobe:
        raise DependencyError(
            "FFmpeg/FFprobe не найдены в PATH.",
            "Установите ffmpeg и убедитесь, что команды ffmpeg и ffprobe доступны из терминала.",
        )


def probe_media(file_path: str | Path) -> MediaFileInfo:
    """Проверить входной файл и прочитать его метаданные через ffprobe."""
    file_path = Path(file_path).resolve()
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_MEDIA_EXTENSIONS:
        raise UnsupportedFileError(
            f"Формат {extension or 'без расширения'} не поддерживается.",
            f"Поддерживаемые форматы: {', '.join(sorted(SUPPORTED_MEDIA_EXTENSIONS))}",
        )
    if not file_path.exists() or file_path.stat().st_size == 0:
        raise ProcessingError("Файл пустой или не существует.")

    ensure_ffmpeg_available()
    ffprobe = _resolve_executable("ffprobe")
    command = [
        ffprobe or "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        str(file_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise ProcessingError(
            "Не удалось прочитать метаданные файла.",
            completed.stderr.strip() or completed.stdout.strip() or str(file_path),
        )
    payload = json.loads(completed.stdout or "{}")
    duration = float(payload.get("format", {}).get("duration", 0.0) or 0.0)
    if duration <= 0:
        raise ProcessingError("Не удалось определить длительность файла. Возможно, файл поврежден.")
    return MediaFileInfo(
        name=file_path.name,
        path=str(file_path),
        extension=extension,
        duration_seconds=duration,
        is_video=is_video_file(file_path),
    )


def convert_media_to_wav(source_path: str | Path, output_path: str | Path) -> str:
    """Нормализовать входное медиа в mono WAV 16 кГц для моделей."""
    ensure_ffmpeg_available()
    source_path = str(Path(source_path).resolve())
    output_path = str(Path(output_path).resolve())
    ffmpeg = _resolve_executable("ffmpeg")
    command = [
        ffmpeg or "ffmpeg",
        "-y",
        "-i",
        source_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        output_path,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not Path(output_path).exists():
        raise ProcessingError(
            "Не удалось извлечь аудио из файла.",
            completed.stderr.strip() or completed.stdout.strip() or source_path,
        )
    return output_path
