"""Загрузка и нормализация конфигурации локального приложения."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class AppConfig:
    """Конфигурация рантайма со всеми заранее разрешенными путями."""

    project_root: Path
    temp_dir: Path
    output_dir: Path
    model_cache_dir: Path
    log_dir: Path
    config_path: Path
    server_name: str = "127.0.0.1"
    server_port: int = 7860
    auto_open_browser: bool = True
    pyannote_model_id: str = "pyannote/speaker-diarization-community-1"
    pyannote_local_path: str | None = None
    hf_token: str | None = None
    disable_pyannote_telemetry: bool = True

# Значения по умолчанию позволяют запускать приложение даже без
# ``config.local.yaml``.
DEFAULT_CONFIG = {
    "server_name": "127.0.0.1",
    "server_port": 7860,
    "auto_open_browser": True,
    "temp_dir": "temp",
    "output_dir": "output",
    "model_cache_dir": "models",
    "log_dir": "logs",
    "pyannote_model_id": "pyannote/speaker-diarization-community-1",
    "pyannote_local_path": "",
    "hf_token": "",
    "disable_pyannote_telemetry": True,
}


def _read_yaml(path: Path) -> dict[str, Any]:
    """Прочитать YAML-словарь или вернуть пустую конфигурацию, если файла нет."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return data


def load_app_config(config_path: str | Path | None = None) -> AppConfig:
    """Объединить дефолты, локальный файл и переменные окружения."""
    project_root = Path.cwd()
    resolved_config_path = Path(config_path) if config_path else project_root / "config.local.yaml"
    file_config = _read_yaml(resolved_config_path)

    merged = dict(DEFAULT_CONFIG)
    merged.update(file_config)

    env_hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    env_model_cache = os.getenv("WHISPERX_MODEL_CACHE")
    env_output_dir = os.getenv("WHISPERX_OUTPUT_DIR")
    env_temp_dir = os.getenv("WHISPERX_TEMP_DIR")

    # Переменные окружения оставляем последним слоем переопределения, чтобы
    # автоматизация могла работать без редактирования локального YAML.
    merged["hf_token"] = env_hf_token or merged.get("hf_token") or None
    merged["model_cache_dir"] = env_model_cache or merged["model_cache_dir"]
    merged["output_dir"] = env_output_dir or merged["output_dir"]
    merged["temp_dir"] = env_temp_dir or merged["temp_dir"]

    temp_dir = (project_root / merged["temp_dir"]).resolve()
    output_dir = (project_root / merged["output_dir"]).resolve()
    model_cache_dir = (project_root / merged["model_cache_dir"]).resolve()
    log_dir = (project_root / merged["log_dir"]).resolve()

    # Создаем рабочие каталоги заранее, чтобы проблемы с путями проявлялись
    # сразу при запуске, а не посреди обработки.
    for directory in [temp_dir, output_dir, model_cache_dir, log_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    return AppConfig(
        project_root=project_root.resolve(),
        temp_dir=temp_dir,
        output_dir=output_dir,
        model_cache_dir=model_cache_dir,
        log_dir=log_dir,
        config_path=resolved_config_path.resolve(),
        server_name=str(merged["server_name"]),
        server_port=int(merged["server_port"]),
        auto_open_browser=bool(merged["auto_open_browser"]),
        pyannote_model_id=str(merged["pyannote_model_id"]),
        pyannote_local_path=str(merged["pyannote_local_path"]).strip() or None,
        hf_token=merged["hf_token"],
        disable_pyannote_telemetry=bool(merged["disable_pyannote_telemetry"]),
    )
