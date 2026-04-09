"""Скачать diarization-модель pyannote в локальную папку проекта."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: Path) -> dict[str, Any]:
    """Прочитать локальный конфиг проекта."""
    if not config_path.exists():
        raise FileNotFoundError(f"Не найден конфиг: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    if not isinstance(payload, dict):
        raise ValueError(f"Конфиг должен быть YAML-словарем: {config_path}")
    return payload


def resolve_token(config: dict[str, Any]) -> str:
    """Взять токен из окружения или локального конфига."""
    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_TOKEN")
        or str(config.get("hf_token") or "").strip()
    )
    if not token:
        raise RuntimeError(
            "Не найден Hugging Face token. "
            "Укажите HF_TOKEN в окружении или заполните поле hf_token в config.local.yaml."
        )
    return token


def main() -> None:
    """Скачать модель pyannote в локальную директорию проекта."""
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "config.local.yaml"
    config = load_config(config_path)

    token = resolve_token(config)
    repo_id = str(config.get("pyannote_model_id") or "pyannote/speaker-diarization-community-1")
    target_dir = Path(
        str(config.get("pyannote_local_path") or project_root / "models" / "pyannote-speaker-diarization-community-1")
    ).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    print(f"Скачивание модели {repo_id} в {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        token=token,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    print("Готово. Локальная модель diarization скачана.")


if __name__ == "__main__":
    main()
