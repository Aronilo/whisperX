"""Помощники для настройки окружения во время запуска приложения."""

from __future__ import annotations

import os
import warnings


def set_local_runtime_flags(disable_pyannote_telemetry: bool = True) -> None:
    """Выставить локальные runtime-флаги до импорта тяжелых ML-библиотек."""
    if disable_pyannote_telemetry:
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    warnings.filterwarnings(
        "ignore",
        message=r".*torchcodec is not installed correctly.*",
    )


def cuda_available() -> bool:
    """Лениво проверить CUDA, чтобы UI мог выбрать разумное устройство."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False
