"""Интеграция с WhisperX для транскрибации."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from ..exceptions import ConfigurationError, ProcessingError
from ..models import ProcessingOptions
from ..utils.environment import cuda_available


class TranscriptionService:
    def __init__(self, model_cache_dir: Path):
        """Сохранить путь к общему каталогу кэша моделей WhisperX."""
        self.model_cache_dir = model_cache_dir

    def transcribe(self, audio_path: str, options: ProcessingOptions) -> tuple[dict[str, Any], list[str]]:
        """Запустить ASR и при необходимости выравнивание слов для одного WAV."""
        try:
            import whisperx
        except ImportError as exc:
            raise ConfigurationError(
                "WhisperX не установлен.",
                "Установите зависимости из requirements.txt и подходящую сборку PyTorch.",
            ) from exc

        warnings: list[str] = []
        device = options.device.lower()
        if device == "cuda" and not cuda_available():
            raise ConfigurationError(
                "CUDA выбрана, но не обнаружена.",
                "Либо установите PyTorch/CUDA, либо выберите устройство CPU.",
            )

        compute_type = options.compute_type or self._choose_compute_type(device)
        language = None if options.language == "auto" else options.language

        model = None
        model_align = None
        try:
            model = whisperx.load_model(
                options.whisper_model,
                device,
                compute_type=compute_type,
                download_root=str(self.model_cache_dir),
            )
            audio = whisperx.load_audio(audio_path)
            result = model.transcribe(audio, batch_size=options.batch_size, language=language)

            if options.align_words:
                try:
                    # Выравнивание оставляем необязательным, потому что для части
                    # языков и сочетаний моделей базовая транскрибация работает,
                    # а точное выравнивание слов может упасть.
                    model_align, metadata = whisperx.load_align_model(
                        language_code=result["language"],
                        device=device,
                        model_dir=str(self.model_cache_dir),
                    )
                    aligned = whisperx.align(
                        result["segments"],
                        model_align,
                        metadata,
                        audio,
                        device,
                        return_char_alignments=False,
                    )
                    result["segments"] = aligned["segments"]
                except Exception as exc:
                    warnings.append(f"Выравнивание слов пропущено: {exc}")

            return result, warnings
        except Exception as exc:
            raise ProcessingError("Ошибка транскрибации WhisperX.", str(exc)) from exc
        finally:
            # WhisperX может держать тяжелые объекты моделей в памяти, поэтому
            # освобождаем их явно между файлами, чтобы длинные батчи не раздували
            # потребление RAM и VRAM.
            del model_align
            del model
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _choose_compute_type(device: str) -> str:
        """Выбрать компактный режим для CPU и float16 для CUDA."""
        if device == "cuda":
            return "float16"
        return "int8"
