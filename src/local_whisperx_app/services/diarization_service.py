"""Интеграция с pyannote для определения спикеров."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import AppConfig
from ..exceptions import ConfigurationError, ProcessingError
from ..models import ProcessingOptions, SpeakerSpan
from ..utils.environment import cuda_available


class DiarizationService:
    def __init__(self, config: AppConfig):
        """Сохранить общую конфигурацию diarization рядом с пайплайном."""
        self.config = config

    def diarize(self, audio_path: str, options: ProcessingOptions) -> list[SpeakerSpan]:
        """Определить интервалы спикеров по нормализованному WAV-файлу."""
        try:
            import torch
            from pyannote.audio import Pipeline
            from scipy.io import wavfile
        except ImportError as exc:
            raise ConfigurationError(
                "pyannote-audio не установлен.",
                "Установите зависимости из requirements.txt и подходящую сборку PyTorch.",
            ) from exc

        device = options.device.lower()
        if device == "cuda" and not cuda_available():
            raise ConfigurationError(
                "CUDA выбрана для diarization, но не обнаружена.",
                "Либо установите PyTorch/CUDA, либо выберите CPU.",
            )

        local_model_path = self.config.pyannote_local_path
        try:
            # Если модель уже скачана локально, предпочитаем ее, чтобы не ходить
            # в сеть после первичной настройки.
            if local_model_path and Path(local_model_path).exists():
                pipeline = Pipeline.from_pretrained(local_model_path)
            else:
                if not self.config.hf_token:
                    raise ConfigurationError(
                        "Не задан Hugging Face token для diarization.",
                        "Укажите hf_token в config.local.yaml или переменную окружения HF_TOKEN. После первой загрузки модель можно использовать локально.",
                    )
                pipeline = Pipeline.from_pretrained(
                    self.config.pyannote_model_id,
                    use_auth_token=self.config.hf_token,
                )

            target_device = torch.device("cuda" if device == "cuda" else "cpu")
            pipeline.to(target_device)
            sample_rate, waveform = wavfile.read(audio_path)
            # pyannote ожидает float32-аудио в формате channel-first и диапазоне
            # значений [-1, 1].
            if waveform.ndim == 1:
                waveform = waveform[np.newaxis, :]
            else:
                waveform = waveform.T

            waveform = waveform.astype("float32")
            max_abs = float(np.max(np.abs(waveform))) if waveform.size else 0.0
            if max_abs > 1.0:
                waveform = waveform / 32768.0

            diarization = pipeline(
                {
                    "waveform": torch.from_numpy(waveform),
                    "sample_rate": int(sample_rate),
                },
                min_speakers=options.min_speakers,
                max_speakers=options.max_speakers,
            )

            # В новых версиях pyannote может появляться отдельная эксклюзивная
            # дорожка diarization; если ее нет, используем базовую аннотацию.
            exclusive = getattr(diarization, "exclusive_speaker_diarization", None)
            annotation = exclusive if exclusive is not None else diarization

            spans: list[SpeakerSpan] = []
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                spans.append(
                    SpeakerSpan(
                        start=float(turn.start),
                        end=float(turn.end),
                        speaker_id=str(speaker),
                    )
                )
            if not spans:
                raise ProcessingError("pyannote не вернул сегменты спикеров.")
            return spans
        except ConfigurationError:
            raise
        except Exception as exc:
            raise ProcessingError("Ошибка diarization через pyannote-audio.", str(exc)) from exc
