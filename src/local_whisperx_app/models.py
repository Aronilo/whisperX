"""Структурированные модели данных для обработки, UI и экспорта."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class MediaFileInfo:
    """Базовые метаданные файла, полученные до начала обработки."""

    name: str
    path: str
    extension: str
    duration_seconds: float
    is_video: bool

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать метаданные файла для хранения в состоянии UI."""
        return asdict(self)


@dataclass(slots=True)
class SpeakerSpan:
    """Интервал diarization, назначенный конкретному спикеру."""

    start: float
    end: float
    speaker_id: str

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать интервалы спикеров для склейки и экспорта."""
        return asdict(self)


@dataclass(slots=True)
class WordItem:
    """Данные выравнивания на уровне слов, если WhisperX их вернул."""

    word: str
    start: float | None
    end: float | None
    speaker_id: str | None = None
    speaker: str | None = None
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать одну запись о слове."""
        return asdict(self)


@dataclass(slots=True)
class SegmentItem:
    """Один сегмент транскрипта с уже назначенным спикером."""

    start: float
    end: float
    text: str
    speaker_id: str
    speaker: str
    words: list[WordItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Сохранить вложенную структуру слов при сериализации."""
        payload = asdict(self)
        payload["words"] = [word.to_dict() for word in self.words]
        return payload


@dataclass(slots=True)
class ProcessingOptions:
    """Нормализованные настройки обработки, собранные из UI."""

    whisper_model: str
    device: str
    language: str
    diarization_enabled: bool
    min_speakers: int | None
    max_speakers: int | None
    align_words: bool
    output_dir: str
    batch_size: int = 16
    compute_type: str | None = None
    speaker_smoothing: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать настройки для логов и JSON-экспорта."""
        return asdict(self)


@dataclass(slots=True)
class TranscriptResult:
    """Полный результат обработки одного исходного файла."""

    source_file: str
    audio_source: str
    created_at: str
    language: str
    duration_seconds: float
    settings: dict[str, Any]
    full_text: str
    segments: list[SegmentItem]
    speaker_names: dict[str, str]
    output_files: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Преобразовать вложенные dataclass-объекты в JSON-совместимый вид."""
        return {
            "source_file": self.source_file,
            "audio_source": self.audio_source,
            "created_at": self.created_at,
            "language": self.language,
            "duration_seconds": self.duration_seconds,
            "settings": self.settings,
            "full_text": self.full_text,
            "segments": [segment.to_dict() for segment in self.segments],
            "speaker_names": dict(self.speaker_names),
            "output_files": dict(self.output_files),
            "warnings": list(self.warnings),
            "logs": list(self.logs),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TranscriptResult":
        """Восстановить объект результата из сериализованного состояния Gradio."""
        segments = [
            SegmentItem(
                start=item["start"],
                end=item["end"],
                text=item["text"],
                speaker_id=item["speaker_id"],
                speaker=item["speaker"],
                words=[
                    WordItem(
                        word=word["word"],
                        start=word.get("start"),
                        end=word.get("end"),
                        speaker_id=word.get("speaker_id"),
                        speaker=word.get("speaker"),
                        score=word.get("score"),
                    )
                    for word in item.get("words", [])
                ],
            )
            for item in payload.get("segments", [])
        ]
        return cls(
            source_file=payload["source_file"],
            audio_source=payload["audio_source"],
            created_at=payload["created_at"],
            language=payload["language"],
            duration_seconds=payload["duration_seconds"],
            settings=payload["settings"],
            full_text=payload["full_text"],
            segments=segments,
            speaker_names=payload.get("speaker_names", {}),
            output_files=payload.get("output_files", {}),
            warnings=payload.get("warnings", []),
            logs=payload.get("logs", []),
        )
