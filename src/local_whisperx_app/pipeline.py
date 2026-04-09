"""Высокоуровневая оркестрация локального пайплайна обработки."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import AppConfig
from .exceptions import AppError, ProcessingError
from .models import ProcessingOptions, SegmentItem, SpeakerSpan, TranscriptResult, WordItem
from .services.diarization_service import DiarizationService
from .services.export_service import ExportService
from .services.transcription_service import TranscriptionService
from .utils.audio import convert_media_to_wav, probe_media
from .utils.files import clean_directory, create_session_dir

StatusCallback = Callable[[str, float, str], None]
logger = logging.getLogger(__name__)

SPEAKER_SMOOTHING_PRESETS = {
    "off": {
        "short_span_flip_seconds": 0.0,
        "nearest_speaker_distance_seconds": 0.2,
    },
    "soft": {
        "short_span_flip_seconds": 0.45,
        "nearest_speaker_distance_seconds": 0.25,
    },
    "medium": {
        "short_span_flip_seconds": 0.8,
        "nearest_speaker_distance_seconds": 0.35,
    },
    "aggressive": {
        "short_span_flip_seconds": 1.2,
        "nearest_speaker_distance_seconds": 0.5,
    },
}


class ProcessingPipeline:
    def __init__(self, config: AppConfig):
        """Собрать сервисы, используемые в рамках одной сессии обработки."""
        self.config = config
        self.transcription_service = TranscriptionService(config.model_cache_dir)
        self.diarization_service = DiarizationService(config)
        self.export_service = ExportService()

    def process_files(self, file_paths: list[str], options: ProcessingOptions, status_cb: StatusCallback) -> list[TranscriptResult]:
        """Обработать список файлов последовательно и пересчитать прогресс."""
        results: list[TranscriptResult] = []
        total = max(len(file_paths), 1)
        logger.info("Старт пакетной обработки. Файлов: %s", len(file_paths))
        for index, file_path in enumerate(file_paths):
            offset = index / total
            weight = 1 / total

            def nested_status(
                stage: str,
                progress: float,
                message: str,
                offset: float = offset,
                weight: float = weight,
            ) -> None:
                # Внутренний прогресс отдельного файла переводим в общий прогресс
                # всей пакетной обработки.
                status_cb(stage, offset + progress * weight, message)

            results.append(self.process_file(file_path, options, nested_status))
        return results

    def process_file(self, file_path: str, options: ProcessingOptions, status_cb: StatusCallback) -> TranscriptResult:
        """Прогнать полный пайплайн для одного файла и убрать временные данные."""
        logs: list[str] = []
        warnings: list[str] = []
        # Сначала валидируем входной файл и читаем его основные метаданные.
        media_info = probe_media(file_path)
        logger.info("Начата обработка файла: %s", media_info.path)
        # Для каждого файла создаем изолированную временную папку, чтобы
        # промежуточные артефакты не смешивались между запусками.
        session_dir = create_session_dir(self.config.temp_dir)
        wav_path = session_dir / "normalized.wav"

        try:
            status_cb("file_loaded", 0.05, f"Файл загружен: {media_info.name}")
            logs.append(f"Loaded file: {media_info.path}")

            # Независимо от исходного формата приводим вход к одному типу WAV,
            # с которым дальше работают WhisperX и pyannote.
            status_cb("audio_extraction", 0.15, "Извлечение и нормализация аудио")
            convert_media_to_wav(media_info.path, wav_path)
            logs.append(f"Prepared WAV: {wav_path}")

            # На этапе транскрибации WhisperX возвращает сегменты, язык и,
            # если включено выравнивание, информацию по словам.
            status_cb("transcription", 0.35, f"Транскрибация моделью {options.whisper_model}")
            raw_transcript, transcript_warnings = self.transcription_service.transcribe(str(wav_path), options)
            warnings.extend(transcript_warnings)

            spans: list[SpeakerSpan] = []
            if options.diarization_enabled:
                # Если diarization включен, отдельно получаем временные интервалы
                # спикеров, чтобы потом привязать их к сегментам и словам.
                status_cb("diarization", 0.62, "Определение спикеров через pyannote")
                spans = self.diarization_service.diarize(str(wav_path), options)
                logs.append(f"Diarization spans: {len(spans)}")
            else:
                logs.append("Diarization disabled.")

            # На этом шаге собираем единый доменный результат из сырого вывода
            # ASR и интервалов diarization.
            status_cb("merge", 0.82, "Объединение сегментов и спикеров")
            result = self._build_result(
                source_file=media_info.name,
                audio_source=str(Path(file_path).resolve()),
                duration_seconds=media_info.duration_seconds,
                raw_transcript=raw_transcript,
                speaker_spans=spans,
                options=options,
                warnings=warnings,
                logs=logs,
            )

            # Экспорт делаем в самом конце, когда итоговая модель результата уже
            # полностью собрана и готова для всех форматов.
            status_cb("export", 0.94, "Экспорт файлов результата")
            result.output_files = self.export_service.export_all(result, options.output_dir)

            status_cb("completed", 1.0, f"Завершено: {media_info.name}")
            logger.info("Файл обработан успешно: %s", media_info.name)
            return result
        except AppError:
            logger.exception("Контролируемая ошибка обработки файла: %s", file_path)
            raise
        except Exception as exc:
            logger.exception("Неожиданная ошибка обработки файла: %s", file_path)
            raise ProcessingError("Не удалось завершить обработку файла.", str(exc)) from exc
        finally:
            # Даже при ошибке стараемся убрать временную папку текущего файла.
            clean_directory(session_dir)
            logger.info("Временная папка очищена: %s", session_dir)

    def export_result(self, result: TranscriptResult, output_dir: str | Path) -> TranscriptResult:
        """Повторно экспортировать уже готовый результат в указанную папку."""
        logger.info("Повторный экспорт результата %s в %s", result.source_file, output_dir)
        result.output_files = self.export_service.export_all(result, output_dir)
        return result

    def _build_result(
        self,
        source_file: str,
        audio_source: str,
        duration_seconds: float,
        raw_transcript: dict,
        speaker_spans: list[SpeakerSpan],
        options: ProcessingOptions,
        warnings: list[str],
        logs: list[str],
    ) -> TranscriptResult:
        """Склеить сырой вывод ASR и интервалы спикеров в итоговую модель."""
        segments: list[SegmentItem] = []
        smoothing = self._resolve_speaker_smoothing(options.speaker_smoothing)
        normalized_spans = self._normalize_speaker_spans(
            speaker_spans,
            short_span_flip_seconds=smoothing["short_span_flip_seconds"],
        )
        speaker_labels = self._build_speaker_display_names(normalized_spans)
        if not speaker_labels:
            # Если diarization отключен или ничего не вернул, оставляем
            # единственного дефолтного спикера.
            speaker_labels = {"speaker_01": "Speaker 1"}

        # Проходим по сегментам WhisperX и назначаем каждому сегменту спикера.
        for item in raw_transcript.get("segments", []):
            segments.extend(
                self._build_segments_for_item(
                    item=item,
                    speaker_spans=normalized_spans,
                    speaker_labels=speaker_labels,
                    nearest_speaker_distance_seconds=smoothing["nearest_speaker_distance_seconds"],
                )
            )

        if not segments:
            raise ProcessingError("WhisperX не вернул ни одного текстового сегмента.")

        # Полный текст собираем уже из нормализованных сегментов, чтобы UI и
        # экспорт работали с одним и тем же представлением данных.
        full_text = " ".join(segment.text for segment in segments).strip()
        return TranscriptResult(
            source_file=source_file,
            audio_source=audio_source,
            created_at=datetime.now(timezone.utc).isoformat(),
            language=raw_transcript.get("language", options.language),
            duration_seconds=duration_seconds,
            settings=options.to_dict(),
            full_text=full_text,
            segments=segments,
            speaker_names=speaker_labels,
            warnings=warnings,
            logs=logs,
        )

    @staticmethod
    def _build_speaker_display_names(speaker_spans: list[SpeakerSpan]) -> dict[str, str]:
        """Построить стабильные имена спикеров в порядке первого появления."""
        unique_ids: list[str] = []
        seen = set()
        for span in speaker_spans:
            if span.speaker_id not in seen:
                seen.add(span.speaker_id)
                unique_ids.append(span.speaker_id)
        return {speaker_id: f"Speaker {index}" for index, speaker_id in enumerate(unique_ids, start=1)}

    @staticmethod
    def _resolve_speaker_smoothing(speaker_smoothing: str) -> dict[str, float]:
        """Вернуть численные пороги для выбранного режима сглаживания."""
        return SPEAKER_SMOOTHING_PRESETS.get(
            speaker_smoothing,
            SPEAKER_SMOOTHING_PRESETS["medium"],
        )

    @staticmethod
    def _normalize_speaker_spans(
        speaker_spans: list[SpeakerSpan],
        short_span_flip_seconds: float,
    ) -> list[SpeakerSpan]:
        """Отсортировать интервалы и сгладить короткие ложные переключения."""
        if not speaker_spans:
            return []

        spans = sorted(speaker_spans, key=lambda span: (span.start, span.end, span.speaker_id))
        spans = ProcessingPipeline._merge_adjacent_same_speaker_spans(spans)
        if len(spans) < 3 or short_span_flip_seconds <= 0:
            return spans

        smoothed: list[SpeakerSpan] = []
        for index, current in enumerate(spans):
            previous = spans[index - 1] if index > 0 else None
            following = spans[index + 1] if index + 1 < len(spans) else None

            if (
                previous is not None
                and following is not None
                and previous.speaker_id == following.speaker_id
                and current.speaker_id != previous.speaker_id
                and (current.end - current.start) <= short_span_flip_seconds
            ):
                smoothed.append(
                    SpeakerSpan(
                        start=current.start,
                        end=current.end,
                        speaker_id=previous.speaker_id,
                    )
                )
            else:
                smoothed.append(current)

        return ProcessingPipeline._merge_adjacent_same_speaker_spans(smoothed)

    @staticmethod
    def _merge_adjacent_same_speaker_spans(speaker_spans: list[SpeakerSpan]) -> list[SpeakerSpan]:
        """Склеить соседние или пересекающиеся интервалы одного и того же спикера."""
        if not speaker_spans:
            return []

        merged: list[SpeakerSpan] = [speaker_spans[0]]
        for span in speaker_spans[1:]:
            last = merged[-1]
            if span.speaker_id == last.speaker_id and span.start <= last.end + 0.05:
                merged[-1] = SpeakerSpan(
                    start=last.start,
                    end=max(last.end, span.end),
                    speaker_id=last.speaker_id,
                )
            else:
                merged.append(span)
        return merged

    @staticmethod
    def _compose_text_from_words(words: list[WordItem]) -> str:
        """Собрать текст сегмента из списка слов, сохраняя пробелы где это возможно."""
        tokens = [word.word for word in words if word.word.strip()]
        if not tokens:
            return ""
        if any(token[:1].isspace() for token in tokens):
            return "".join(tokens).strip()
        return " ".join(tokens).strip()

    def _build_segments_for_item(
        self,
        item: dict,
        speaker_spans: list[SpeakerSpan],
        speaker_labels: dict[str, str],
        nearest_speaker_distance_seconds: float,
    ) -> list[SegmentItem]:
        """Построить итоговые сегменты для одного raw-сегмента WhisperX."""
        start = float(item.get("start", 0.0) or 0.0)
        end = float(item.get("end", start) or start)
        fallback_speaker_id = (
            self._select_speaker(
                start,
                end,
                speaker_spans,
                nearest_speaker_distance_seconds=nearest_speaker_distance_seconds,
            )
            or "speaker_01"
        )
        fallback_speaker = speaker_labels.setdefault(
            fallback_speaker_id,
            f"Speaker {len(speaker_labels) + 1}",
        )

        words = self._build_word_items(
            raw_words=item.get("words", []),
            fallback_speaker_id=fallback_speaker_id,
            speaker_spans=speaker_spans,
            speaker_labels=speaker_labels,
            nearest_speaker_distance_seconds=nearest_speaker_distance_seconds,
        )
        grouped_segments = self._group_words_into_segments(words)
        if grouped_segments:
            return grouped_segments

        return [
            SegmentItem(
                start=start,
                end=end,
                text=str(item.get("text", "")).strip(),
                speaker_id=fallback_speaker_id,
                speaker=fallback_speaker,
                words=words,
            )
        ]

    def _build_word_items(
        self,
        raw_words: list[dict],
        fallback_speaker_id: str,
        speaker_spans: list[SpeakerSpan],
        speaker_labels: dict[str, str],
        nearest_speaker_distance_seconds: float,
    ) -> list[WordItem]:
        """Назначить спикера каждому слову на основе его таймкодов."""
        words: list[WordItem] = []
        for raw_word in raw_words:
            word_start = raw_word.get("start")
            word_end = raw_word.get("end")
            word_speaker_id = (
                self._select_speaker(
                    float(word_start),
                    float(word_end),
                    speaker_spans,
                    nearest_speaker_distance_seconds=nearest_speaker_distance_seconds,
                )
                if word_start is not None and word_end is not None
                else fallback_speaker_id
            )
            word_speaker_id = word_speaker_id or fallback_speaker_id
            word_speaker = speaker_labels.setdefault(
                word_speaker_id,
                f"Speaker {len(speaker_labels) + 1}",
            )
            words.append(
                WordItem(
                    word=str(raw_word.get("word", "")),
                    start=float(word_start) if word_start is not None else None,
                    end=float(word_end) if word_end is not None else None,
                    speaker_id=word_speaker_id,
                    speaker=word_speaker,
                    score=float(raw_word["score"]) if raw_word.get("score") is not None else None,
                )
            )
        return words

    def _group_words_into_segments(self, words: list[WordItem]) -> list[SegmentItem]:
        """Собрать последовательные слова одного спикера в отдельные сегменты."""
        if not words:
            return []

        valid_words = [word for word in words if word.start is not None and word.end is not None]
        if not valid_words:
            return []

        grouped_segments: list[SegmentItem] = []
        current_group: list[WordItem] = []
        current_speaker_id: str | None = None
        current_speaker_name: str | None = None

        for word in words:
            word_speaker_id = word.speaker_id or current_speaker_id or "speaker_01"
            word_speaker_name = word.speaker or current_speaker_name or "Speaker 1"

            if not current_group:
                current_group = [word]
                current_speaker_id = word_speaker_id
                current_speaker_name = word_speaker_name
                continue

            if word_speaker_id == current_speaker_id:
                current_group.append(word)
                continue

            segment = self._segment_from_word_group(
                current_group,
                current_speaker_id or "speaker_01",
                current_speaker_name or "Speaker 1",
            )
            if segment is not None:
                grouped_segments.append(segment)

            current_group = [word]
            current_speaker_id = word_speaker_id
            current_speaker_name = word_speaker_name

        segment = self._segment_from_word_group(
            current_group,
            current_speaker_id or "speaker_01",
            current_speaker_name or "Speaker 1",
        )
        if segment is not None:
            grouped_segments.append(segment)

        return grouped_segments

    def _segment_from_word_group(
        self,
        words: list[WordItem],
        speaker_id: str,
        speaker_name: str,
    ) -> SegmentItem | None:
        """Преобразовать группу слов одного спикера в итоговый сегмент."""
        valid_words = [word for word in words if word.start is not None and word.end is not None]
        if not valid_words:
            return None

        text = self._compose_text_from_words(words)
        if not text:
            return None

        return SegmentItem(
            start=float(valid_words[0].start),
            end=float(valid_words[-1].end),
            text=text,
            speaker_id=speaker_id,
            speaker=speaker_name,
            words=words,
        )

    @staticmethod
    def _select_speaker(
        start: float,
        end: float,
        speaker_spans: list[SpeakerSpan],
        nearest_speaker_distance_seconds: float,
    ) -> str | None:
        """Выбрать лучшего спикера по пересечению, затем по близости."""
        if not speaker_spans:
            return None

        best_overlap = 0.0
        best_speaker: str | None = None
        midpoint = (start + end) / 2
        best_distance = float("inf")

        for span in speaker_spans:
            # Основное правило: выбираем того спикера, чей интервал сильнее всего
            # пересекается с текущим сегментом или словом.
            overlap = max(0.0, min(end, span.end) - max(start, span.start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = span.speaker_id

            # Если пересечения нет совсем, берем ближайший по времени интервал.
            distance = min(abs(midpoint - span.start), abs(midpoint - span.end))
            if distance < best_distance:
                best_distance = distance
                if best_overlap == 0:
                    best_speaker = span.speaker_id

        if best_overlap == 0 and best_distance > nearest_speaker_distance_seconds:
            return None
        return best_speaker


def rename_speakers(result: TranscriptResult, rename_map: dict[str, str]) -> TranscriptResult:
    """Применить пользовательские имена спикеров к сегментам и словам."""
    for speaker_id, new_name in rename_map.items():
        cleaned_name = new_name.strip()
        if cleaned_name:
            result.speaker_names[speaker_id] = cleaned_name

    # Обновляем уже собранные сегменты и слова, чтобы UI и экспорт сразу
    # работали с новыми именами без повторной обработки аудио.
    for segment in result.segments:
        segment.speaker = result.speaker_names.get(segment.speaker_id, segment.speaker)
        for word in segment.words:
            if word.speaker_id:
                word.speaker = result.speaker_names.get(word.speaker_id, word.speaker)

    result.full_text = " ".join(segment.text for segment in result.segments).strip()
    return result


def build_rename_rows(result: TranscriptResult) -> list[list[str]]:
    """Подготовить строки для таблицы переименования спикеров."""
    rows: list[list[str]] = []
    for speaker_id, speaker_name in sorted(result.speaker_names.items()):
        rows.append([speaker_id, speaker_name, speaker_name])
    return rows


def build_speaker_summary(result: TranscriptResult) -> str:
    """Сгруппировать текст результата по именам спикеров."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for segment in result.segments:
        grouped[segment.speaker].append(segment.text.strip())
    return "\n\n".join(f"{speaker}\n" + "\n".join(texts) for speaker, texts in grouped.items())
