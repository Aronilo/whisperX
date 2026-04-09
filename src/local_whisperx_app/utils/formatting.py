"""Форматирующие утилиты для UI и экспортируемого текста."""

from __future__ import annotations

from collections import defaultdict

from ..models import TranscriptResult


def format_timestamp(seconds: float | None) -> str:
    """Преобразовать секунды в строку HH:MM:SS.mmm для отображения."""
    if seconds is None:
        return "--:--:--"
    total_milliseconds = max(int(round(seconds * 1000)), 0)
    total_seconds, milliseconds = divmod(total_milliseconds, 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"


def format_segment_line(start: float, end: float, speaker: str, text: str) -> str:
    """Сформировать одну строку сегмента для текстовых представлений."""
    return f"[{format_timestamp(start)[:8]} - {format_timestamp(end)[:8]}] {speaker}: {text.strip()}"


def to_srt_timestamp(seconds: float) -> str:
    """Преобразовать секунды в формат таймкода SRT."""
    total_milliseconds = max(int(round(seconds * 1000)), 0)
    total_seconds, milliseconds = divmod(total_milliseconds, 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def build_segments_text(result: TranscriptResult) -> str:
    """Собрать все сегменты в текстовый вид для UI и TXT-экспорта."""
    return "\n".join(
        format_segment_line(segment.start, segment.end, segment.speaker, segment.text)
        for segment in result.segments
    )


def build_speakers_text(result: TranscriptResult) -> str:
    """Сгруппировать текст транскрипта по именам спикеров."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for segment in result.segments:
        grouped[segment.speaker].append(segment.text.strip())

    blocks: list[str] = []
    for speaker, texts in grouped.items():
        blocks.append(f"{speaker}\n" + "\n".join(texts))
    return "\n\n".join(blocks)


def summarize_results_for_dropdown(results: list[dict]) -> list[str]:
    """Сделать список результатов компактным, оставив только имена файлов."""
    return [item["source_file"] for item in results]
