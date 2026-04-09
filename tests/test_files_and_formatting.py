from __future__ import annotations

from src.local_whisperx_app.models import SegmentItem, TranscriptResult
from src.local_whisperx_app.utils.files import is_supported_media, sanitize_filename
from src.local_whisperx_app.utils.formatting import (
    build_segments_text,
    build_speakers_text,
    format_timestamp,
    summarize_results_for_dropdown,
    to_srt_timestamp,
)


def _build_result() -> TranscriptResult:
    return TranscriptResult(
        source_file="meeting.wav",
        audio_source="G:/audio/meeting.wav",
        created_at="2026-04-09T12:00:00+00:00",
        language="ru",
        duration_seconds=12.5,
        settings={"device": "cpu"},
        full_text="Привет мир Пока",
        segments=[
            SegmentItem(start=0.0, end=1.2, text="Привет мир", speaker_id="spk_1", speaker="Alice"),
            SegmentItem(start=1.3, end=2.4, text="Пока", speaker_id="spk_2", speaker="Bob"),
        ],
        speaker_names={"spk_1": "Alice", "spk_2": "Bob"},
    )


def test_sanitize_filename_replaces_unsafe_characters() -> None:
    assert sanitize_filename(" demo: file?.wav ") == "demo_file_.wav"
    assert sanitize_filename("///") == "result"


def test_webm_is_supported_media() -> None:
    assert is_supported_media("demo.webm") is True


def test_formatters_build_expected_text_views() -> None:
    result = _build_result()

    assert format_timestamp(1.234) == "00:00:01.234"
    assert to_srt_timestamp(1.234) == "00:00:01,234"
    assert "Alice: Привет мир" in build_segments_text(result)
    assert "Bob\nПока" in build_speakers_text(result)


def test_dropdown_summary_uses_source_filenames() -> None:
    payloads = [{"source_file": "a.wav"}, {"source_file": "b.wav"}]
    assert summarize_results_for_dropdown(payloads) == ["a.wav", "b.wav"]
