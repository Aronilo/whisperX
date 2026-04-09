from __future__ import annotations

from pathlib import Path

from src.local_whisperx_app.config import AppConfig
from src.local_whisperx_app.models import MediaFileInfo, ProcessingOptions, SpeakerSpan
from src.local_whisperx_app.pipeline import ProcessingPipeline, rename_speakers


def _build_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        project_root=tmp_path,
        temp_dir=tmp_path / "temp",
        output_dir=tmp_path / "output",
        model_cache_dir=tmp_path / "models",
        log_dir=tmp_path / "logs",
        config_path=tmp_path / "config.local.yaml",
    )


def _build_options(tmp_path: Path) -> ProcessingOptions:
    return ProcessingOptions(
        whisper_model="tiny",
        device="cpu",
        language="ru",
        diarization_enabled=True,
        min_speakers=1,
        max_speakers=2,
        speaker_smoothing="medium",
        align_words=True,
        output_dir=str(tmp_path / "exports"),
        batch_size=4,
    )


def test_process_file_merges_transcript_and_speakers(tmp_path: Path, monkeypatch) -> None:
    pipeline = ProcessingPipeline(_build_config(tmp_path))
    options = _build_options(tmp_path)

    session_dir = tmp_path / "temp" / "session_test"
    session_dir.mkdir(parents=True, exist_ok=True)
    cleaned: list[Path] = []

    monkeypatch.setattr(
        "src.local_whisperx_app.pipeline.probe_media",
        lambda _: MediaFileInfo(
            name="sample.wav",
            path=str(tmp_path / "sample.wav"),
            extension=".wav",
            duration_seconds=3.0,
            is_video=False,
        ),
    )
    monkeypatch.setattr("src.local_whisperx_app.pipeline.create_session_dir", lambda _: session_dir)
    monkeypatch.setattr(
        "src.local_whisperx_app.pipeline.clean_directory",
        lambda path: cleaned.append(Path(path)),
    )
    monkeypatch.setattr(
        "src.local_whisperx_app.pipeline.convert_media_to_wav",
        lambda source, target: str(target),
    )
    monkeypatch.setattr(
        pipeline.transcription_service,
        "transcribe",
        lambda *_: (
            {
                "language": "ru",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.0,
                        "text": "Привет",
                        "words": [{"word": "Привет", "start": 0.0, "end": 1.0, "score": 0.99}],
                    }
                ],
            },
            [],
        ),
    )
    monkeypatch.setattr(
        pipeline.diarization_service,
        "diarize",
        lambda *_: [SpeakerSpan(start=0.0, end=1.0, speaker_id="SPEAKER_00")],
    )
    monkeypatch.setattr(
        pipeline.export_service,
        "export_all",
        lambda result, output_dir: {"json": str(Path(output_dir) / "sample.json")},
    )

    events: list[tuple[str, float, str]] = []
    result = pipeline.process_file("sample.wav", options, lambda stage, progress, message: events.append((stage, progress, message)))

    assert result.source_file == "sample.wav"
    assert result.segments[0].speaker == "Speaker 1"
    assert result.output_files["json"].endswith("sample.json")
    assert cleaned == [session_dir]
    assert [stage for stage, _, _ in events][-1] == "completed"


def test_process_file_splits_one_whisper_segment_into_multiple_speakers(tmp_path: Path, monkeypatch) -> None:
    pipeline = ProcessingPipeline(_build_config(tmp_path))
    options = _build_options(tmp_path)

    session_dir = tmp_path / "temp" / "session_split"
    session_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        "src.local_whisperx_app.pipeline.probe_media",
        lambda _: MediaFileInfo(
            name="meeting.wav",
            path=str(tmp_path / "meeting.wav"),
            extension=".wav",
            duration_seconds=4.0,
            is_video=False,
        ),
    )
    monkeypatch.setattr("src.local_whisperx_app.pipeline.create_session_dir", lambda _: session_dir)
    monkeypatch.setattr("src.local_whisperx_app.pipeline.clean_directory", lambda _: None)
    monkeypatch.setattr("src.local_whisperx_app.pipeline.convert_media_to_wav", lambda *_: None)
    monkeypatch.setattr(
        pipeline.transcription_service,
        "transcribe",
        lambda *_: (
            {
                "language": "ru",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 2.0,
                        "text": "Привет как дела",
                        "words": [
                            {"word": "Привет", "start": 0.0, "end": 0.4, "score": 0.99},
                            {"word": "как", "start": 0.45, "end": 0.8, "score": 0.98},
                            {"word": "дела", "start": 1.25, "end": 1.7, "score": 0.97},
                        ],
                    }
                ],
            },
            [],
        ),
    )
    monkeypatch.setattr(
        pipeline.diarization_service,
        "diarize",
        lambda *_: [
            SpeakerSpan(start=0.0, end=0.95, speaker_id="SPEAKER_00"),
            SpeakerSpan(start=1.0, end=2.0, speaker_id="SPEAKER_01"),
        ],
    )
    monkeypatch.setattr(pipeline.export_service, "export_all", lambda *_: {})

    result = pipeline.process_file("meeting.wav", options, lambda *_: None)

    assert len(result.segments) == 2
    assert result.segments[0].speaker_id == "SPEAKER_00"
    assert result.segments[0].text == "Привет как"
    assert result.segments[1].speaker_id == "SPEAKER_01"
    assert result.segments[1].text == "дела"


def test_rename_speakers_updates_segment_names(tmp_path: Path, monkeypatch) -> None:
    pipeline = ProcessingPipeline(_build_config(tmp_path))
    options = _build_options(tmp_path)

    monkeypatch.setattr(
        "src.local_whisperx_app.pipeline.probe_media",
        lambda _: MediaFileInfo(
            name="sample.wav",
            path=str(tmp_path / "sample.wav"),
            extension=".wav",
            duration_seconds=3.0,
            is_video=False,
        ),
    )
    monkeypatch.setattr(
        "src.local_whisperx_app.pipeline.create_session_dir",
        lambda _: tmp_path / "temp" / "session_test_two",
    )
    monkeypatch.setattr("src.local_whisperx_app.pipeline.clean_directory", lambda _: None)
    monkeypatch.setattr("src.local_whisperx_app.pipeline.convert_media_to_wav", lambda *_: None)
    monkeypatch.setattr(
        pipeline.transcription_service,
        "transcribe",
        lambda *_: (
            {
                "language": "ru",
                "segments": [{"start": 0.0, "end": 1.0, "text": "Тест", "words": []}],
            },
            [],
        ),
    )
    monkeypatch.setattr(
        pipeline.diarization_service,
        "diarize",
        lambda *_: [SpeakerSpan(start=0.0, end=1.0, speaker_id="speaker_01")],
    )
    monkeypatch.setattr(pipeline.export_service, "export_all", lambda *_: {})

    result = pipeline.process_file("sample.wav", options, lambda *_: None)
    renamed = rename_speakers(result, {"speaker_01": "Иван"})

    assert renamed.segments[0].speaker == "Иван"
    assert renamed.speaker_names["speaker_01"] == "Иван"
