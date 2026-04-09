"""Помощники экспорта в TXT, JSON, SRT и DOCX."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document

from ..exceptions import ExportError
from ..models import TranscriptResult
from ..utils.files import result_directory, sanitize_filename
from ..utils.formatting import (
    build_segments_text,
    build_speakers_text,
    format_segment_line,
    to_srt_timestamp,
)


class ExportService:
    def export_all(self, result: TranscriptResult, output_root: str | Path) -> dict[str, str]:
        """Записать все поддерживаемые форматы для одного результата."""
        output_dir = result_directory(output_root, result.source_file)
        base_name = sanitize_filename(Path(result.source_file).stem)
        txt_path = output_dir / f"{base_name}.txt"
        json_path = output_dir / f"{base_name}.json"
        srt_path = output_dir / f"{base_name}.srt"
        docx_path = output_dir / f"{base_name}.docx"
        output_files = {
            "txt": str(txt_path.resolve()),
            "json": str(json_path.resolve()),
            "srt": str(srt_path.resolve()),
            "docx": str(docx_path.resolve()),
        }
        # Сохраняем абсолютные пути, чтобы UI мог сразу отдать готовые файлы.
        result.output_files = output_files

        try:
            self._write_txt(result, txt_path)
            self._write_json(result, json_path)
            self._write_srt(result, srt_path)
            self._write_docx(result, docx_path)
        except Exception as exc:
            raise ExportError("Не удалось экспортировать результат.", str(exc)) from exc

        return output_files

    def _write_txt(self, result: TranscriptResult, path: Path) -> None:
        """Записать человекочитаемый TXT с несколькими представлениями текста."""
        content = [
            "FULL TEXT",
            result.full_text.strip(),
            "",
            "SEGMENTS",
            build_segments_text(result),
            "",
            "BY SPEAKER",
            build_speakers_text(result),
        ]
        path.write_text("\n".join(content).strip() + "\n", encoding="utf-8")

    def _write_json(self, result: TranscriptResult, path: Path) -> None:
        """Сохранить полный структурированный результат для повторного использования."""
        payload = result.to_dict()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_srt(self, result: TranscriptResult, path: Path) -> None:
        """Сформировать классические SRT-блоки по сегментам транскрипта."""
        blocks: list[str] = []
        for index, segment in enumerate(result.segments, start=1):
            block = [
                str(index),
                f"{to_srt_timestamp(segment.start)} --> {to_srt_timestamp(segment.end)}",
                f"{segment.speaker}: {segment.text.strip()}",
            ]
            blocks.append("\n".join(block))
        path.write_text("\n\n".join(blocks).strip() + "\n", encoding="utf-8")

    def _write_docx(self, result: TranscriptResult, path: Path) -> None:
        """Создать простой DOCX-документ для ручного просмотра результата."""
        document = Document()
        document.add_heading("Transcription Result", level=1)
        document.add_paragraph(f"Source file: {result.source_file}")
        document.add_paragraph(f"Language: {result.language}")
        document.add_paragraph(f"Duration: {result.duration_seconds:.2f} seconds")
        document.add_heading("Segments", level=2)
        for segment in result.segments:
            document.add_paragraph(
                format_segment_line(segment.start, segment.end, segment.speaker, segment.text)
            )
        document.add_heading("Full Text", level=2)
        document.add_paragraph(result.full_text.strip())
        document.save(path)
