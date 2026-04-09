"""Сборка и связывание Gradio-интерфейса локального приложения."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import gradio as gr

from .config import load_app_config
from .exceptions import AppError
from .models import ProcessingOptions, TranscriptResult
from .pipeline import ProcessingPipeline, build_rename_rows, build_speaker_summary, rename_speakers
from .utils.audio import probe_media
from .utils.environment import cuda_available, set_local_runtime_flags
from .utils.files import ensure_directory, is_supported_media
from .utils.formatting import build_segments_text, summarize_results_for_dropdown

# Короткий список часто используемых языков делает выпадающий список компактным,
# а для редких случаев остается отдельное поле ручного ввода кода языка.
COMMON_LANGUAGE_CHOICES = [
    "auto",
    "ru",
    "en",
    "de",
    "es",
    "fr",
    "it",
    "uk",
    "pt",
    "tr",
    "pl",
    "kk",
    "ja",
    "zh",
]

# Это набор имен моделей WhisperX, которые показываем прямо в интерфейсе.
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]
SPEAKER_SMOOTHING_CHOICES = [
    ("Среднее", "medium"),
    ("Мягкое", "soft"),
    ("Агрессивное", "aggressive"),
    ("Без сглаживания", "off"),
]
# Стили держим рядом с UI, чтобы не тащить отдельный frontend-пайплайн.
APP_CSS = """
.app-shell {max-width: 1200px; margin: 0 auto;}
.status {padding: 12px 14px; border-radius: 12px; font-weight: 600;}
.status.ok {background: #eaf6ef; color: #1b5e37; border: 1px solid #c6e6d2;}
footer {display: none !important;}
"""
# Для текущего интерфейса достаточно базовой темы без отдельной дизайн-системы.
APP_THEME = gr.themes.Soft(primary_hue="slate", secondary_hue="blue")
DEFAULT_PROGRESS = gr.Progress(track_tqdm=False)
logger = logging.getLogger(__name__)


class AppController:
    def __init__(self) -> None:
        """Создать общие сервисы, которые используют обработчики UI."""
        self.config = load_app_config()
        set_local_runtime_flags(self.config.disable_pyannote_telemetry)
        self.pipeline = ProcessingPipeline(self.config)
        logger.info("Контроллер UI инициализирован. Каталог результатов: %s", self.config.output_dir)

    def describe_files(self, file_paths: list[str] | None) -> tuple[list[list[str]], str]:
        """Проверить выбранные файлы до запуска основной обработки."""
        if not file_paths:
            return [], "Файлы не выбраны."
        rows: list[list[str]] = []
        messages: list[str] = []
        for file_path in file_paths:
            try:
                info = probe_media(file_path)
                rows.append(
                    [
                        info.name,
                        f"{info.duration_seconds:.2f}",
                        info.extension,
                        "video" if info.is_video else "audio",
                        info.path,
                    ]
                )
            except AppError as exc:
                messages.append(f"{Path(file_path).name}: {exc.message}")
        message = "\n".join(messages) if messages else f"Загружено файлов: {len(rows)}"
        return rows, message

    def process(
        self,
        file_paths: list[str] | None,
        whisper_model: str,
        device: str,
        language_choice: str,
        custom_language: str,
        diarization_enabled: bool,
        min_speakers: float | None,
        max_speakers: float | None,
        speaker_smoothing: str,
        align_words: bool,
        output_dir: str,
        batch_size: float,
        progress: gr.Progress = DEFAULT_PROGRESS,
    ) -> tuple[Any, ...]:
        """Провалидировать ввод, запустить обработку и собрать выходы для UI."""
        if not file_paths:
            raise gr.Error("Выберите хотя бы один файл.")
        logger.info("Запрошена обработка %s файлов.", len(file_paths))

        invalid = [Path(path).name for path in file_paths if not is_supported_media(path)]
        if invalid:
            raise gr.Error(f"Неподдерживаемые файлы: {', '.join(invalid)}")

        language = custom_language.strip() or language_choice
        if diarization_enabled and min_speakers and max_speakers and int(min_speakers) > int(max_speakers):
            raise gr.Error("Минимальное количество спикеров не может быть больше максимального.")
        target_output_dir = ensure_directory(output_dir or self.config.output_dir)
        # Значения из UI приходят в разнородном виде, поэтому сначала приводим
        # их к одной нормализованной структуре настроек.
        options = ProcessingOptions(
            whisper_model=whisper_model,
            device=device.lower(),
            language=language,
            diarization_enabled=diarization_enabled,
            min_speakers=int(min_speakers) if diarization_enabled and min_speakers else None,
            max_speakers=int(max_speakers) if diarization_enabled and max_speakers else None,
            speaker_smoothing=speaker_smoothing,
            align_words=align_words,
            output_dir=str(target_output_dir),
            batch_size=int(batch_size),
        )

        logs: list[str] = []
        status_message = "Ожидание"

        def on_status(stage: str, value: float, message: str) -> None:
            """Передать обновление пайплайна в прогресс-бар Gradio."""
            nonlocal status_message
            status_message = f"{stage}: {message}"
            logs.append(message)
            progress(value, desc=message)

        try:
            results = self.pipeline.process_files(file_paths, options, on_status)
            logger.info("Обработка завершена успешно. Получено результатов: %s", len(results))
            serialized = [item.to_dict() for item in results]
            selected = serialized[0]
            dropdown_choices = summarize_results_for_dropdown(serialized)
            selected_result = TranscriptResult.from_dict(selected)
            return (
                f"<div class='status ok'>{status_message}</div>",
                "\n".join(logs + self._collect_result_logs(results)),
                serialized,
                gr.update(choices=dropdown_choices, value=selected["source_file"]),
                selected["full_text"],
                build_segments_text(selected_result),
                build_speaker_summary(selected_result),
                build_rename_rows(selected_result),
                selected["output_files"].get("txt"),
                selected["output_files"].get("json"),
                selected["output_files"].get("srt"),
                selected["output_files"].get("docx"),
            )
        except AppError as exc:
            logger.warning("Ошибка обработки в UI: %s", exc.message)
            detail = f"\n{exc.details}" if exc.details else ""
            raise gr.Error(f"{exc.message}{detail}") from exc

    def show_selected_result(self, selected_file: str, state: list[dict]) -> tuple[Any, ...]:
        """Показать ранее обработанный файл из состояния в памяти."""
        if not selected_file or not state:
            return "", "", "", [], None, None, None, None
        result = self._find_result(selected_file, state)
        logger.info("Показ результата для файла: %s", selected_file)
        return (
            result.full_text,
            build_segments_text(result),
            build_speaker_summary(result),
            build_rename_rows(result),
            result.output_files.get("txt"),
            result.output_files.get("json"),
            result.output_files.get("srt"),
            result.output_files.get("docx"),
        )

    def apply_speaker_renames(
        self,
        selected_file: str,
        rename_rows: list[list[str]] | None,
        state: list[dict],
    ) -> tuple[Any, ...]:
        """Сохранить новые имена спикеров в выбранный результат."""
        if not selected_file or not state:
            raise gr.Error("Сначала обработайте файл.")
        result = self._find_result(selected_file, state)
        rename_map: dict[str, str] = {}
        for row in rename_rows or []:
            if len(row) >= 3:
                rename_map[str(row[0])] = str(row[2])
        updated = rename_speakers(result, rename_map)
        logger.info("Обновлены имена спикеров для файла: %s", selected_file)
        self._store_result(updated, state)
        return (
            state,
            build_segments_text(updated),
            build_speaker_summary(updated),
            build_rename_rows(updated),
        )

    def export_selected(
        self,
        selected_file: str,
        output_dir: str,
        state: list[dict],
    ) -> tuple[Any, ...]:
        """Повторно экспортировать выбранный результат с учетом новых имен."""
        if not selected_file or not state:
            raise gr.Error("Сначала обработайте файл.")
        result = self._find_result(selected_file, state)
        target_dir = ensure_directory(output_dir or self.config.output_dir)
        updated = self.pipeline.export_result(result, target_dir)
        logger.info("Повторный экспорт файла %s в %s", selected_file, target_dir)
        self._store_result(updated, state)
        return (
            state,
            updated.output_files.get("txt"),
            updated.output_files.get("json"),
            updated.output_files.get("srt"),
            updated.output_files.get("docx"),
        )

    @staticmethod
    def _collect_result_logs(results: list[TranscriptResult]) -> list[str]:
        """Показать предупреждения рядом с пошаговым логом обработки."""
        messages: list[str] = []
        for result in results:
            messages.extend(result.warnings)
        return messages

    @staticmethod
    def _find_result(selected_file: str, state: list[dict]) -> TranscriptResult:
        """Найти сериализованный результат по выбранному имени файла."""
        for item in state:
            if item["source_file"] == selected_file:
                return TranscriptResult.from_dict(item)
        raise gr.Error(f"Результат для {selected_file} не найден.")

    @staticmethod
    def _store_result(result: TranscriptResult, state: list[dict]) -> None:
        """Заменить сохраненный результат после переименования или экспорта."""
        for index, item in enumerate(state):
            if item["source_file"] == result.source_file:
                state[index] = result.to_dict()
                return


def create_ui() -> gr.Blocks:
    """Собрать интерфейс Gradio и связать все обработчики событий."""
    controller = AppController()
    default_output_dir = str(controller.config.output_dir)
    detected_device = "CUDA" if cuda_available() else "CPU"

    with gr.Blocks(title="Local WhisperX Transcriber") as demo:
        results_state = gr.State([])

        with gr.Column(elem_classes=["app-shell"]):
            gr.Markdown(
                """
                # Local WhisperX Transcriber
                Полностью локальная транскрибация аудио и видео через WhisperX и pyannote-audio.
                """
            )

            with gr.Row():
                with gr.Column(scale=5):
                    upload = gr.File(
                        label="Аудио или видео",
                        file_count="multiple",
                        file_types=["audio", "video"],
                        type="filepath",
                    )
                    file_table = gr.Dataframe(
                        headers=["name", "duration_sec", "ext", "type", "path"],
                        datatype=["str", "str", "str", "str", "str"],
                        row_count=5,
                        wrap=True,
                        interactive=False,
                        label="Файлы",
                    )
                    upload_note = gr.Markdown("Файлы не выбраны.")

                with gr.Column(scale=4):
                    whisper_model = gr.Dropdown(
                        choices=WHISPER_MODELS,
                        value="large-v3",
                        label="Модель WhisperX",
                    )
                    device = gr.Dropdown(
                        choices=["CPU", "CUDA"],
                        value=detected_device,
                        label="Устройство",
                    )
                    language_choice = gr.Dropdown(
                        choices=COMMON_LANGUAGE_CHOICES,
                        value="auto",
                        label="Язык",
                    )
                    custom_language = gr.Textbox(
                        label="Другой код языка",
                        placeholder="Например: nl, sv, ar",
                    )
                    diarization_enabled = gr.Checkbox(value=True, label="Включить diarization")
                    min_speakers = gr.Number(value=1, precision=0, label="Мин. спикеров")
                    max_speakers = gr.Number(value=8, precision=0, label="Макс. спикеров")
                    speaker_smoothing = gr.Dropdown(
                        choices=SPEAKER_SMOOTHING_CHOICES,
                        value="medium",
                        label="Сглаживание спикеров",
                        info="Снижает ложные короткие переключения между спикерами.",
                    )
                    align_words = gr.Checkbox(value=True, label="Выравнивание слов по времени")
                    batch_size = gr.Number(value=16, precision=0, label="Batch size")
                    output_dir = gr.Textbox(value=default_output_dir, label="Папка результатов")
                    run_button = gr.Button("Запустить обработку", variant="primary")

            status_html = gr.HTML("<div class='status ok'>Ожидание запуска</div>")
            logs = gr.Textbox(label="Лог обработки", lines=10, buttons=["copy"])

            with gr.Row():
                result_selector = gr.Dropdown(label="Результат файла", choices=[], interactive=True)
                export_button = gr.Button("Экспортировать заново")

            with gr.Row():
                with gr.Column(scale=6):
                    full_text = gr.Textbox(label="Полный текст", lines=10, buttons=["copy"])
                    segments_text = gr.Textbox(label="Текст по сегментам", lines=14, buttons=["copy"])
                    speakers_text = gr.Textbox(label="Текст по спикерам", lines=14, buttons=["copy"])
                with gr.Column(scale=4):
                    rename_table = gr.Dataframe(
                        headers=["speaker_id", "current_name", "new_name"],
                        datatype=["str", "str", "str"],
                        row_count=6,
                        interactive=True,
                        label="Переименование спикеров",
                    )
                    rename_button = gr.Button("Применить имена")
                    export_txt = gr.File(label="TXT")
                    export_json = gr.File(label="JSON")
                    export_srt = gr.File(label="SRT")
                    export_docx = gr.File(label="DOCX")

            upload.change(
                controller.describe_files,
                inputs=[upload],
                outputs=[file_table, upload_note],
            )
            run_button.click(
                controller.process,
                inputs=[
                    upload,
                    whisper_model,
                    device,
                    language_choice,
                    custom_language,
                    diarization_enabled,
                    min_speakers,
                    max_speakers,
                    speaker_smoothing,
                    align_words,
                    output_dir,
                    batch_size,
                ],
                outputs=[
                    status_html,
                    logs,
                    results_state,
                    result_selector,
                    full_text,
                    segments_text,
                    speakers_text,
                    rename_table,
                    export_txt,
                    export_json,
                    export_srt,
                    export_docx,
                ],
            )
            result_selector.change(
                controller.show_selected_result,
                inputs=[result_selector, results_state],
                outputs=[
                    full_text,
                    segments_text,
                    speakers_text,
                    rename_table,
                    export_txt,
                    export_json,
                    export_srt,
                    export_docx,
                ],
            )
            rename_button.click(
                controller.apply_speaker_renames,
                inputs=[result_selector, rename_table, results_state],
                outputs=[results_state, segments_text, speakers_text, rename_table],
            )
            export_button.click(
                controller.export_selected,
                inputs=[result_selector, output_dir, results_state],
                outputs=[results_state, export_txt, export_json, export_srt, export_docx],
            )

    return demo
