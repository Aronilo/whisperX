# Local WhisperX Transcriber

Локальное desktop/web-приложение для транскрибации аудио и видео на Windows с использованием `WhisperX` для ASR и `pyannote-audio` для diarization. Приложение ничего не отправляет во внешние API во время обработки: аудио, текст и результаты остаются на машине пользователя.

## Почему выбран Gradio

Для этого проекта выбран `Gradio`:

- быстро поднимается как локальный web UI без отдельного frontend-сборщика;
- хорошо работает на Windows;
- упрощает сопровождение и расширение;
- позволяет сохранить backend как обычные Python-модули, а не смешивать UI и обработку в одном файле.

## Возможности

- загрузка `mp3`, `wav`, `m4a`, `mp4`, `mov`, `mkv`, `webm`;
- локальная транскрибация через `WhisperX`;
- diarization через `pyannote-audio`;
- таймкоды сегментов и слов;
- экспорт в `txt`, `json`, `srt`, `docx`;
- ручное переименование спикеров перед повторным экспортом;
- последовательная пакетная обработка нескольких файлов;
- временные файлы складываются в папку проекта `temp/` и удаляются после завершения.

## Структура проекта

```text
whisperx/
  app.py
  main.py
  requirements.txt
  config.example.yaml
  README.md
  docs/
    interface_example.md
  examples/
    sample_result.json
    output_structure.txt
  output/
  temp/
  src/
    local_whisperx_app/
      __init__.py
      config.py
      exceptions.py
      models.py
      pipeline.py
      ui.py
      services/
        diarization_service.py
        export_service.py
        transcription_service.py
      utils/
        audio.py
        environment.py
        files.py
        formatting.py
```

## Системные требования

- Windows 10/11
- Python 3.10 или 3.11
- `ffmpeg` и `ffprobe` в `PATH`
- для GPU-режима: совместимая NVIDIA CUDA-среда и CUDA-версия PyTorch

## Установка на Windows

### 1. Установите FFmpeg

Пример через `winget`:

```powershell
winget install Gyan.FFmpeg
```

Проверьте:

```powershell
ffmpeg -version
ffprobe -version
```

### 2. Создайте виртуальное окружение

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 3. Установите PyTorch

CPU-вариант:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

CUDA-вариант:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Если у вас другая версия CUDA, используйте соответствующий индекс с официальной страницы PyTorch.

### 4. Установите зависимости проекта

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Для разработки и проверок:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### 5. Подготовьте конфиг

```powershell
Copy-Item config.example.yaml config.local.yaml
```

Заполните при необходимости `hf_token` в `config.local.yaml`.

## Hugging Face token для diarization

`pyannote` может потребовать токен только для первой загрузки модели diarization. После загрузки модель будет кэширована локально и может использоваться локально.

Что нужно сделать:

1. Создать read-token в Hugging Face.
2. Принять условия модели `pyannote/speaker-diarization-community-1`.
3. Указать токен в `config.local.yaml`:

```yaml
hf_token: "hf_your_token_here"
```

Либо через переменную окружения:

```powershell
$env:HF_TOKEN="hf_your_token_here"
```

Чтобы сразу скачать модель diarization внутрь проекта и дальше работать без
сетевого запроса к Hugging Face, можно выполнить:

```powershell
.\.venv\Scripts\python.exe .\scripts\download_pyannote_model.py
```

Если модель уже скачана локально, можно указать путь:

```yaml
pyannote_local_path: "G:/models/pyannote-speaker-diarization-community-1"
```

## Запуск

```powershell
.\.venv\Scripts\python.exe main.py
```

По умолчанию приложение открывается локально по адресу `http://127.0.0.1:7860`.
Приложение теперь специально проверяет, что оно запущено именно из `.\.venv`, и завершится с подсказкой, если использовать системный `python`.

## Проверки для разработки

Команды запускаются из локального `.\.venv`:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

Конфигурация `pytest` и `ruff` лежит в `pyproject.toml`.

## Как использовать

1. Загрузите один или несколько файлов.
2. Выберите модель WhisperX, устройство, язык и параметры diarization.
3. Укажите папку вывода.
4. Нажмите `Запустить обработку`.
5. Просмотрите:
   - полный текст;
   - сегменты с таймкодами;
   - текст по спикерам.
6. При необходимости переименуйте спикеров и нажмите `Экспортировать заново`.

Для diarization доступна настройка `Сглаживание спикеров`:

- `Мягкое` лучше сохраняет короткие реальные реплики;
- `Среднее` подходит для большинства встреч;
- `Агрессивное` сильнее убирает ложные короткие переключения;
- `Без сглаживания` оставляет сырые переключения почти без постобработки.

## Форматы экспорта

### TXT

- полный текст;
- сегменты в формате `[HH:MM:SS - HH:MM:SS] Speaker: text`;
- группировка по спикерам.

### JSON

Содержит:

- исходный файл;
- настройки обработки;
- полный текст;
- сегменты;
- `start`, `end`, `speaker_id`, `speaker`, `text`;
- `words` с таймкодами слов, если выравнивание доступно.

Пример: [examples/sample_result.json](examples/sample_result.json)

### SRT

- формируется по сегментам;
- каждая реплика помечается именем спикера.

### DOCX

- читабельный документ;
- сегменты идут абзацами;
- включены таймкоды и имена спикеров.

## Обработка ошибок

Приложение отдельно обрабатывает:

- неподдерживаемый формат файла;
- отсутствие `ffmpeg`;
- выбор `CUDA` без доступного GPU;
- отсутствие `HF_TOKEN` при включенной diarization;
- ошибки загрузки модели `pyannote`;
- пустой или поврежденный файл;
- ошибки экспорта.

## Локальность и безопасность

- обработка идет локально на машине пользователя;
- временные файлы создаются в `temp/` и удаляются после завершения файла;
- итоговые результаты хранятся только в выбранной локальной папке;
- в рантайме отключается telemetry для `pyannote`, если включен флаг `disable_pyannote_telemetry`.

Важно: для первой загрузки модели diarization может потребоваться доступ к Hugging Face, если модель еще не скачана локально. После кэширования сам inference остается локальным.

## Что можно добавить дальше

Текущая архитектура подготовлена для расширения:

- суммаризация встреч;
- извлечение action items;
- экспорт протокола встречи;
- дополнительные форматы экспорта;
- очередь фоновых задач и историю запусков.

## Ссылки на используемые первоисточники

- WhisperX GitHub: https://github.com/m-bain/whisperX
- pyannote-audio GitHub: https://github.com/pyannote/pyannote-audio
