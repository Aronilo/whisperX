"""Иерархия пользовательских исключений приложения."""

class AppError(Exception):
    """Базовая ошибка приложения с понятным сообщением для пользователя."""

    def __init__(self, message: str, details: str | None = None):
        """Хранить короткое сообщение и технические детали раздельно."""
        super().__init__(message)
        self.message = message
        self.details = details


class UnsupportedFileError(AppError):
    """Ошибка неподдерживаемого расширения загруженного файла."""


class DependencyError(AppError):
    """Ошибка отсутствующей локальной зависимости."""


class ConfigurationError(AppError):
    """Ошибка неполной или некорректной локальной конфигурации."""


class ProcessingError(AppError):
    """Ошибка этапа транскрибации или diarization."""


class ExportError(AppError):
    """Ошибка экспорта результирующих файлов."""
