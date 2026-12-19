"""Structured logging configuration for console and file outputs."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from etip.config.settings import LoggingConfig

_PACKAGE_LOGGER_NAME = "etip"
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


class _JsonLineFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects for structured file analysis."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        context = getattr(record, "etip_context", None)
        if isinstance(context, dict) and context:
            payload["context"] = context
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, sort_keys=True)


class _ConsoleFormatter(logging.Formatter):
    """Readable structured console formatter including optional key=value context."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        context = getattr(record, "etip_context", None)
        if isinstance(context, dict) and context:
            kv = " ".join(f"{k}={v}" for k, v in sorted(context.items()))
            return f"{base} | {kv}"
        return base


class ContextLoggerAdapter(logging.LoggerAdapter):
    """LoggerAdapter that attaches structured key-value fields to every record."""

    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        extra = dict(kwargs.get("extra") or {})
        merged_ctx = dict(self.extra or {})
        if isinstance(extra.get("etip_context"), dict):
            merged_ctx.update(extra["etip_context"])
        extra["etip_context"] = merged_ctx
        kwargs["extra"] = extra
        return msg, kwargs


def configure_logging(
    level: str = "INFO",
    log_dir: Path | str | None = "logs",
    log_file: str = "etip.log",
    console: bool = True,
    file: bool = True,
    json_file: bool = True,
) -> logging.Logger:
    """Configure the root ``etip`` package logger for console and file output.

    Args:
        level: Logging level name (e.g., ``"INFO"``, ``"DEBUG"``).
        log_dir: Directory for log files when ``file=True``.
        log_file: Log filename inside ``log_dir``.
        console: Whether to attach a StreamHandler.
        file: Whether to attach a FileHandler.
        json_file: Whether the file handler writes JSON lines instead of plain text.

    Returns:
        Configured ``etip`` package ``logging.Logger``.
    """
    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level!r}")

    logger.setLevel(numeric_level)
    logger.propagate = False

    # Close and replace prior handlers so repeated configuration never duplicates lines.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(_ConsoleFormatter(_DEFAULT_FORMAT))
        logger.addHandler(stream_handler)

    if file:
        if log_dir is None:
            raise ValueError("log_dir must be provided when file=True")
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        if json_file:
            file_handler.setFormatter(_JsonLineFormatter())
        else:
            file_handler.setFormatter(_ConsoleFormatter(_DEFAULT_FORMAT))
        logger.addHandler(file_handler)

    return logger


def configure_logging_from_config(
    cfg: LoggingConfig,
    log_file: str = "etip.log",
    json_file: bool = True,
) -> logging.Logger:
    """Configure logging using a typed ``LoggingConfig`` dataclass."""
    return configure_logging(
        level=cfg.level,
        log_dir=cfg.log_dir,
        log_file=log_file,
        console=cfg.console,
        file=cfg.file,
        json_file=json_file,
    )


def get_logger(name: str, **context: Any) -> logging.Logger | ContextLoggerAdapter:
    """Return a child logger under ``etip``, optionally bound with structured context."""
    full_name = name if name.startswith(f"{_PACKAGE_LOGGER_NAME}.") or name == _PACKAGE_LOGGER_NAME else f"{_PACKAGE_LOGGER_NAME}.{name}"
    base_logger = logging.getLogger(full_name)
    if context:
        return ContextLoggerAdapter(base_logger, context)
    return base_logger
