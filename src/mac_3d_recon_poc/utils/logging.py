"""Structured JSONL run logging."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


LogLevel = Literal["debug", "info", "warning", "error"]


@dataclass(slots=True)
class LogEvent:
    level: LogLevel
    message: str
    stage: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)


class JsonlLogger:
    """Append-only JSONL logger used by pipeline runs."""

    def __init__(self, path: str | Path, echo: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo

    def log(
        self,
        level: LogLevel,
        message: str,
        *,
        stage: str | None = None,
        **data: Any,
    ) -> None:
        event = LogEvent(level=level, message=message, stage=stage, data=data)
        payload = asdict(event)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
        if self.echo:
            stage_text = f"[{stage}] " if stage else ""
            print(f"{level.upper()}: {stage_text}{message}")

    def info(self, message: str, *, stage: str | None = None, **data: Any) -> None:
        self.log("info", message, stage=stage, **data)

    def warning(self, message: str, *, stage: str | None = None, **data: Any) -> None:
        self.log("warning", message, stage=stage, **data)

    def error(self, message: str, *, stage: str | None = None, **data: Any) -> None:
        self.log("error", message, stage=stage, **data)
