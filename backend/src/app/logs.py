"""Structured logging: one JSON object per line on stdout (LOG_FORMAT=json, the default) or plain text
(LOG_FORMAT=text). Uvicorn's own loggers are routed through the same handler so access logs are JSON too."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime

_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(r.created, UTC).isoformat(timespec="milliseconds"),
            "level": r.levelname.lower(),
            "logger": r.name,
            "msg": r.getMessage(),
        }
        out.update({k: v for k, v in vars(r).items() if k not in _RESERVED and not k.startswith("_")})  # extra={...}
        if r.exc_info:
            out["exc"] = self.formatException(r.exc_info)
        return json.dumps(out, default=str, ensure_ascii=False)


def setup() -> None:
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(
        JsonFormatter()
        if os.environ.get("LOG_FORMAT", "json") == "json"
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
    logging.getLogger("uvicorn.access").disabled = True  # replaced by the structured "app.request" line
