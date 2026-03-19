"""Simple CSV-based episode logger."""

import csv
from pathlib import Path
from typing import Any


class EpisodeLogger:
    """
    Logs per-episode metrics to a CSV file.

    Usage:
        logger = EpisodeLogger("logs/train.csv")
        logger.log(episode=1, total_reward=123.4, steps=12)
        logger.close()
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="")
        self._writer: csv.DictWriter | None = None

    def log(self, **kwargs: Any) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(kwargs.keys()))
            self._writer.writeheader()
        self._writer.writerow(kwargs)
        self._file.flush()

    def close(self) -> None:
        self._file.close()
