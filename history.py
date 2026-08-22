import json
import os
from datetime import datetime
from typing import Dict, List, Optional


class SummaryHistory:
    """Tracks and persists generated summaries to a JSON file."""

    def __init__(self, history_file: str = "summary_history.json"):
        self.history_file = history_file
        self.history: List[Dict] = []
        self._load()

    def _load(self) -> None:
        """Load existing history from file if it exists."""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    self.history = json.load(f)
            except (json.JSONDecodeError, OSError):
                self.history = []

    def _save(self) -> None:
        """Persist history to file."""
        with open(self.history_file, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)

    def add_summary(self, summary: str, source: str = "", language: str = "") -> None:
        """Add a new summary entry to history."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "summary": summary,
            "source": source,
            "language": language
        }
        self.history.append(entry)
        self._save()

    def get_history(self, limit: Optional[int] = None) -> List[Dict]:
        """Return history entries, optionally limited to most recent."""
        if limit is None:
            return self.history
        return self.history[-limit:]

    def clear_history(self) -> None:
        """Clear all history entries."""
        self.history = []
        self._save()
