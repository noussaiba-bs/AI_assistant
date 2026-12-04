from __future__ import annotations
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path


USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class UserSessionStore:
    """Stores conversation turns in one JSON file, keyed by user_id."""

    def __init__(self, path: str | Path = "data/user_sessions.json") -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({})

    @staticmethod
    def validate_user_id(user_id: str) -> str:
        normalized = user_id.strip()
        if not USER_ID_PATTERN.fullmatch(normalized):
            raise ValueError(
                "user_id must contain 1-64 letters, digits, '_' or '-' and start with a letter or digit."
            )
        return normalized

    def _read(self) -> dict[str, list[dict]]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write(self, data: dict[str, list[dict]]) -> None:
        self.path.write_text(
            json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8"
        )

    def get_history(self, user_id: str) -> list[dict]:
        user_id = self.validate_user_id(user_id)
        with self._lock:
            return list(self._read().get(user_id, []))

    def add_turn(
        self,
        user_id: str,
        question: str,
        answer: str,
        department_code: str | None = None,
        department_label: str | None = None,
    ) -> dict:
        user_id = self.validate_user_id(user_id)
        turn = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "answer": answer,
            "department_code": department_code,
            "department_label": department_label,
        }
        with self._lock:
            data = self._read()
            data.setdefault(user_id, []).append(turn)
            self._write(data)
        return turn

    def clear_history(self, user_id: str) -> None:
        user_id = self.validate_user_id(user_id)
        with self._lock:
            data = self._read()
            data.pop(user_id, None)
            self._write(data)
