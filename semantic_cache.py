from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class SemanticCacheEntry:
    question: str
    vector: list[float]
    answer: Any
    created_at: float


class GlobalSemanticCache:
    def __init__(self, threshold: float = 0.88, max_size: int = 500, ttl: int = 86400):
        self.threshold = threshold
        self.max_size = max_size
        self.ttl = ttl
        self._entries: list[SemanticCacheEntry] = []
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        left_norm = sum(value * value for value in left) ** 0.5
        right_norm = sum(value * value for value in right) ** 0.5
        if not left_norm or not right_norm:
            return 0.0
        return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)

    def get(self, vector: list[float], department_hint: str | None = None) -> Any | None:
        now = time.time()
        with self._lock:
            self._entries = [entry for entry in self._entries if now - entry.created_at <= self.ttl]
            matches = [
                entry for entry in self._entries
                if department_hint is None
                or entry.answer.department_code == department_hint
            ]
            best = max(matches, key=lambda entry: self._cosine(vector, entry.vector), default=None)
            if best and self._cosine(vector, best.vector) >= self.threshold:
                self._hits += 1
                return best.answer
            self._misses += 1
        return None

    def put(self, question: str, vector: list[float], answer: Any) -> None:
        with self._lock:
            self._entries = [
                entry for entry in self._entries
                if entry.question != question
            ]
            self._entries.append(SemanticCacheEntry(question, vector, answer, time.time()))
            if len(self._entries) > self.max_size:
                self._entries.pop(0)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total else 0.0,
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
