from __future__ import annotations
import hashlib
import hmac
import json
import secrets
import threading
from pathlib import Path
from user_sessions import UserSessionStore


class AuthStore:
    def __init__(
        self,
        accounts_path: str | Path = "data/users.json",
        sessions_path: str | Path = "data/auth_sessions.json",
    ) -> None:
        self.accounts_path = Path(accounts_path)
        self.sessions_path = Path(sessions_path)
        self._lock = threading.RLock()
        for path in (self.accounts_path, self.sessions_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text("{}", encoding="utf-8")

    @staticmethod
    def _hash_password(password: str, salt: bytes | None = None) -> str:
        salt = salt or secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, 310_000
        )
        return f"pbkdf2_sha256$310000${salt.hex()}${digest.hex()}"

    @classmethod
    def _verify_password(cls, password: str, encoded: str) -> bool:
        try:
            algorithm, iterations, salt_hex, digest_hex = encoded.split("$")
            if algorithm != "pbkdf2_sha256":
                return False
            expected = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                bytes.fromhex(salt_hex),
                int(iterations),
            )
            return hmac.compare_digest(expected.hex(), digest_hex)
        except (ValueError, TypeError):
            return False

    @staticmethod
    def _validate_password(password: str) -> None:
        if len(password) < 8:
            raise ValueError("Le mot de passe doit contenir au moins 8 caractères.")

    def _read(self, path: Path) -> dict:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write(self, path: Path, data: dict) -> None:
        path.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8")

    def register(self, user_id: str, password: str, confirmation: str) -> None:
        user_id = UserSessionStore.validate_user_id(user_id)
        self._validate_password(password)
        if password != confirmation:
            raise ValueError("Les mots de passe ne correspondent pas.")
        with self._lock:
            accounts = self._read(self.accounts_path)
            if user_id in accounts:
                raise ValueError("Ce user_id existe déjà.")
            accounts[user_id] = {"password_hash": self._hash_password(password)}
            self._write(self.accounts_path, accounts)

    def authenticate(self, user_id: str, password: str) -> str:
        user_id = UserSessionStore.validate_user_id(user_id)
        with self._lock:
            account = self._read(self.accounts_path).get(user_id)
            if not account or not self._verify_password(password, account["password_hash"]):
                raise ValueError("user_id ou mot de passe incorrect.")
            token = secrets.token_urlsafe(32)
            sessions = self._read(self.sessions_path)
            sessions[token] = user_id
            self._write(self.sessions_path, sessions)
            return token

    def user_for_token(self, token: str) -> str:
        with self._lock:
            user_id = self._read(self.sessions_path).get(token)
        if not user_id:
            raise ValueError("Session invalide ou expirée.")
        return user_id

    def logout(self, token: str) -> None:
        with self._lock:
            sessions = self._read(self.sessions_path)
            sessions.pop(token, None)
            self._write(self.sessions_path, sessions)
