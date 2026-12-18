"""Small MySQL persistence layer for users, conversations, and memories."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import mysql.connector
from mysql.connector import Error
from dotenv import load_dotenv


class Database:
    """Create short-lived MySQL connections for each operation."""

    def __init__(self, host: str, port: int, user: str, password: str, database: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_]+", database):
            raise ValueError("MYSQL_DATABASE may contain only letters, digits, and underscores.")
        self.config = {
            "host": host,
            "port": port,
            "user": user,
            "password": password,
            "database": database,
            "charset": "utf8mb4",
            "use_unicode": True,
            "connection_timeout": 5,
        }

    @classmethod
    def from_environment(cls) -> "Database":
        load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
        return cls(
            host=os.getenv("MYSQL_HOST", "127.0.0.1"),
            port=int(os.getenv("MYSQL_PORT", "3306")),
            user=os.getenv("MYSQL_USER", "root"),
            password=os.getenv("MYSQL_PASSWORD", ""),
            database=os.getenv("MYSQL_DATABASE", "adaptive_context_db"),
        )

    def _connect(self, include_database: bool = True) -> Any:
        config = dict(self.config)
        if not include_database:
            config.pop("database")
        return mysql.connector.connect(**config)

    def initialize(self) -> None:
        """Create the configured database and apply schema.sql idempotently."""
        connection = self._connect(include_database=False)
        try:
            cursor = connection.cursor()
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{self.config['database']}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            connection.commit()
            cursor.close()
        finally:
            connection.close()

        schema_path = Path(__file__).with_name("schema.sql")
        schema = schema_path.read_text(encoding="utf-8")
        connection = self._connect()
        try:
            cursor = connection.cursor()
            for statement in schema.split(";"):
                statement = statement.strip()
                if statement:
                    cursor.execute(statement)
            connection.commit()
            cursor.close()
        except Error:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _execute(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        fetch: bool = False,
        many: bool = False,
    ) -> list[dict[str, Any]] | int:
        connection = self._connect()
        try:
            cursor = connection.cursor(dictionary=True)
            if many:
                cursor.executemany(sql, params)
            else:
                cursor.execute(sql, params)
            result: list[dict[str, Any]] | int
            if fetch:
                result = cursor.fetchall()
            else:
                result = cursor.lastrowid or cursor.rowcount
            connection.commit()
            cursor.close()
            return result
        except Error:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get_or_create_user(self, username: str) -> int:
        clean_name = username.strip()[:80] or "guest"
        self._execute(
            "INSERT INTO users (username) VALUES (%s) ON DUPLICATE KEY UPDATE username = VALUES(username)",
            (clean_name,),
        )
        rows = self._execute("SELECT user_id FROM users WHERE username = %s", (clean_name,), fetch=True)
        return int(rows[0]["user_id"])

    def create_session(self, user_id: int, title: str) -> int:
        result = self._execute(
            "INSERT INTO chat_sessions (user_id, title) VALUES (%s, %s)",
            (user_id, title.strip()[:160] or "New conversation"),
        )
        return int(result)

    def list_sessions(self, user_id: int) -> list[dict[str, Any]]:
        return self._execute(
            "SELECT session_id, title, updated_at FROM chat_sessions "
            "WHERE user_id = %s ORDER BY updated_at DESC",
            (user_id,),
            fetch=True,
        )

    def get_messages(self, session_id: int, user_id: int) -> list[dict[str, Any]]:
        return self._execute(
            "SELECT m.message_id, m.role, m.content, m.context_metadata, m.created_at "
            "FROM messages m JOIN chat_sessions s ON s.session_id = m.session_id "
            "WHERE m.session_id = %s AND s.user_id = %s ORDER BY m.message_id",
            (session_id, user_id),
            fetch=True,
        )

    def add_message(
        self,
        session_id: int,
        user_id: int,
        role: str,
        content: str,
        context_metadata: str | None = None,
    ) -> None:
        if role not in {"user", "assistant", "system"}:
            raise ValueError("Unsupported message role.")
        self._execute(
            "INSERT INTO messages (session_id, role, content, context_metadata) "
            "SELECT %s, %s, %s, %s FROM chat_sessions WHERE session_id = %s AND user_id = %s",
            (session_id, role, content, context_metadata, session_id, user_id),
        )
        self._execute(
            "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE session_id = %s AND user_id = %s",
            (session_id, user_id),
        )

    def add_memory(self, user_id: int, content: str) -> None:
        clean_content = content.strip()[:1000]
        if not clean_content:
            return
        import hashlib

        key = hashlib.sha256(" ".join(clean_content.lower().split()).encode("utf-8")).hexdigest()
        self._execute(
            "INSERT INTO memories (user_id, memory_key, content, frequency, usefulness) "
            "VALUES (%s, %s, %s, 1, 0.5) "
            "ON DUPLICATE KEY UPDATE frequency = frequency + 1, last_used = CURRENT_TIMESTAMP",
            (user_id, key, clean_content),
        )
        count_rows = self._execute(
            "SELECT COUNT(*) AS memory_count FROM memories WHERE user_id = %s", (user_id,), fetch=True
        )
        excess = int(count_rows[0]["memory_count"]) - 500
        if excess > 0:
            self._execute(
                "DELETE FROM memories WHERE user_id = %s "
                "ORDER BY (LOG(1 + frequency) * 0.25 + usefulness * 0.25 + "
                "EXP(-GREATEST(TIMESTAMPDIFF(HOUR, last_used, CURRENT_TIMESTAMP), 0) / 168.0) * 0.5) "
                "ASC, created_at ASC LIMIT %s",
                (user_id, excess),
            )

    def get_memories(self, user_id: int) -> list[dict[str, Any]]:
        return self._execute(
            "SELECT memory_id, content, frequency, usefulness, last_used, created_at "
            "FROM memories WHERE user_id = %s ORDER BY created_at DESC",
            (user_id,),
            fetch=True,
        )

    def mark_memories_used(self, memory_ids: list[int]) -> None:
        if not memory_ids:
            return
        self._execute(
            "UPDATE memories SET last_used = CURRENT_TIMESTAMP, "
            "usefulness = LEAST(1.0, usefulness + 0.01) WHERE memory_id = %s",
            tuple((memory_id,) for memory_id in memory_ids),
            many=True,
        )