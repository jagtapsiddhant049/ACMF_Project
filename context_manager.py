"""Lightweight intent detection, memory ranking, and context evaluation."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable


_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_PIN_RE = re.compile(r"\b\d{6}\b")
_FOLLOW_UP_RE = re.compile(r"\b(it|that|there|then|also|same|again|what about|and)\b", re.I)
_STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "do", "for", "from", "give", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "please", "should", "tell", "that", "the", "this", "to", "was", "what",
    "when", "where", "which", "with", "would", "you", "your",
}
_INTENTS = {
    "weather": re.compile(r"\b(weather|forecast|temperature|rain|sunny|humidity)\b", re.I),
    "travel": re.compile(r"\b(travel|trip|flight|hotel|visit|commute)\b", re.I),
    "food": re.compile(r"\b(food|recipe|restaurant|meal|diet|eat)\b", re.I),
    "work": re.compile(r"\b(work|project|meeting|deadline|job|task)\b", re.I),
}
_VECTOR_SIZE = 128


def tokenize(text: str) -> list[str]:
    """Return normalized content words for compact lexical matching."""
    return [
        token.lower()
        for token in _TOKEN_RE.findall(text)
        if token.lower() not in _STOP_WORDS and len(token) > 1
    ]


def identify_intent(query: str) -> dict[str, str | None]:
    """Detect a small set of useful intents and Indian six-digit PIN codes."""
    intent = next((name for name, pattern in _INTENTS.items() if pattern.search(query)), "general")
    pin_match = _PIN_RE.search(query)
    return {"intent": intent, "pin": pin_match.group(0) if pin_match else None}


def _embedding(text: str) -> list[float]:
    """Create a deterministic signed feature-hash embedding without model downloads."""
    vector = [0.0] * _VECTOR_SIZE
    counts = Counter(tokenize(text))
    for token, count in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        vector[value % _VECTOR_SIZE] += (1.0 if value & 1 else -1.0) * (1 + math.log(count))
    return vector


def _cosine(left: list[float], right: list[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return max(0.0, sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm))


def relevance_score(query: str, content: str) -> float:
    """Blend hashed-vector cosine similarity with direct term coverage."""
    query_tokens = set(tokenize(query))
    memory_tokens = set(tokenize(content))
    if not query_tokens or not memory_tokens:
        return 0.0
    overlap = len(query_tokens & memory_tokens) / len(query_tokens)
    embedding_similarity = _cosine(_embedding(query), _embedding(content))
    return min(1.0, 0.65 * overlap + 0.35 * embedding_similarity)


def estimate_tokens(text: str) -> int:
    """Estimate token use cheaply; this is a display/budget approximation."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _recency_score(value: Any, now: datetime) -> float:
    last_used = _as_datetime(value)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age_hours = max(0.0, (now - last_used).total_seconds() / 3600)
    return math.exp(-age_hours / (24 * 7))


def _memory_score(
    relevance: float, frequency: int, last_used: Any, usefulness: float, now: datetime
) -> float:
    frequency_score = min(1.0, math.log1p(max(0, frequency)) / math.log1p(20))
    recency = _recency_score(last_used, now)
    utility = max(0.0, min(1.0, float(usefulness)))
    return 0.58 * relevance + 0.18 * frequency_score + 0.14 * recency + 0.10 * utility


def select_context(
    query: str,
    memories: Iterable[dict[str, Any]],
    budget_tokens: int,
    now: datetime | None = None,
    recent_history: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Rank memories and fit relevant items into a strict approximate-token budget."""
    now = now or datetime.now(timezone.utc)
    budget_tokens = max(0, int(budget_tokens))
    intent = identify_intent(query)
    history = list(recent_history)
    query_tokens = tokenize(query)
    is_follow_up = len(query_tokens) <= 3 or bool(_FOLLOW_UP_RE.search(query))
    if is_follow_up and not intent["pin"]:
        for turn in reversed(history):
            previous_intent = identify_intent(str(turn.get("content", "")))
            if previous_intent["pin"] or previous_intent["intent"] != "general":
                intent = {
                    "intent": previous_intent["intent"] if intent["intent"] == "general" else intent["intent"],
                    "pin": previous_intent["pin"],
                }
                break

    ranked: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    candidates = [(memory, "memory") for memory in memories]
    if is_follow_up:
        for turn in history:
            if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                candidates.append((
                    {
                        "content": turn["content"],
                        "frequency": 1,
                        "usefulness": 0.65,
                        "last_used": turn.get("created_at", now),
                    },
                    "conversation",
                ))

    for original, source in candidates:
        memory = dict(original)
        content = str(memory.get("content", ""))
        memory_pins = _PIN_RE.findall(content)
        if intent["pin"] and memory_pins and intent["pin"] not in memory_pins:
            excluded.append({**memory, "relevance": 0.0, "score": 0.0, "tokens": estimate_tokens(content),
                             "reason": f"Different location (PIN {', '.join(memory_pins)})"})
            continue
        if intent["pin"] and not memory_pins:
            excluded.append({**memory, "relevance": 0.0, "score": 0.0, "tokens": estimate_tokens(content),
                             "reason": "Location query is scoped to the requested PIN"})
            continue

        relevance = relevance_score(query, content)
        if intent["pin"] and intent["pin"] in memory_pins:
            relevance = max(relevance, 1.0)
        if source == "conversation" and is_follow_up:
            relevance = max(relevance, 0.25)
        if relevance <= 0.01:
            excluded.append({**memory, "relevance": relevance, "score": 0.0,
                             "tokens": estimate_tokens(content), "reason": "No meaningful query match"})
            continue

        score = _memory_score(
            relevance,
            int(memory.get("frequency", 1)),
            memory.get("last_used", memory.get("created_at")),
            float(memory.get("usefulness", 0.5)),
            now,
        )
        ranked.append({**memory, "source": source, "relevance": relevance, "score": score,
                       "tokens": estimate_tokens(content)})

    ranked.sort(key=lambda item: (-item["score"], -item["relevance"], item["tokens"]))
    selected: list[dict[str, Any]] = []
    used_tokens = 0
    for memory in ranked:
        if used_tokens + memory["tokens"] <= budget_tokens:
            selected.append(memory)
            used_tokens += memory["tokens"]
        else:
            excluded.append({**memory, "reason": "Context budget reached"})

    return {
        "intent": intent["intent"],
        "pin": intent["pin"],
        "budget_tokens": budget_tokens,
        "used_tokens": used_tokens,
        "selected": selected,
        "excluded": excluded,
    }


def evaluate_context(
    query: str,
    selected_memories: Iterable[dict[str, Any]],
    full_history: Iterable[dict[str, Any]],
) -> dict[str, float | int]:
    """Compare adaptive memory context with the entire saved transcript."""
    selected = list(selected_memories)
    history = list(full_history)
    adaptive_text = "\n".join(str(item.get("content", "")) for item in selected)
    history_text = "\n".join(str(item.get("content", "")) for item in history)
    adaptive_relevance = (
        sum(relevance_score(query, str(item.get("content", ""))) for item in selected) / len(selected)
        if selected else 0.0
    )
    history_relevance = (
        sum(relevance_score(query, str(item.get("content", ""))) for item in history) / len(history)
        if history else 0.0
    )
    return {
        "adaptive_tokens": estimate_tokens(adaptive_text),
        "adaptive_relevance": adaptive_relevance,
        "full_history_tokens": estimate_tokens(history_text),
        "full_history_relevance": history_relevance,
    }