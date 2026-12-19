"""Part E: conversation memory with three parts.

1. Conversation buffer: every turn as {"role": "user" | "AI", "text", "turn"}.
2. Key facts: a dict (name, city, last_order_id) updated every user turn; read
   with .get() and a default so a missing fact never raises.
3. Vector memory: each user turn embedded with all-MiniLM-L6-v2 and stored
   with its turn number; recall(query, k) returns the most similar past turns.

A context-window guard keeps the buffer view given to the prompt within
MAX_CONTEXT_TOKENS (tokens approximated as whitespace-separated words). Older
turns drop out of that view only; they stay in the buffer, the vector memory
and the key facts.
"""
from __future__ import annotations

import re

import numpy as np

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150

NAME_RE = re.compile(r"\b(?:[Ii] am|[Ii]'m|[Mm]y name is)\s+([A-Z][a-zA-Z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)")
ORDER_RE = re.compile(r"\bORD\d{6}\b")


def count_tokens(text: str) -> int:
    """Approximate token count: whitespace-separated words."""
    return len(str(text).split())


class Memory:
    """Per-session memory: buffer + key facts + vector memory."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS):
        self.buffer: list[dict] = []
        self.key_facts: dict = {}
        self.vectors: list[dict] = []          # {"turn", "text", "vector"}
        self.max_context_tokens = max_context_tokens
        self.user_turns = 0

    # -------------------------------------------------------------- writes
    def update_facts(self, text: str) -> dict:
        """Update name, city and last_order_id from one user message."""
        if m := NAME_RE.search(text):
            self.key_facts["name"] = m.group(1)
        if m := CITY_RE.search(text):
            self.key_facts["city"] = m.group(1)
        ids = ORDER_RE.findall(text)
        if ids:
            self.key_facts["last_order_id"] = ids[-1]
        return self.key_facts

    def add_user_turn(self, text: str) -> int:
        """Record a user turn in all three memory parts; returns its turn number (1-based)."""
        self.user_turns += 1
        turn = self.user_turns
        self.buffer.append({"role": "user", "text": text, "turn": turn})
        self.update_facts(text)
        self.vectors.append({"turn": turn, "text": text, "vector": embed([text])[0].astype(np.float64)})
        return turn

    def add_ai_turn(self, text: str) -> None:
        self.buffer.append({"role": "AI", "text": text, "turn": self.user_turns})

    # --------------------------------------------------------------- reads
    def get_fact(self, key: str, default=None):
        return self.key_facts.get(key, default)

    def facts_text(self) -> str:
        return (f"Key facts: name = {self.key_facts.get('name', 'unknown')}; city = {self.key_facts.get('city', 'unknown')}; "
                f"last order mentioned = {self.key_facts.get('last_order_id', 'none')}.")

    def recall(self, query: str, k: int = 2, exclude_turn: int | None = None) -> list[dict]:
        """The k past user turns most similar to ``query`` by cosine similarity."""
        if not self.vectors:
            return []
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])}
                  for v in self.vectors if v["turn"] != exclude_turn]
        scored.sort(key=lambda r: (-r["score"], r["turn"]))
        return scored[:k]

    def history_for_prompt(self) -> list[dict]:
        """Most recent turns whose total approximate tokens fit within max_context_tokens."""
        view, used = [], 0
        for entry in reversed(self.buffer):
            n = count_tokens(entry["text"])
            if used + n > self.max_context_tokens:
                break
            view.append(entry)
            used += n
        return list(reversed(view))

    def buffer_stats(self) -> dict:
        view = self.history_for_prompt()
        return {"buffer_turns": len(self.buffer), "view_turns": len(view),
                "view_tokens": sum(count_tokens(e["text"]) for e in view),
                "dropped_from_view": len(self.buffer) - len(view)}
