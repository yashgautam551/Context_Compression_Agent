"""
memory/episodic_buffer.py
==========================
Sliding-window "working memory" for the last N conversation turns.

Why this exists
---------------
Every token sent to the LLM costs money and slows responses.
A naive chatbot sends the ENTIRE raw history every turn.
After 20 turns that's 15,000+ tokens – context overflow, degraded quality.

How the buffer works
--------------------
1. Keep the last `max_turns` turns verbatim (recent working memory)
2. When a turn ages out of the window, compress it to a 1-line summary
3. Those summaries are prepended as "Previous context" so nothing is lost
4. Important turns (corrections, key decisions) are flagged and kept longer

Result: context stays around 2,000–3,000 tokens regardless of conversation length.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field
from rich.console import Console

console = Console()


# ── Token counter (fast, no model needed) ─────────────────────────────────────

def _count_tokens(text: str) -> int:
    """
    Approximate token count without loading a tokenizer.
    GPT/LLaMA tokenizers average ~4 chars per token.
    Falls back to tiktoken if available.
    """
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


# ── Data model ────────────────────────────────────────────────────────────────

class ConversationTurn(BaseModel):
    turn_number: int
    role: str                           # "user" | "assistant" | "tool"
    content: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    token_count: int = 0
    is_important: bool = False          # pinned – not evicted early
    is_tool_result: bool = False
    tool_name: Optional[str] = None
    original_content: Optional[str] = None   # kept if content was truncated


# ── Buffer ────────────────────────────────────────────────────────────────────

class EpisodicBuffer:
    """
    Fixed-size sliding window of recent conversation turns.

    Buffer layout sent to LLM each turn:
    ┌──────────────────────────────────────┐
    │  [Summary of turns that aged out]    │  ← short, cheap
    │  === Recent Conversation ===         │
    │  USER: …                             │  ← last max_turns verbatim
    │  ASSISTANT: …                        │
    │  …                                   │
    └──────────────────────────────────────┘
    """

    def __init__(self, max_turns: int = 8, max_tokens_per_turn: int = 1500):
        self.max_turns = max_turns
        self.max_tokens_per_turn = max_tokens_per_turn
        self.turns: list[ConversationTurn] = []
        self.summaries: list[str] = []       # compressed old turns
        self.current_turn_number: int = 0

    # ── Add turns ─────────────────────────────────────────────────────────────

    def add_user_message(self, content: str, mark_important: bool = False) -> ConversationTurn:
        return self._add(ConversationTurn(
            turn_number=self._next(),
            role="user",
            content=self._truncate(content),
            token_count=_count_tokens(content),
            is_important=mark_important,
        ))

    def add_assistant_message(self, content: str) -> ConversationTurn:
        return self._add(ConversationTurn(
            turn_number=self._next(),
            role="assistant",
            content=self._truncate(content),
            token_count=_count_tokens(content),
        ))

    def add_tool_result(self, tool_name: str, content: str) -> ConversationTurn:
        """
        Tool results are often huge (JSON dumps etc.).
        We store a truncated version and flag the turn so it's compressed
        more aggressively when it ages out.
        """
        truncated = self._truncate(content, limit_chars=2000)
        return self._add(ConversationTurn(
            turn_number=self._next(),
            role="tool",
            content=f"[{tool_name}] {truncated}",
            token_count=_count_tokens(truncated),
            is_tool_result=True,
            tool_name=tool_name,
            original_content=content if len(content) > 2000 else None,
        ))

    def mark_last_important(self, reason: str = "") -> None:
        if self.turns:
            self.turns[-1].is_important = True
            console.print(f"  [yellow]📌 Pinned turn {self.turns[-1].turn_number}[/yellow] {reason}")

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_recent_context(self, max_tokens: int = 3000) -> str:
        """
        Returns a formatted string of recent turns, respecting token budget.
        Older summaries are prepended if they exist.
        """
        parts: list[str] = []

        if self.summaries:
            parts.append("=== Earlier Conversation (Summarised) ===")
            # Show last 3 summaries – don't bloat with ancient history
            parts.extend(self.summaries[-3:])
            parts.append("=== Recent Conversation ===")

        # Walk turns newest-first, add until budget exhausted
        used_tokens = _count_tokens("\n".join(parts))
        recent: list[str] = []
        for turn in reversed(self.turns):
            line = f"{turn.role.upper()}: {turn.content}"
            t = _count_tokens(line)
            if used_tokens + t > max_tokens:
                break
            recent.insert(0, line)
            used_tokens += t

        parts.extend(recent)
        return "\n\n".join(parts)

    def get_messages_list(self) -> list[dict]:
        """
        Return turns as OpenAI-compatible message dicts.
        Used when the assembler wants raw messages rather than a string.
        """
        out = []
        for t in self.turns[-self.max_turns:]:
            if t.role in ("user", "assistant"):
                out.append({"role": t.role, "content": t.content})
        return out

    def get_turn_count(self) -> int:
        return len(self.turns)

    def get_total_tokens(self) -> int:
        return sum(t.token_count for t in self.turns)

    def clear(self) -> None:
        self.turns = []
        self.summaries = []
        console.print("  [yellow]🗑  Buffer cleared[/yellow]")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _next(self) -> int:
        self.current_turn_number += 1
        return self.current_turn_number

    def _add(self, turn: ConversationTurn) -> ConversationTurn:
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self._evict_oldest()
        return turn

    def _evict_oldest(self) -> None:
        """
        Remove the oldest non-pinned turn and compress it to a summary line.
        Pinned (important) turns are skipped.
        """
        for i, t in enumerate(self.turns):
            if not t.is_important:
                summary = self._summarise(t)
                self.summaries.append(summary)
                self.turns.pop(i)
                return
        # All turns are pinned – evict the very oldest anyway
        if self.turns:
            summary = self._summarise(self.turns[0])
            self.summaries.append(summary)
            self.turns.pop(0)

    def _summarise(self, turn: ConversationTurn) -> str:
        """One-line summary of a turn that's leaving the buffer."""
        content_preview = turn.content[:150].replace("\n", " ")
        if turn.is_tool_result:
            return f"[Turn {turn.turn_number}] 🔧 Tool '{turn.tool_name}' executed"
        if turn.is_important:
            return f"[Turn {turn.turn_number}] ⭐ {turn.role.upper()}: {content_preview}…"
        return f"[Turn {turn.turn_number}] {turn.role.upper()}: {content_preview}…"

    def _truncate(self, text: str, limit_chars: int = 0) -> str:
        """Truncate text to fit token budget."""
        limit = limit_chars or (self.max_tokens_per_turn * 4)
        if len(text) <= limit:
            return text
        return text[:limit] + " …[truncated]"
