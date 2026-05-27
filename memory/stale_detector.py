"""
memory/stale_detector.py
=========================
Detects when the user overrides or revokes previously stated information.

Example triggers:
  "Actually, scratch Bali – let's do Tokyo instead."
  "Forget the budget I mentioned."
  "Never mind, start over."
  "Change my preference from luxury to budget."

When a pivot is detected the agent calls memory.invalidate_preference()
and removes stale facts before assembling the next prompt.
Domain-agnostic – works for any conversation topic.
"""

import re
from typing import Optional

from rich.console import Console
import config

console = Console()


class StaleContextDetector:
    """
    Scans each user message for invalidation intent.

    Returns (is_invalidation, items_to_forget, reason)
    """

    # Regex patterns that capture WHAT is being cancelled
    _CAPTURE_PATTERNS = [
        r"scratch\s+(?:that|this|the\s+(.+?))\b",
        r"forget\s+(?:about\s+)?(.+?)(?:\.|$)",
        r"cancel\s+(?:the\s+)?(.+?)(?:\.|$)",
        r"drop\s+(?:the\s+)?(.+?)(?:\.|$)",
        r"remove\s+(?:the\s+)?(.+?)(?:\.|$)",
        r"ignore\s+(?:what\s+I\s+said\s+about\s+)?(.+?)(?:\.|$)",
        r"switch\s+to\s+(.+?)(?:\s+instead|\.|$)",
        r"instead\s+(?:of\s+\w+\s+)?(?:do|use|go\s+with)\s+(.+?)(?:\.|$)",
        r"let[''s]+s\s+do\s+(.+?)\s+instead",
        r"actually[,\s]+(?:let[''s]+s\s+)?(?:do|use|go\s+with|try)\s+(.+?)(?:\.|$)",
        r"change\s+(?:my\s+)?(?:mind\s+(?:about\s+)?|the\s+)?(.+?)\s+(?:to\s+|from\s+)",
        r"no\s+longer\s+(?:want|need|doing)\s+(.+?)(?:\.|$)",
    ]

    def __init__(self):
        self._recent: list[dict] = []

    def detect_invalidation(
        self, message: str, turn: int = 0
    ) -> tuple[bool, list[str], str]:
        """
        Analyse a user message for invalidation intent.

        Returns
        -------
        is_invalidation : bool
        items_to_forget : list[str]   – specific things to invalidate
        reason          : str         – human-readable explanation
        """
        msg_lower = message.lower()

        # Quick check: does ANY keyword appear?
        triggered = [kw for kw in config.STALE_INVALIDATION_KEYWORDS if kw in msg_lower]
        if not triggered:
            return False, [], ""

        # Try to extract WHAT is being changed
        items: list[str] = []
        for pattern in self._CAPTURE_PATTERNS:
            for m in re.finditer(pattern, msg_lower, re.IGNORECASE):
                for g in m.groups():
                    if g and len(g.strip()) > 1:
                        items.append(g.strip())

        # Also grab any quoted phrases
        quoted = re.findall(r'"([^"]{2,})"', message)
        items.extend(quoted)

        # Grab capitalised words (likely proper nouns / topics)
        caps = re.findall(r'\b[A-Z][a-z]{2,}\b', message)
        items.extend(caps)

        # Deduplicate, short-circuit generic fallback
        items = list(dict.fromkeys(items))
        if not items:
            items = ["recent_plan"]

        reason = f"User signalled change at turn {turn} (trigger: '{triggered[0]}')"

        self._recent.append({"turn": turn, "message": message, "items": items})
        console.print(f"  [red]🔄 Stale:[/red] Detected pivot → {items}")
        return True, items, reason

    def should_drop_topics(self, message: str, current_topics: list[str]) -> list[str]:
        """
        Return which topics from `current_topics` should be dropped
        based on what the user said.
        """
        msg_lower = message.lower()
        pivot_words = {
            "scratch", "forget", "cancel", "drop", "remove",
            "instead", "switch", "actually", "no longer",
        }
        if not any(w in msg_lower for w in pivot_words):
            return []
        return [t for t in current_topics if t.lower() in msg_lower]

    def get_recently_invalidated(self, since_turn: int = 0) -> list[str]:
        """Return a flat list of items invalidated since a given turn."""
        items: list[str] = []
        for rec in self._recent:
            if rec["turn"] >= since_turn:
                items.extend(rec["items"])
        return list(set(items))
