"""
memory/structured_memory.py
============================
Structured long-term memory for the agent.

Instead of storing raw conversation text (which quickly fills the
context window), we extract and store *facts* as structured data.

Works for ANY domain: travel, coding help, customer support, shopping,
project management, tutoring, etc.

Key concepts
------------
• Preference  – something the user told us (budget, style, constraints)
• Constraint  – a hard rule that must NEVER be violated (allergy, policy)
• Topic       – what the user is currently working on
• BudgetEntry – a spend event (optional, only relevant when tracking money)
• Invalidation – a fact the user overrode ("scratch that")
"""

import json
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

console = Console()


# ── Data Models ───────────────────────────────────────────────────────────────

class Preference(BaseModel):
    key: str
    value: Any
    category: str                       # "finance" | "style" | "health" | "general"
    confidence: float = 1.0
    turn_stated: int = 0
    turn_updated: int = 0
    is_active: bool = True
    source_text: str = ""
    importance: str = "high"            # "critical" | "high" | "medium" | "low"


class BudgetEntry(BaseModel):
    category: str
    amount: float
    description: str = ""
    turn: int = 0
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class StructuredMemory(BaseModel):
    """
    The complete memory store – serialisable to / from JSON.
    Domain-agnostic: no travel-specific fields here.
    """
    # What the user is working on (e.g. "Paris trip", "Python bug", "gift ideas")
    topics: list[str] = []
    goals: list[str] = []              # user's stated objectives

    # Key-value preferences
    preferences: dict[str, Preference] = {}

    # Hard constraints (allergies, policies, hard limits)
    critical_constraints: list[str] = []

    # Budget / spend tracking (optional)
    total_budget: Optional[float] = None
    currency: str = "USD"
    budget_entries: list[BudgetEntry] = []

    # Confirmed decisions / bookings / items
    confirmed_items: list[dict] = []

    # Overridden / cancelled facts
    invalidated_items: list[dict] = []

    # Session metadata
    turn_count: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    last_updated: str = Field(default_factory=lambda: datetime.now().isoformat())
    facts_extracted: int = 0
    facts_invalidated: int = 0

    # ── Computed properties ────────────────────────────────────────────────────
    @property
    def budget_spent(self) -> float:
        return sum(e.amount for e in self.budget_entries)

    @property
    def budget_remaining(self) -> float:
        if self.total_budget is None:
            return float("inf")
        return self.total_budget - self.budget_spent

    @property
    def budget_utilization_pct(self) -> float:
        if not self.total_budget:
            return 0.0
        return (self.budget_spent / self.total_budget) * 100


# ── Manager ───────────────────────────────────────────────────────────────────

class StructuredMemoryManager:
    """
    Public API over StructuredMemory.
    The agent calls these methods; the memory model is an implementation detail.
    """

    def __init__(self):
        self.memory = StructuredMemory()
        self._change_log: list[dict] = []

    # ── Topics / Goals ────────────────────────────────────────────────────────

    def add_topic(self, topic: str) -> None:
        if topic and topic not in self.memory.topics:
            self.memory.topics.append(topic)
            self._touch()

    def add_goal(self, goal: str) -> None:
        if goal and goal not in self.memory.goals:
            self.memory.goals.append(goal)
            self._touch()

    def clear_topics(self, reason: str = "", turn: int = 0) -> None:
        """User pivoted – forget current topic context."""
        self.memory.invalidated_items.append({
            "type": "topics",
            "value": self.memory.topics.copy(),
            "reason": reason,
            "turn": turn,
        })
        self.memory.topics = []
        self.memory.facts_invalidated += 1
        self._touch()

    # ── Preferences ───────────────────────────────────────────────────────────

    def set_preference(
        self,
        key: str,
        value: Any,
        category: str = "general",
        source_text: str = "",
        importance: str = "high",
        turn: int = 0,
        confidence: float = 1.0,
    ) -> None:
        existing = self.memory.preferences.get(key)
        pref = Preference(
            key=key,
            value=value,
            category=category,
            source_text=source_text,
            importance=importance,
            turn_stated=existing.turn_stated if existing else turn,
            turn_updated=turn,
            is_active=True,
            confidence=confidence,
        )
        old_value = existing.value if existing else None
        self.memory.preferences[key] = pref
        self.memory.facts_extracted += 1
        self._change_log.append({
            "action": "SET_PREFERENCE",
            "key": key,
            "old_value": old_value,
            "new_value": value,
            "turn": turn,
        })
        console.print(f"  [green]✓ Memory:[/green] {key} = {value}")
        self._touch()

    def get_preference(self, key: str, default: Any = None) -> Any:
        p = self.memory.preferences.get(key)
        return p.value if (p and p.is_active) else default

    def invalidate_preference(self, key: str, reason: str = "", turn: int = 0) -> bool:
        p = self.memory.preferences.get(key)
        if p:
            p.is_active = False
            p.confidence = 0.0
            self.memory.invalidated_items.append({
                "type": "preference",
                "key": key,
                "value": p.value,
                "reason": reason,
                "turn": turn,
            })
            self.memory.facts_invalidated += 1
            console.print(f"  [yellow]⚡ Memory:[/yellow] Invalidated '{key}' – {reason}")
            self._touch()
            return True
        return False

    def get_active_preferences(self, category: Optional[str] = None) -> dict[str, Preference]:
        prefs = {k: v for k, v in self.memory.preferences.items() if v.is_active}
        if category:
            prefs = {k: v for k, v in prefs.items() if v.category == category}
        return prefs

    # ── Constraints ───────────────────────────────────────────────────────────

    def add_critical_constraint(self, constraint: str, turn: int = 0) -> None:
        if constraint and constraint not in self.memory.critical_constraints:
            self.memory.critical_constraints.append(constraint)
            self.memory.facts_extracted += 1
            console.print(f"  [red]⚠ CONSTRAINT:[/red] {constraint}")
            self._touch()

    def remove_constraint(self, keyword: str) -> None:
        before = len(self.memory.critical_constraints)
        self.memory.critical_constraints = [
            c for c in self.memory.critical_constraints
            if keyword.lower() not in c.lower()
        ]
        if len(self.memory.critical_constraints) < before:
            self._touch()

    # ── Budget ────────────────────────────────────────────────────────────────

    def set_total_budget(self, amount: float, currency: str = "USD", turn: int = 0) -> None:
        self.memory.total_budget = amount
        self.memory.currency = currency
        self.set_preference(
            "total_budget", amount, "finance",
            importance="critical", turn=turn
        )

    def add_spend(
        self,
        category: str,
        amount: float,
        description: str = "",
        turn: int = 0,
    ) -> None:
        self.memory.budget_entries.append(
            BudgetEntry(category=category, amount=amount, description=description, turn=turn)
        )
        self._touch()

    # ── Confirmed Items ───────────────────────────────────────────────────────

    def add_confirmed_item(self, item_type: str, details: dict, turn: int = 0) -> None:
        self.memory.confirmed_items.append({
            "type": item_type,
            "details": details,
            "turn": turn,
            "timestamp": datetime.now().isoformat(),
        })
        console.print(f"  [green]✅ Confirmed:[/green] {item_type}")
        self._touch()

    # ── Context Injection ─────────────────────────────────────────────────────

    def get_critical_facts(self) -> str:
        """
        Compact, high-density text summary injected into every LLM prompt.
        This is the heart of the memory system – it replaces thousands of
        tokens of raw history with ~300 tokens of distilled facts.
        """
        lines: list[str] = []

        # Topics / goals
        if self.memory.topics:
            lines.append(f"TOPICS: {', '.join(self.memory.topics)}")
        if self.memory.goals:
            lines.append(f"GOALS: {', '.join(self.memory.goals)}")

        # Budget (always show if set)
        if self.memory.total_budget:
            lines.append(
                f"BUDGET: {self.memory.currency} {self.memory.total_budget:,.0f} total | "
                f"Spent: {self.memory.budget_spent:,.0f} | "
                f"Remaining: {self.memory.budget_remaining:,.0f}"
            )

        # Critical constraints FIRST – most important
        for c in self.memory.critical_constraints:
            lines.append(f"⚠️  CRITICAL CONSTRAINT: {c}")

        # Preferences by importance
        for importance in ("critical", "high", "medium"):
            for key, pref in self.get_active_preferences().items():
                if pref.importance == importance:
                    lines.append(f"PREFERENCE [{importance.upper()}] {key}: {pref.value}")

        # What to avoid (invalidated items)
        if self.memory.invalidated_items:
            recent_invalid = self.memory.invalidated_items[-5:]
            summaries = []
            for item in recent_invalid:
                if item["type"] == "topics":
                    summaries.append(f"cancelled topics: {item['value']}")
                elif item["type"] == "preference":
                    summaries.append(f"overridden {item['key']} (was {item['value']})")
            if summaries:
                lines.append("INVALIDATED – DO NOT USE: " + " | ".join(summaries))

        # Confirmed items
        if self.memory.confirmed_items:
            confirmed = [
                f"{b['type']}: {b['details'].get('name', '?')}"
                for b in self.memory.confirmed_items[-3:]
            ]
            lines.append("CONFIRMED: " + " | ".join(confirmed))

        return "\n".join(lines) if lines else "No facts captured yet."

    def get_budget_summary(self) -> str:
        if self.memory.total_budget is None:
            return "No budget set."
        lines = [
            f"Total:     {self.memory.currency} {self.memory.total_budget:,.0f}",
            f"Spent:     {self.memory.currency} {self.memory.budget_spent:,.0f} "
            f"({self.memory.budget_utilization_pct:.1f}%)",
            f"Remaining: {self.memory.currency} {self.memory.budget_remaining:,.0f}",
        ]
        if self.memory.budget_entries:
            lines.append("Breakdown:")
            for e in self.memory.budget_entries:
                lines.append(f"  • {e.category}: {self.memory.currency} {e.amount:,.0f}"
                             + (f" – {e.description}" if e.description else ""))
        if self.memory.budget_remaining < 0:
            lines.append("🚨 OVER BUDGET!")
        elif self.memory.budget_remaining < self.memory.total_budget * 0.1:
            lines.append("⚠️  Less than 10% remaining!")
        return "\n".join(lines)

    def get_compression_stats(self) -> dict:
        return {
            "facts_stored": len(self.memory.preferences) + len(self.memory.critical_constraints),
            "facts_extracted": self.memory.facts_extracted,
            "facts_invalidated": self.memory.facts_invalidated,
            "critical_constraints": len(self.memory.critical_constraints),
            "topics": len(self.memory.topics),
            "budget_entries": len(self.memory.budget_entries),
            "confirmed_items": len(self.memory.confirmed_items),
            "invalidated_items": len(self.memory.invalidated_items),
        }

    # ── Display ───────────────────────────────────────────────────────────────

    def display_table(self) -> None:
        """Pretty-print current memory state in terminal."""
        table = Table(title="📋 Memory State", show_header=True, header_style="bold cyan")
        table.add_column("Category", style="cyan",  width=18)
        table.add_column("Key",      style="white", width=24)
        table.add_column("Value",    style="green", width=34)
        table.add_column("Status",   style="yellow", width=12)

        if self.memory.topics:
            table.add_row("Session", "Topics", ", ".join(self.memory.topics), "✅ Active")
        if self.memory.total_budget:
            table.add_row(
                "Budget",
                "Total / Spent / Left",
                f"{self.memory.total_budget:,.0f} / {self.memory.budget_spent:,.0f} / {self.memory.budget_remaining:,.0f}",
                "✅ Active",
            )
        for c in self.memory.critical_constraints:
            table.add_row("⚠️  CRITICAL", "Constraint", c[:50], "🔴 Must Follow")
        for key, pref in self.memory.preferences.items():
            status = "✅ Active" if pref.is_active else "❌ Invalid"
            table.add_row("Preference", key, str(pref.value)[:50], status)

        console.print(table)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.memory.model_dump(), f, indent=2, default=str)
        console.print(f"  [dim]💾 Session saved → {path}[/dim]")

    def load(self, path: str) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.memory = StructuredMemory(**data)
            console.print(f"  [dim]📂 Session loaded ← {path}[/dim]")
            return True
        except FileNotFoundError:
            return False
        except Exception as e:
            console.print(f"  [red]Session load error: {e}[/red]")
            return False

    # ── Internal ──────────────────────────────────────────────────────────────

    def _touch(self) -> None:
        self.memory.last_updated = datetime.now().isoformat()
