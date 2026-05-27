"""
agent/tools.py
===============
General-purpose OFFLINE tools.  No internet required.

Tools
-----
  calculate       – safe arithmetic evaluator
  budget_tracker  – stateful spend/balance tracker
  remember        – explicitly store a fact in memory
  web_search      – offline stub (returns graceful "no results" response)
  set_reminder    – store a deadline or reminder note
  text_stats      – word/char/sentence count on any text
"""

import re
from datetime import datetime
from typing import Any
from rich.console import Console

console = Console()


# ── Shared budget state ───────────────────────────────────────────────────────

class _BudgetState:
    def __init__(self):
        self.total: float = 0.0
        self.currency: str = "USD"
        self.entries: list[dict] = []

    def reset(self, total: float, currency: str = "USD"):
        self.total = total
        self.currency = currency
        self.entries = []

    @property
    def spent(self) -> float:
        return sum(e["amount"] for e in self.entries)

    @property
    def remaining(self) -> float:
        return self.total - self.spent


_budget = _BudgetState()


# ── Tool functions ────────────────────────────────────────────────────────────

def calculate(expression: str) -> dict:
    """Safe arithmetic.  Supports + - * / ** % ( ) and spaces."""
    clean = expression.strip()
    if not re.fullmatch(r"[\d\s\.\+\-\*/\%\(\)]+", clean):
        return {"error": f"Unsafe characters in expression: {expression!r}", "result": None}
    try:
        result = eval(clean, {"__builtins__": {}})   # noqa: S307
        return {
            "expression": expression,
            "result": result,
            "formatted": f"{result:,.4f}".rstrip("0").rstrip(".") if isinstance(result, float) else str(result),
        }
    except Exception as e:
        return {"error": str(e), "result": None}


def budget_tracker(
    action: str,
    category: str = "",
    amount: float = 0.0,
    description: str = "",
    total_budget: float = 0.0,
    currency: str = "USD",
) -> dict:
    """
    Track income / expenses.  Works for any project, trip, event, etc.

    Actions
    -------
    set_budget   – set the total budget
    add_expense  – record a cost
    get_status   – see balance summary
    """
    global _budget

    if action == "set_budget":
        _budget.reset(total_budget or amount, currency or "USD")
        return {
            "action": "set_budget",
            "total": _budget.total,
            "currency": _budget.currency,
            "message": f"Budget set: {_budget.currency} {_budget.total:,.0f}",
        }

    if action == "add_expense":
        if amount <= 0:
            return {"error": "Amount must be > 0"}
        _budget.entries.append({
            "category":    category or "general",
            "amount":      amount,
            "description": description,
            "timestamp":   datetime.now().isoformat(),
        })
        remaining = _budget.remaining
        alert = ""
        if _budget.total and remaining < 0:
            alert = "🚨 OVER BUDGET"
        elif _budget.total and remaining < _budget.total * 0.1:
            alert = "⚠️  < 10% remaining"
        return {
            "action":    "add_expense",
            "category":  category,
            "amount":    amount,
            "spent":     _budget.spent,
            "remaining": remaining,
            "alert":     alert,
        }

    # get_status (default)
    if _budget.total == 0:
        return {"message": "No budget set yet. Use action='set_budget'."}
    return {
        "action":           "get_status",
        "total_budget":     _budget.total,
        "spent":            _budget.spent,
        "remaining":        _budget.remaining,
        "utilization_pct":  round(_budget.spent / _budget.total * 100, 1) if _budget.total else 0,
        "currency":         _budget.currency,
        "entries":          _budget.entries[-10:],
    }


def remember(key: str, value: str) -> dict:
    """Tell the agent to store an important fact permanently."""
    return {
        "action":  "remember",
        "key":     key,
        "value":   value,
        "message": f"Stored: {key} = {value}",
    }


def web_search(query: str, context: str = "") -> dict:
    """Offline stub — tells the LLM to answer from training knowledge."""
    return {
        "query":   query,
        "results": [],
        "source":  "offline",
        "note": (
            "Web search is offline. "
            "Please answer from your training knowledge for: "
            f"'{query}'"
        ),
    }


def set_reminder(note: str, due_in: str = "") -> dict:
    """Store a reminder note with optional due time."""
    return {
        "action":    "set_reminder",
        "note":      note,
        "due_in":    due_in,
        "stored_at": datetime.now().isoformat(),
        "message":   f"Reminder set: {note}" + (f" (due: {due_in})" if due_in else ""),
    }


def text_stats(text: str) -> dict:
    """Count words, characters, sentences, and paragraphs in any text."""
    words      = len(text.split())
    chars      = len(text)
    chars_ns   = len(text.replace(" ", ""))
    sentences  = len(re.findall(r"[.!?]+", text)) or 1
    paragraphs = len([p for p in text.split("\n\n") if p.strip()]) or 1
    return {
        "words":           words,
        "characters":      chars,
        "characters_no_spaces": chars_ns,
        "sentences":       sentences,
        "paragraphs":      paragraphs,
        "avg_word_length": round(chars_ns / max(words, 1), 1),
        "reading_time_min": round(words / 200, 1),   # ~200 wpm
    }


# ── Registry & definitions ────────────────────────────────────────────────────

TOOL_REGISTRY: dict[str, Any] = {
    "calculate":      calculate,
    "budget_tracker": budget_tracker,
    "remember":       remember,
    "web_search":     web_search,
    "set_reminder":   set_reminder,
    "text_stats":     text_stats,
}

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate any arithmetic expression. e.g. '2500 * 0.18', '(800+320)/3'",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression to evaluate"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "budget_tracker",
            "description": "Track a budget for any purpose: project, event, shopping, study, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action":       {"type": "string", "enum": ["set_budget", "add_expense", "get_status"]},
                    "category":     {"type": "string",  "description": "Category of expense (e.g. 'tools', 'courses', 'ads')"},
                    "amount":       {"type": "number",  "description": "Amount of money"},
                    "description":  {"type": "string",  "description": "Short description"},
                    "total_budget": {"type": "number",  "description": "Total budget (only for set_budget)"},
                    "currency":     {"type": "string",  "description": "Currency code e.g. INR, USD, EUR"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "Permanently store an important fact to remember throughout the conversation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key":   {"type": "string", "description": "What kind of fact: e.g. 'constraint', 'deadline', 'preference', 'requirement'"},
                    "value": {"type": "string", "description": "The fact itself"},
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search for information. Use when you need current data or facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query":   {"type": "string", "description": "What to search for"},
                    "context": {"type": "string", "description": "Optional extra context"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_reminder",
            "description": "Store a reminder, deadline, or note to follow up on.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note":   {"type": "string", "description": "What to remember"},
                    "due_in": {"type": "string", "description": "Optional: when it is due (e.g. '3 days', 'Friday')"},
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "text_stats",
            "description": "Count words, characters, sentences, and reading time of any text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to analyse"},
                },
                "required": ["text"],
            },
        },
    },
]


def execute_tool(tool_name: str, tool_args: dict) -> Any:
    fn = TOOL_REGISTRY.get(tool_name)
    if fn is None:
        return {"error": f"Unknown tool: {tool_name}"}
    try:
        return fn(**{k: v for k, v in tool_args.items() if v is not None})
    except TypeError as e:
        return {"error": str(e), "tool": tool_name}
    except Exception as e:
        console.print(f"  [red]Tool error ({tool_name}): {e}[/red]")
        return {"error": str(e), "tool": tool_name}
