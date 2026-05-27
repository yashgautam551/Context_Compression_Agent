"""
agent/fact_extractor.py
========================
Extracts structured facts from raw user messages and stores them
in StructuredMemory WITHOUT calling the LLM.

Runs before every LLM call — fast, rule-based, zero API cost.

Domains covered
---------------
  Finance      – budget amounts in any currency (INR lakh/crore, USD, EUR…)
  Health       – allergies, dietary needs, medical constraints
  Time         – deadlines, durations, schedules
  Scope        – number of people / team size
  Preferences  – quality level (budget/premium), urgency, mode
  Work/Study   – programming language, framework, subject, topic
  Hard limits  – "never", "must not", "required", "mandatory"

None of these are travel-specific.  The same patterns fire whether the
user is planning a trip, debugging code, shopping, or managing a project.
"""

import re
from typing import Any
from rich.console import Console

from memory.structured_memory import StructuredMemoryManager

console = Console()


# ── Helpers ───────────────────────────────────────────────────────────────────

_SIMPLE_WORDS = {
    "hi", "hii", "hello", "hey", "hlo", "greetings",
    "thanks", "thank you", "thankyou", "thx", "ty",
    "ok", "okay", "k", "fine", "sure", "great",
    "bye", "goodbye", "exit", "quit",
    "yes", "no", "yep", "nope", "yeah", "nah",
    "good", "nice", "cool", "got it", "understood",
}

def is_simple_message(message: str) -> bool:
    """True for greetings/acks that need no tool calls."""
    words = message.lower().strip().split()
    if len(words) <= 3:
        return any(w in _SIMPLE_WORDS for w in words)
    return False


# ── Fact Extractor ────────────────────────────────────────────────────────────

class FactExtractor:
    """
    Rule-based extractor — domain-agnostic.

    Extracts:
      • Budget / cost limits  (any currency)
      • Hard constraints      (allergy, medical, legal, policy)
      • Preferences / style   (quality level, urgency, mode)
      • Durations / deadlines (days, weeks, hours, by <date>)
      • Scope                 (number of people, team size)
      • Tech context          (language, framework, tool)
    """

    # ── 1. Budget patterns ────────────────────────────────────────────────────
    # Ordered: specific units first, generic last
    _BUDGET_PATTERNS = [
        # Indian number system (must come before plain digits)
        (r"(\d+(?:\.\d+)?)\s*(?:lakh|lac)s?\s*(?:rupees?|inr|rs\.?)?",   100_000, "INR"),
        (r"(\d+(?:\.\d+)?)\s*crores?\s*(?:rupees?|inr|rs\.?)?",          10_000_000, "INR"),
        # Dollar signs / words
        (r"\$\s*([\d,]+(?:\.\d+)?)",                                       1, "USD"),
        (r"([\d,]+(?:\.\d+)?)\s*(?:dollars?|usd)\b",                      1, "USD"),
        # Rupee
        (r"₹\s*([\d,]+(?:\.\d+)?)",                                        1, "INR"),
        (r"([\d,]+(?:\.\d+)?)\s*(?:rupees?|inr|rs\.?)\b",                 1, "INR"),
        # Euro / GBP / JPY / AED
        (r"€\s*([\d,]+(?:\.\d+)?)",                                        1, "EUR"),
        (r"([\d,]+(?:\.\d+)?)\s*(?:euros?|eur)\b",                        1, "EUR"),
        (r"£\s*([\d,]+(?:\.\d+)?)",                                        1, "GBP"),
        (r"([\d,]+(?:\.\d+)?)\s*(?:pounds?|gbp)\b",                       1, "GBP"),
        (r"¥\s*([\d,]+(?:\.\d+)?)",                                        1, "JPY"),
        (r"([\d,]+(?:\.\d+)?)\s*(?:yen|jpy)\b",                           1, "JPY"),
        # Generic phrases
        (r"budget\s+(?:is\s+|of\s+|:?\s*)[\$₹€£]?\s*([\d,]+)",           1, ""),
        (r"(?:spend|spending|cost)\s+(?:up\s+to\s+|around\s+|of\s+)?[\$₹€£]?\s*([\d,]+)", 1, ""),
        (r"(?:max|maximum|limit)\s+(?:budget\s+)?(?:is\s+)?[\$₹€£]?\s*([\d,]+)", 1, ""),
        (r"(?:total\s+)?(?:budget|funds?)\s*[=:]\s*[\$₹€£]?\s*([\d,]+)", 1, ""),
    ]

    # ── 2. Hard constraints ───────────────────────────────────────────────────
    # These are things the agent must NEVER violate — any domain
    _CONSTRAINTS: list[tuple[list[str], str]] = [
        # Food / health allergies
        (["shellfish allerg", "allergic to shellfish"],
            "SHELLFISH ALLERGY – Never recommend shellfish"),
        (["seafood allerg", "allergic to seafood"],
            "SEAFOOD ALLERGY – Avoid all seafood"),
        (["nut allerg", "allergic to nuts", "tree nut"],
            "NUT ALLERGY – Avoid all nuts"),
        (["peanut allerg", "allergic to peanut"],
            "PEANUT ALLERGY – Strictly avoid peanuts"),
        (["gluten", "celiac", "coeliac"],
            "GLUTEN FREE – No gluten-containing items"),
        (["dairy free", "lactose", "dairy allerg", "milk allerg"],
            "DAIRY FREE – No dairy products"),
        (["i am vegetarian", "i'm vegetarian", "im vegetarian",
          "strictly vegetarian", "pure veg", "i am veg", "i'm veg",
          "am vegetarian", "only vegetarian", "vegetarian only",
          "no meat", "no non-veg", "no nonveg", "no chicken", "no fish"],
            "VEGETARIAN – No meat or fish"),
        (["i am vegan", "i'm vegan", "im vegan", "strictly vegan"],
            "VEGAN – No animal products"),
        (["halal only", "halal food", "need halal"],
            "HALAL ONLY – Halal-certified only"),
        (["kosher", "need kosher"],
            "KOSHER ONLY – Kosher-certified only"),
        # Medical / accessibility
        (["wheelchair", "mobility impaired", "disabled access"],
            "ACCESSIBILITY – Requires wheelchair/mobility access"),
        (["diabetic", "diabetes"],
            "DIABETIC – Low-sugar options required"),
        # Legal / policy
        (["must not", "never allow", "strictly prohibited", "not allowed"],
            "HARD PROHIBITION – Check details in conversation"),
        (["required by law", "legally required", "compliance required"],
            "LEGAL REQUIREMENT – Must comply"),
        # Work / project constraints
        (["no external libraries", "no third.party", "vanilla only", "no dependencies"],
            "DEPENDENCY CONSTRAINT – No external libraries"),
        (["must use python", "python only", "python required"],
            "LANGUAGE CONSTRAINT – Python required"),
        (["must use javascript", "js only", "javascript required"],
            "LANGUAGE CONSTRAINT – JavaScript required"),
        (["open source only", "must be open source", "no proprietary"],
            "LICENSE CONSTRAINT – Open source only"),
    ]

    # ── 3. Preferences / quality level ───────────────────────────────────────
    # General quality/urgency preferences — not travel-specific
    _QUALITY_LEVELS: list[tuple[str, list[str]]] = [
        ("budget",    ["budget", "cheap", "cheapest", "low.cost", "economical",
                       "affordable", "inexpensive", "value for money", "free"]),
        ("premium",   ["premium", "high.end", "luxury", "best quality",
                       "top.tier", "enterprise", "professional grade"]),
        ("mid-range", ["mid.range", "moderate", "average", "standard",
                       "reasonable", "middle ground"]),
        ("urgent",    ["urgent", "asap", "immediately", "right now",
                       "as soon as possible", "emergency", "critical"]),
        ("flexible",  ["no rush", "take your time", "whenever", "not urgent",
                       "low priority", "flexible"]),
    ]

    # ── 4. Duration / deadline patterns ──────────────────────────────────────
    _DURATION_PATTERNS = [
        # Exact durations
        (r"(\d+)\s*hours?",                   1/24,  "hours"),
        (r"(\d+)\s*days?",                    1,     "days"),
        (r"(\d+)\s*nights?",                  1,     "days"),   # nights ≈ days
        (r"(\d+)\s*weeks?",                   7,     "days"),
        (r"(\d+)\s*months?",                  30,    "days"),
        # Deadline phrases
        (r"by\s+(?:end\s+of\s+)?(?:today|tonight)",  0.5,  "deadline_days"),
        (r"by\s+(?:end\s+of\s+)?tomorrow",           1,    "deadline_days"),
        (r"by\s+(?:this\s+)?(?:friday|monday|tuesday|wednesday|thursday|saturday|sunday)", 5, "deadline_days"),
        (r"deadline\s+(?:is\s+)?(?:in\s+)?(\d+)\s*days?",   1, "deadline_days"),
    ]

    # ── 5. Scope / team size ─────────────────────────────────────────────────
    _SCOPE_SOLO = {
        "just me", "only me", "by myself", "alone", "solo",
        "for myself", "i am the only", "single user", "individual",
        "just myself",
    }

    # ── 6. Tech stack context ────────────────────────────────────────────────
    _TECH_LANGUAGES = [
        "python", "javascript", "typescript", "java", "c++", "c#", "go",
        "rust", "ruby", "php", "swift", "kotlin", "dart", "scala", "r",
    ]
    _TECH_FRAMEWORKS = [
        "react", "vue", "angular", "django", "flask", "fastapi", "spring",
        "express", "nextjs", "nuxtjs", "laravel", "rails", "flutter",
        "tensorflow", "pytorch", "sklearn", "pandas", "numpy",
    ]

    # ─────────────────────────────────────────────────────────────────────────

    def extract(
        self,
        message: str,
        turn: int,
        memory: StructuredMemoryManager,
    ) -> dict[str, Any]:
        """
        Extract all facts from `message`, store in `memory`.
        Returns dict of what was found (for logging / metadata).
        """
        extracted: dict[str, Any] = {}
        msg_lower = message.lower()

        # 1. Budget
        budget = self._extract_budget(msg_lower)
        if budget:
            amount, currency = budget
            memory.set_total_budget(amount, currency=currency, turn=turn)
            extracted["budget"] = f"{currency} {amount:,.0f}"

        # 2. Hard constraints
        constraint = self._extract_constraint(msg_lower)
        if constraint:
            memory.add_critical_constraint(constraint, turn=turn)
            extracted["constraint"] = constraint

        # 3. Quality / urgency preference
        quality = self._extract_quality(msg_lower)
        if quality:
            memory.set_preference(
                "quality_level", quality, "preference",
                source_text=message[:100], importance="high", turn=turn
            )
            extracted["quality"] = quality

        # 4. Duration / deadline
        duration = self._extract_duration(msg_lower, message)
        if duration:
            key, val, unit = duration
            memory.set_preference(
                key, val, "time",
                source_text=message[:100], turn=turn
            )
            extracted[key] = f"{val} {unit}"

        # 5. Scope (how many people / users)
        scope = self._extract_scope(msg_lower)
        if scope is not None:
            memory.set_preference(
                "scope_count", scope, "scope",
                source_text=message[:80], turn=turn
            )
            extracted["scope_count"] = scope

        # 6. Tech context
        tech = self._extract_tech(msg_lower)
        if tech:
            for k, v in tech.items():
                memory.set_preference(k, v, "tech", turn=turn)
            extracted.update(tech)

        # 7. Topic inference (very lightweight)
        if len(message.split()) > 6:
            quoted = re.findall(r'"([^"]{3,60})"', message)
            if quoted:
                memory.add_topic(quoted[0])
            # Detect "help me with X" / "I need X" / "working on X"
            topic_match = re.search(
                r"(?:help\s+(?:me\s+)?(?:with|on)|working\s+on|i\s+need|"
                r"i\s+want|create|build|write|fix|debug|explain|analyse?)\s+(.{5,60}?)(?:\.|,|$)",
                msg_lower
            )
            if topic_match:
                memory.add_topic(topic_match.group(1).strip()[:60])

        if extracted:
            console.print(f"  [green]📊 Facts extracted:[/green] {extracted}")

        return extracted

    # ── Private extractors ────────────────────────────────────────────────────

    def _extract_budget(self, msg: str) -> tuple[float, str] | None:
        for pattern, multiplier, currency in self._BUDGET_PATTERNS:
            m = re.search(pattern, msg)
            if m:
                try:
                    raw = float(m.group(1).replace(",", ""))
                    amount = raw * multiplier
                    if amount > 0 and amount <= 10_000_000_000:
                        cur = currency or self._infer_currency(msg)
                        return amount, cur
                except (ValueError, IndexError):
                    continue
        return None

    def _extract_constraint(self, msg: str) -> str | None:
        for triggers, constraint_str in self._CONSTRAINTS:
            if any(t in msg for t in triggers):
                return constraint_str
        # Generic "never do X" / "must not X"
        m = re.search(r"(?:never|must\s+not|do\s+not|don[''']t)\s+(?:use\s+|do\s+|add\s+|include\s+)?(.{3,40}?)(?:\.|,|$)", msg)
        if m:
            thing = m.group(1).strip()
            if len(thing) > 3:
                return f"HARD CONSTRAINT – Never: {thing}"
        return None

    def _extract_quality(self, msg: str) -> str | None:
        # Scan ALL patterns and take the LAST hit so that
        # "budget is $500, I want premium quality" → premium (not budget)
        found = None
        for level, keywords in self._QUALITY_LEVELS:
            for kw in keywords:
                if re.search(kw, msg):
                    found = level   # keep overwriting — last match wins
        return found

    def _extract_duration(self, msg: str, raw: str) -> tuple[str, float, str] | None:
        for pattern, multiplier, unit in self._DURATION_PATTERNS:
            m = re.search(pattern, msg)
            if m:
                try:
                    if m.lastindex and m.lastindex >= 1:
                        val = float(m.group(1)) * multiplier
                    else:
                        val = multiplier   # fixed value (e.g. "by tomorrow" = 1)
                    val = round(val, 1)
                    if 0.1 <= val <= 3650:
                        key = "deadline_days" if unit == "deadline_days" else "duration_days"
                        return key, val, unit
                except (ValueError, IndexError):
                    continue
        return None

    def _extract_scope(self, msg: str) -> int | None:
        if any(w in msg for w in self._SCOPE_SOLO):
            return 1
        patterns = [
            r"(\d+)\s*(?:people|persons?|users?|members?|students?|clients?|customers?|seats?)",
            r"team\s+of\s+(\d+)",
            r"group\s+of\s+(\d+)",
            r"(\d+)\s*(?:of\s+us|colleagues?|participants?|attendees?)",
        ]
        for p in patterns:
            m = re.search(p, msg)
            if m:
                try:
                    n = int(m.group(1))
                    if 1 <= n <= 100_000:
                        return n
                except (ValueError, IndexError):
                    pass
        return None

    def _extract_tech(self, msg: str) -> dict[str, str]:
        found: dict[str, str] = {}
        for lang in self._TECH_LANGUAGES:
            if re.search(rf"\b{lang}\b", msg):
                found["tech_language"] = lang
                break
        for fw in self._TECH_FRAMEWORKS:
            if re.search(rf"\b{fw}\b", msg):
                found["tech_framework"] = fw
                break
        return found

    @staticmethod
    def _infer_currency(text: str) -> str:
        if any(w in text for w in ("rupee", "inr", r"\brs\b", "₹", "lakh", "crore")):
            return "INR"
        if any(w in text for w in ("euro", "eur", "€")):
            return "EUR"
        if any(w in text for w in ("pound", "gbp", "£")):
            return "GBP"
        if any(w in text for w in ("yen", "jpy", "¥")):
            return "JPY"
        if any(w in text for w in ("aed", "dirham")):
            return "AED"
        return "USD"
