"""
compression/tool_trace_compressor.py
======================================
Compresses verbose tool results so they fit inside the context window.

The problem
-----------
A web-search tool call returns 2,000+ tokens of raw JSON.
After 8 tool calls the context is 80 % tool noise, 20 % conversation.
The LLM starts ignoring older turns → "forgetting" the allergy / budget.

The solution
------------
Each tool result is compressed to a tight, scannable summary (~200 tokens).
The compressed form preserves:
  • Top 3 results / options (not all 20)
  • Key numbers: price, rating, duration
  • Source / disclaimer line
  • Packing tip (weather) or budget alert (finance)

Compressors are registered by tool name.
Any unknown tool falls back to generic truncation.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
import config

console = Console()


# ── Result wrapper ────────────────────────────────────────────────────────────

@dataclass
class CompressedToolResult:
    tool_name: str
    original_tokens: int
    compressed_text: str
    top_picks: list[dict] = field(default_factory=list)
    key_numbers: dict = field(default_factory=dict)

    @property
    def compressed_tokens(self) -> int:
        return _count_tokens(self.compressed_text)

    @property
    def compression_ratio(self) -> float:
        """Fraction reduced (0.0 = no reduction, 0.8 = 80 % smaller)."""
        if self.original_tokens == 0:
            return 0.0
        return 1.0 - (self.compressed_tokens / self.original_tokens)

    def to_context_string(self) -> str:
        return self.compressed_text


# ── Helpers ───────────────────────────────────────────────────────────────────

def _count_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(str(text)))
    except Exception:
        return max(1, len(str(text)) // 4)


def _to_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)


def _extract_price(text: str) -> str:
    """Pull the first recognisable price from a snippet."""
    patterns = [
        r'₹\s*[\d,]+(?:\.\d+)?',
        r'\$\s*[\d,]+(?:\.\d+)?',
        r'[\d,]+\s*(?:INR|USD|EUR|GBP)',
        r'(?:from|starting)\s+\$[\d,]+',
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(0).strip()
    return ""


def _extract_rating(text: str) -> str:
    for p in [r'(\d\.?\d*)\s*(?:/5|out of 5|★)', r'rated?\s*(\d\.?\d*)']:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            try:
                r = float(m.group(1))
                if 0 < r <= 5:
                    return f"⭐ {r}"
                if 0 < r <= 10:
                    return f"⭐ {r/2:.1f}"
            except ValueError:
                pass
    return ""


# ── Main compressor ───────────────────────────────────────────────────────────

class ToolTraceCompressor:
    """
    Compress any tool result to stay within the token budget.

    Register custom handlers:
        compressor.register("my_tool", my_handler_fn)

    Each handler signature:
        def handler(tool_name: str, raw: Any, context: str) -> CompressedToolResult
    """

    def __init__(
        self,
        max_tokens: int = config.TOOL_TRACE_MAX_TOKENS,
        target_tokens: int = config.TOOL_SUMMARY_TARGET,
    ):
        self.max_tokens = max_tokens
        self.target_tokens = target_tokens
        self._stats: list[dict] = []

        # Built-in handlers keyed by tool name (or name substring)
        self._handlers: dict[str, Any] = {
            # Search / info tools
            "web_search":        self._compress_list_result,
            "general_search":    self._compress_list_result,
            "fetch_page":        self._compress_list_result,
            # Structured list results (products, places, items, options)
            "places_search":     self._compress_places,
            "product_search":    self._compress_places,
            "hotel_search":      self._compress_places,
            "shop_search":       self._compress_places,
            "listing_search":    self._compress_places,
            # Price / transport
            "flight_search":     self._compress_flights,
            "price_search":      self._compress_flights,
            "transport_search":  self._compress_flights,
            # Environment data
            "weather_fetch":     self._compress_weather,
            # Finance tools (always exact)
            "budget_tracker":    self._compress_budget,
            "exchange_rate":     self._compress_flat,
            "currency_convert":  self._compress_flat,
            # Text / code results
            "text_stats":        self._compress_flat,
        }

    def register(self, tool_name: str, handler) -> None:
        """Register a custom compression handler for a tool."""
        self._handlers[tool_name] = handler

    # ── Public ────────────────────────────────────────────────────────────────

    def compress(
        self,
        tool_name: str,
        raw_result: Any,
        query_context: str = "",
    ) -> CompressedToolResult:
        raw_text = _to_text(raw_result)
        orig_tokens = _count_tokens(raw_text)

        # Already small enough – return as-is
        if orig_tokens <= self.target_tokens:
            return CompressedToolResult(
                tool_name=tool_name,
                original_tokens=orig_tokens,
                compressed_text=raw_text,
            )

        handler = self._find_handler(tool_name)
        result = handler(tool_name, raw_result, query_context)

        self._stats.append({
            "tool": tool_name,
            "original_tokens": orig_tokens,
            "compressed_tokens": result.compressed_tokens,
            "ratio": result.compression_ratio,
        })
        console.print(
            f"  [cyan]🔧 Compressed {tool_name}:[/cyan] "
            f"{orig_tokens} → {result.compressed_tokens} tokens "
            f"({result.compression_ratio:.0%} saved)"
        )
        return result

    def get_compression_stats(self) -> dict:
        if not self._stats:
            return {"total_calls": 0, "avg_reduction": 0, "tokens_saved": 0}
        orig  = sum(s["original_tokens"]  for s in self._stats)
        comp  = sum(s["compressed_tokens"] for s in self._stats)
        avg_r = sum(s["ratio"]            for s in self._stats) / len(self._stats)
        return {
            "total_calls": len(self._stats),
            "total_original_tokens": orig,
            "total_compressed_tokens": comp,
            "tokens_saved": orig - comp,
            "avg_compression_ratio": round(avg_r, 3),
        }

    # ── Handler lookup ────────────────────────────────────────────────────────

    def _find_handler(self, tool_name: str):
        if tool_name in self._handlers:
            return self._handlers[tool_name]
        # Partial match
        for key, fn in self._handlers.items():
            if key in tool_name or tool_name in key:
                return fn
        return self._compress_generic

    # ── Built-in handlers ─────────────────────────────────────────────────────

    def _compress_list_result(self, tool_name: str, raw: Any, context: str) -> CompressedToolResult:
        """
        Generic list-of-results compressor.
        Works for web_search, general_search, any tool returning
        {"results": [...]} or {"items": [...]} or a plain list.
        """
        if isinstance(raw, dict):
            items = raw.get("results") or raw.get("items") or raw.get("data") or [raw]
        elif isinstance(raw, list):
            items = raw
        else:
            items = [{"title": "Result", "snippet": str(raw)}]

        orig_tokens = _count_tokens(_to_text(raw))
        top_picks: list[dict] = []
        lines = [f"[{tool_name}] Results for: '{context[:60]}'"]

        for i, item in enumerate(items[:3]):
            if isinstance(item, dict):
                title   = item.get("title") or item.get("name") or f"Result {i+1}"
                snippet = item.get("snippet") or item.get("description") or item.get("content") or ""
                url     = item.get("url") or item.get("link") or ""
                price   = _extract_price(snippet + " " + title)
                rating  = _extract_rating(snippet)

                line = f"{i+1}. {str(title)[:80]}"
                if price:
                    line += f" | {price}"
                if rating:
                    line += f" | {rating}"
                if snippet:
                    line += f"\n   {str(snippet)[:200]}"
                if url:
                    line += f"\n   🔗 {url[:80]}"
                lines.append(line)
                top_picks.append({"title": title, "price": price})
            else:
                lines.append(f"{i+1}. {str(item)[:200]}")

        extra = len(items) - 3
        if extra > 0:
            lines.append(f"… and {extra} more results")

        for k in ("source", "note", "answer"):
            if isinstance(raw, dict) and k in raw:
                lines.append(f"{k}: {str(raw[k])[:100]}")

        return CompressedToolResult(
            tool_name=tool_name,
            original_tokens=orig_tokens,
            compressed_text="\n".join(lines),
            top_picks=top_picks,
        )

    def _compress_places(self, tool_name: str, raw: Any, context: str) -> CompressedToolResult:
        """Hotels / restaurants / activities."""
        if isinstance(raw, dict):
            places = raw.get("places") or raw.get("results") or raw.get("items") or [raw]
        elif isinstance(raw, list):
            places = raw
        else:
            places = [{"name": "Place", "description": str(raw)}]

        orig_tokens = _count_tokens(_to_text(raw))
        top_picks: list[dict] = []
        lines = [f"[{tool_name}] Places near '{context[:50]}'"]

        for i, place in enumerate(places[:4]):
            if isinstance(place, dict):
                name   = place.get("name") or place.get("title") or f"Option {i+1}"
                price  = place.get("price") or place.get("price_per_night") or _extract_price(_to_text(place))
                rating = place.get("rating") or _extract_rating(_to_text(place))
                desc   = place.get("description") or place.get("snippet") or ""
                loc    = place.get("location") or place.get("address") or ""

                line = f"{i+1}. {str(name)[:60]}"
                if price:
                    line += f" | 💰 {price}"
                if rating:
                    line += f" | ⭐ {rating}"
                if loc:
                    line += f" | 📍 {str(loc)[:40]}"
                if desc:
                    line += f"\n   {str(desc)[:180]}"
                lines.append(line)
                top_picks.append({"name": name, "price": str(price), "rating": str(rating)})
            else:
                lines.append(f"{i+1}. {str(place)[:200]}")

        if isinstance(raw, dict):
            for k in ("source", "note"):
                if k in raw:
                    lines.append(f"{k}: {str(raw[k])[:80]}")

        return CompressedToolResult(
            tool_name=tool_name,
            original_tokens=orig_tokens,
            compressed_text="\n".join(lines),
            top_picks=top_picks,
        )

    def _compress_flights(self, tool_name: str, raw: Any, context: str) -> CompressedToolResult:
        """Flight search results."""
        if isinstance(raw, dict):
            flights = raw.get("flights") or raw.get("results") or [raw]
        elif isinstance(raw, list):
            flights = raw
        else:
            flights = [raw]

        # Sort cheapest first
        try:
            flights = sorted(
                flights,
                key=lambda x: float(str(x.get("price", 9999)).replace("$", "").replace(",", ""))
                if isinstance(x, dict) else 9999,
            )
        except Exception:
            pass

        orig_tokens = _count_tokens(_to_text(raw))
        top_picks: list[dict] = []
        lines = [f"[{tool_name}] Flights: {context[:60]}"]

        for i, f in enumerate(flights[:3]):
            if isinstance(f, dict):
                airline  = f.get("airline") or f.get("carrier") or f"Option {i+1}"
                price    = f.get("price") or f.get("cost") or ""
                dep      = f.get("departure") or f.get("depart_time") or ""
                arr      = f.get("arrival")   or f.get("arrive_time")  or ""
                duration = f.get("duration") or ""
                stops    = f.get("stops") or "direct"

                line = f"{i+1}. {str(airline)[:40]}"
                if price:
                    line += f" | 💰 {price}"
                if dep and arr:
                    line += f" | {dep} → {arr}"
                if duration:
                    line += f" | ⏱ {duration}"
                stops_label = "✈ Direct" if str(stops) in ("direct", "0", "nonstop") else f"🔄 {stops}"
                line += f" | {stops_label}"

                lines.append(line)
                top_picks.append({"airline": str(airline), "price": str(price)})
            else:
                lines.append(f"{i+1}. {str(f)[:200]}")

        extra = len(flights) - 3
        if extra > 0:
            lines.append(f"… {extra} more options")

        if isinstance(raw, dict) and "disclaimer" in raw:
            lines.append(f"ℹ️  {raw['disclaimer'][:100]}")

        return CompressedToolResult(
            tool_name=tool_name,
            original_tokens=orig_tokens,
            compressed_text="\n".join(lines),
            top_picks=top_picks,
        )

    def _compress_weather(self, tool_name: str, raw: Any, context: str) -> CompressedToolResult:
        """Weather forecast – keep 5-day summary."""
        if isinstance(raw, dict):
            forecasts = (
                raw.get("forecast")
                or raw.get("daily")
                or raw.get("days")
                or [raw]
            )
            location = raw.get("location") or raw.get("city") or context
        else:
            forecasts = [raw]
            location = context

        orig_tokens = _count_tokens(_to_text(raw))
        top_picks: list[dict] = []
        lines = [f"[{tool_name}] Weather for {location}"]

        for day in forecasts[:5]:
            if isinstance(day, dict):
                date      = day.get("date") or day.get("day") or "—"
                condition = day.get("condition") or day.get("description") or day.get("summary") or "—"
                high      = day.get("high") or day.get("max_temp") or day.get("temp_high") or ""
                low       = day.get("low")  or day.get("min_temp") or day.get("temp_low")  or ""
                rain      = day.get("rain_chance") or day.get("precipitation") or ""

                line = f"• {date}: {condition}"
                if high and low:
                    line += f" | {low}°–{high}°"
                if rain:
                    line += f" | 🌧 {rain}%"
                lines.append(line)
                top_picks.append({"date": str(date), "condition": str(condition)})

        # Simple packing tip
        all_text = " ".join(str(f) for f in forecasts[:5]).lower()
        tips: list[str] = []
        if any(w in all_text for w in ("rain", "storm", "shower")):
            tips.append("umbrella")
        if any(w in all_text for w in ("cold", "snow", "freeze")):
            tips.append("warm layers")
        if any(w in all_text for w in ("hot", "sunny", "humid")):
            tips.append("sunscreen/light clothes")
        if tips:
            lines.append(f"📦 Pack: {', '.join(tips)}")

        return CompressedToolResult(
            tool_name=tool_name,
            original_tokens=orig_tokens,
            compressed_text="\n".join(lines),
            top_picks=top_picks,
        )

    def _compress_budget(self, tool_name: str, raw: Any, context: str) -> CompressedToolResult:
        """Budget tracker – always preserve exact numbers."""
        orig_tokens = _count_tokens(_to_text(raw))
        if isinstance(raw, dict):
            total     = raw.get("total_budget") or raw.get("budget") or 0
            spent     = raw.get("spent") or raw.get("total_spent") or 0
            remaining = raw.get("remaining") or (total - spent)
            entries   = raw.get("entries") or raw.get("breakdown") or []

            lines = [
                "[Budget Status]",
                f"Total: {total:,.0f} | Spent: {spent:,.0f} | Remaining: {remaining:,.0f}",
            ]
            if total:
                pct = spent / total * 100
                lines.append(f"Utilisation: {pct:.1f}%")
                if remaining < 0:
                    lines.append("🚨 OVER BUDGET")
                elif pct > 80:
                    lines.append("⚠️  Low budget")
            for e in (entries or [])[:5]:
                if isinstance(e, dict):
                    lines.append(f"  • {e.get('category','?')}: {e.get('amount',0):,.0f}")

            return CompressedToolResult(
                tool_name=tool_name,
                original_tokens=orig_tokens,
                compressed_text="\n".join(lines),
                key_numbers={"remaining": remaining, "spent": spent},
            )

        return CompressedToolResult(
            tool_name=tool_name,
            original_tokens=orig_tokens,
            compressed_text=str(raw)[:300],
        )

    def _compress_flat(self, tool_name: str, raw: Any, context: str) -> CompressedToolResult:
        """Flat dict – keep scalars, drop nested objects."""
        orig_tokens = _count_tokens(_to_text(raw))
        if isinstance(raw, dict):
            lines = [
                f"{k}: {str(v)[:120]}"
                for k, v in raw.items()
                if isinstance(v, (str, int, float, bool))
            ][:15]
            return CompressedToolResult(
                tool_name=tool_name,
                original_tokens=orig_tokens,
                compressed_text="\n".join(lines),
            )
        return self._compress_generic(tool_name, raw, context)

    def _compress_generic(self, tool_name: str, raw: Any, context: str) -> CompressedToolResult:
        """Last-resort: smart truncation."""
        raw_text = _to_text(raw)
        orig_tokens = _count_tokens(raw_text)
        limit = self.target_tokens * 4      # chars
        if len(raw_text) <= limit:
            compressed = raw_text
        else:
            compressed = raw_text[:limit] + f"\n…[{len(raw_text)-limit} chars truncated from {tool_name}]"
        return CompressedToolResult(
            tool_name=tool_name,
            original_tokens=orig_tokens,
            compressed_text=compressed,
        )
