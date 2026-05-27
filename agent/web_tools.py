"""
agent/web_tools.py
===================
Online tools with graceful offline fallback.
Every function works even without internet — it just returns less live data.

Tools
-----
  web_search      – DuckDuckGo (free) or Tavily (better, optional key)
  fetch_page      – download and extract text from any URL
  weather_fetch   – Open-Meteo (free, no key)
  exchange_rate   – Frankfurter API (free, no key)
  calculate       – always offline (imported from tools.py)
  budget_tracker  – always offline (imported from tools.py)
  remember        – always offline (imported from tools.py)
  set_reminder    – always offline (imported from tools.py)
  text_stats      – always offline (imported from tools.py)
"""

import os
import re
import json
import requests
from datetime import datetime
from typing import Any
from rich.console import Console

from agent.tools import (
    budget_tracker, calculate, remember,
    set_reminder, text_stats, execute_tool, _budget,
)

console = Console()

# ── Availability checks ───────────────────────────────────────────────────────

TAVILY_KEY = os.getenv("TAVILY_API_KEY", "")
HAS_TAVILY = bool(TAVILY_KEY)

try:
    from duckduckgo_search import DDGS as _DDGS
    HAS_DDG = True
except ImportError:
    HAS_DDG = False

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (compatible; GeneralAgent/1.0)"})

console.print(
    f"  [dim]🌐 Web: DDG={'✓' if HAS_DDG else '✗'} | "
    f"Tavily={'✓' if HAS_TAVILY else '✗'} | "
    f"OpenMeteo=✓ | Frankfurter=✓[/dim]"
)


# ── Search helpers ────────────────────────────────────────────────────────────

def _ddg(query: str, n: int = 5) -> list[dict]:
    if not HAS_DDG:
        return []
    try:
        return [
            {"title": r.get("title",""), "snippet": r.get("body","")[:400],
             "url": r.get("href",""), "source": "duckduckgo"}
            for r in _DDGS().text(query, max_results=n)
        ]
    except Exception as e:
        console.print(f"  [dim yellow]DDG: {e}[/dim yellow]")
        return []

def _tavily(query: str, n: int = 5) -> list[dict]:
    if not HAS_TAVILY:
        return []
    try:
        from tavily import TavilyClient
        resp = TavilyClient(api_key=TAVILY_KEY).search(
            query=query, search_depth="basic", max_results=n, include_answer=True
        )
        return [
            {"title": r.get("title",""), "snippet": r.get("content","")[:400],
             "url": r.get("url",""), "answer": resp.get("answer",""), "source": "tavily"}
            for r in resp.get("results", [])
        ]
    except Exception as e:
        console.print(f"  [dim yellow]Tavily: {e}[/dim yellow]")
        return []


# ── Tool functions ────────────────────────────────────────────────────────────

def web_search(query: str, context: str = "") -> dict:
    """Search the web for anything — news, prices, docs, facts, people."""
    console.print(f"  [dim]🌐 web_search: '{query[:70]}'[/dim]")
    full_q = f"{query} {context}".strip() if context else query
    results = _tavily(full_q) or _ddg(full_q)
    if results:
        return {"query": query, "results": results,
                "total": len(results), "source": results[0].get("source","web")}
    console.print("  [dim yellow]Offline – no web results[/dim yellow]")
    return {"query": query, "results": [], "source": "offline",
            "note": f"No internet. Answer from training knowledge for: '{query}'"}


def fetch_page(url: str) -> dict:
    """Download and extract readable text from any URL."""
    console.print(f"  [dim]📄 fetch_page: {url[:70]}[/dim]")
    try:
        resp = _SESSION.get(url, timeout=10)
        resp.raise_for_status()
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script","style","nav","footer","header"]):
                tag.decompose()
            text = " ".join(soup.get_text(separator=" ").split())[:3000]
        except ImportError:
            text = re.sub(r"<[^>]+>", " ", resp.text)
            text = " ".join(text.split())[:3000]
        return {"url": url, "content": text, "status": resp.status_code}
    except requests.exceptions.ConnectionError:
        return {"url": url, "error": "No internet connection"}
    except Exception as e:
        return {"url": url, "error": str(e)[:100]}


def weather_fetch(location: str, days: int = 5) -> dict:
    """Real weather forecast via Open-Meteo (free, no key needed)."""
    console.print(f"  [dim]🌤 weather: {location}[/dim]")
    days = max(1, min(days, 7))
    try:
        geo = _SESSION.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1}, timeout=6
        ).json()
        if not geo.get("results"):
            return {"location": location, "error": "City not found"}
        place = geo["results"][0]
        lat, lon = place["latitude"], place["longitude"]
        city = place.get("name", location)
        country = place.get("country", "")

        wx = _SESSION.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon, "timezone": "auto",
            "daily": "temperature_2m_max,temperature_2m_min,weathercode,precipitation_probability_max",
            "forecast_days": days,
        }, timeout=8).json()

        d = wx.get("daily", {})
        _WC = {0:"Clear",1:"Mainly clear",2:"Partly cloudy",3:"Overcast",
               45:"Foggy",51:"Drizzle",61:"Rain",71:"Snow",80:"Showers",95:"Thunderstorm"}
        forecast = [
            {"date": d["time"][i],
             "condition": _WC.get(d["weathercode"][i], f"Code {d['weathercode'][i]}"),
             "high": f"{d['temperature_2m_max'][i]:.0f}°C",
             "low":  f"{d['temperature_2m_min'][i]:.0f}°C",
             "rain_chance": f"{d['precipitation_probability_max'][i]:.0f}%"}
            for i in range(min(len(d.get("time",[])), days))
        ]
        return {"location": f"{city}, {country}", "forecast": forecast, "source": "Open-Meteo"}
    except requests.exceptions.ConnectionError:
        return {"location": location, "error": "No internet", "source": "offline"}
    except Exception as e:
        return {"location": location, "error": str(e)[:80]}


def exchange_rate(from_currency: str = "USD", to_currency: str = "INR") -> dict:
    """Live currency exchange rate via Frankfurter (free, no key)."""
    console.print(f"  [dim]💱 {from_currency}→{to_currency}[/dim]")
    try:
        data = _SESSION.get(
            f"https://api.frankfurter.app/latest",
            params={"from": from_currency.upper(), "to": to_currency.upper()},
            timeout=6
        ).json()
        rate = data.get("rates", {}).get(to_currency.upper())
        if not rate:
            raise ValueError("Rate not found")
        return {
            "from": from_currency.upper(), "to": to_currency.upper(),
            "rate": rate, "date": data.get("date"),
            "example": f"1 {from_currency.upper()} = {rate:.4f} {to_currency.upper()}",
            "source": "Frankfurter API",
        }
    except requests.exceptions.ConnectionError:
        return _fallback_rate(from_currency, to_currency)
    except Exception as e:
        return _fallback_rate(from_currency, to_currency)

def _fallback_rate(fc: str, tc: str) -> dict:
    _R = {
        ("USD","INR"):83.5, ("USD","EUR"):0.92, ("USD","GBP"):0.79,
        ("USD","JPY"):149.5,("EUR","INR"):90.8, ("GBP","USD"):1.27,
        ("INR","USD"):0.012,("EUR","USD"):1.09, ("GBP","INR"):106.0,
    }
    rate = _R.get((fc.upper(), tc.upper()), 1.0)
    return {
        "from": fc.upper(), "to": tc.upper(), "rate": rate,
        "example": f"1 {fc.upper()} = {rate:.4f} {tc.upper()}",
        "source": "Offline fallback (approximate)",
    }


# ── Registry ──────────────────────────────────────────────────────────────────

WEB_TOOL_REGISTRY: dict[str, Any] = {
    "web_search":     web_search,
    "fetch_page":     fetch_page,
    "weather_fetch":  weather_fetch,
    "exchange_rate":  exchange_rate,
    "budget_tracker": budget_tracker,
    "calculate":      calculate,
    "remember":       remember,
    "set_reminder":   set_reminder,
    "text_stats":     text_stats,
}

WEB_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for any topic: facts, news, prices, documentation, "
                "research, recipes, code examples, local info, comparisons, etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query":   {"type": "string", "description": "Search query"},
                    "context": {"type": "string", "description": "Optional extra context"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Download and read the content of any webpage or URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to fetch"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "weather_fetch",
            "description": "Get real weather forecast for any city. Free, no API key needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                    "days":     {"type": "integer", "description": "Forecast days 1–7 (default 5)"},
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exchange_rate",
            "description": "Get live currency exchange rate between any two currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_currency": {"type": "string", "description": "Source currency e.g. USD, INR, EUR"},
                    "to_currency":   {"type": "string", "description": "Target currency e.g. INR, EUR, GBP"},
                },
                "required": ["from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "budget_tracker",
            "description": "Track any budget: project costs, shopping, event, freelance income, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action":       {"type": "string", "enum": ["set_budget","add_expense","get_status"]},
                    "category":     {"type": "string"},
                    "amount":       {"type": "number"},
                    "description":  {"type": "string"},
                    "total_budget": {"type": "number"},
                    "currency":     {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate any mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "Permanently store an important fact, constraint, or preference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key":   {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_reminder",
            "description": "Store a reminder, deadline, or follow-up note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note":   {"type": "string"},
                    "due_in": {"type": "string"},
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "text_stats",
            "description": "Count words, characters, sentences, paragraphs, and reading time of any text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                },
                "required": ["text"],
            },
        },
    },
]


def execute_web_tool(tool_name: str, tool_args: dict) -> Any:
    args = {k: v for k, v in tool_args.items() if v is not None}
    fn = WEB_TOOL_REGISTRY.get(tool_name)
    if fn:
        try:
            return fn(**args)
        except TypeError as e:
            console.print(f"  [yellow]Arg mismatch ({tool_name}): {e}[/yellow]")
        except Exception as e:
            console.print(f"  [red]Tool error ({tool_name}): {e}[/red]")
    return execute_tool(tool_name, args)
