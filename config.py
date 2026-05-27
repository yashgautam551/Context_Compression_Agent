"""
config.py  –  Central configuration
====================================
Copy .env.template → .env and fill in your keys before running.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── AI Provider ───────────────────────────────────────────────────────────────
AI_PROVIDER = os.getenv("AI_PROVIDER", "groq").lower()   # "groq" | "openai"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL",   "gpt-4o-mini")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL",   "llama-3.3-70b-versatile")

# ── Web Search ────────────────────────────────────────────────────────────────
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
USE_REAL_WEB   = os.getenv("USE_REAL_WEB", "true").lower() == "true"

# ── Context Window ────────────────────────────────────────────────────────────
MAX_CONTEXT_TOKENS    = int(os.getenv("MAX_CONTEXT_TOKENS",    "6000"))
COMPRESSION_THRESHOLD = int(os.getenv("COMPRESSION_THRESHOLD", "4000"))
EPISODIC_BUFFER_SIZE  = int(os.getenv("EPISODIC_BUFFER_SIZE",  "8"))
SEMANTIC_TOP_K        = int(os.getenv("SEMANTIC_TOP_K",        "3"))

# ── Memory ────────────────────────────────────────────────────────────────────
SESSION_PATH = "session.json"

# Keywords that mean "ignore what I said before"
STALE_INVALIDATION_KEYWORDS = [
    "scratch that", "forget", "actually", "instead", "cancel",
    "change", "never mind", "ignore", "not anymore", "switch to",
    "let's do", "scrap that", "drop that", "remove that",
    "start over", "new plan", "changed my mind", "disregard",
    "take that back", "strike that", "redo", "revise",
]

# ── Tool Compression ──────────────────────────────────────────────────────────
TOOL_TRACE_MAX_TOKENS = 800    # compress if tool result exceeds this
TOOL_SUMMARY_TARGET   = 200    # compress down to roughly this many tokens

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_active_model() -> str:
    return OPENAI_MODEL if AI_PROVIDER == "openai" else GROQ_MODEL

def get_active_api_key() -> str:
    return OPENAI_API_KEY if AI_PROVIDER == "openai" else GROQ_API_KEY

def validate_config() -> tuple[bool, list[str]]:
    errors: list[str] = []
    if AI_PROVIDER not in ("openai", "groq"):
        errors.append(f"AI_PROVIDER must be 'openai' or 'groq', got '{AI_PROVIDER}'")
    if AI_PROVIDER == "groq"   and not GROQ_API_KEY:
        errors.append("GROQ_API_KEY missing in .env")
    if AI_PROVIDER == "openai" and not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY missing in .env")
    if MAX_CONTEXT_TOKENS < 1000:
        errors.append(f"MAX_CONTEXT_TOKENS too low: {MAX_CONTEXT_TOKENS}")
    if EPISODIC_BUFFER_SIZE < 2:
        errors.append(f"EPISODIC_BUFFER_SIZE too low: {EPISODIC_BUFFER_SIZE}")
    return len(errors) == 0, errors

def print_config_summary():
    ok, errors = validate_config()
    key = get_active_api_key()
    print("=" * 50)
    print("CONFIGURATION SUMMARY")
    print("=" * 50)
    print(f"Provider:      {AI_PROVIDER.upper()}")
    print(f"Model:         {get_active_model()}")
    print(f"API Key:       {'✓ Set' if key else '✗ MISSING'}")
    print(f"Web Search:    {'✓ Enabled' if USE_REAL_WEB else '✗ Offline'}")
    print(f"Max Tokens:    {MAX_CONTEXT_TOKENS}")
    print(f"Compress At:   {COMPRESSION_THRESHOLD}")
    print(f"Buffer Size:   {EPISODIC_BUFFER_SIZE} turns")
    print(f"Valid Config:  {'✓ YES' if ok else '✗ NO'}")
    for err in errors:
        print(f"  ERROR: {err}")
    print("=" * 50)

if __name__ == "__main__":
    print_config_summary()
