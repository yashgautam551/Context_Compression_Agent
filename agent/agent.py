"""
agent/agent.py
===============
The General-Purpose Context Compression Agent (CCA).

What makes this different from a plain chatbot
-----------------------------------------------
1. Structured Memory   – facts are extracted and stored, not just "in the chat"
2. Episodic Buffer     – only the last N turns are sent verbatim; older turns
                         are compressed to one-line summaries
3. Semantic Retrieval  – relevant past turns are fetched by similarity, not
                         by proximity – so facts from turn 2 survive turn 30
4. Stale Detection     – when the user says "scratch that", old facts are
                         invalidated before the next prompt is built
5. Tool Compression    – raw tool results (often 2000+ tokens) are compressed
                         to ~200 tokens before entering context

Domain agnostic: works for travel planning, coding help, shopping advice,
customer support, tutoring – anything that needs persistent memory across
a long conversation.
"""

import json
import time
import os
from typing import Optional
from rich.console import Console
from rich.panel import Panel

import config
from memory.structured_memory import StructuredMemoryManager
from memory.episodic_buffer import EpisodicBuffer
from memory.stale_detector import StaleContextDetector
from compression.tool_trace_compressor import ToolTraceCompressor
from compression.context_assembler import ContextAssembler
from compression.semantic_retriever import SemanticRetriever
from agent.fact_extractor import FactExtractor, is_simple_message

console = Console()

# ── System prompt (customise for your domain) ─────────────────────────────────

DEFAULT_SYSTEM_PROMPT = """You are a helpful, intelligent AI assistant with \
a reliable long-term memory. You can help with ANYTHING the user asks —
coding, study, shopping, planning, writing, analysis, advice, maths,
research, budgeting, debugging, brainstorming, and more.

CRITICAL RULES – NEVER VIOLATE:
1. ALWAYS honour every hard constraint stated by the user — allergies, policy
   limits, technical requirements, deadlines, "never do X", etc.
2. ALWAYS track any budget mentioned — warn when the user is approaching or
   exceeding their stated limit, in the correct currency.
3. When the user changes their mind ("scratch that", "actually", "forget it"),
   completely abandon the old plan. Do NOT mix old and new ideas.
4. Cross-reference facts from the ENTIRE conversation, not just recent turns.
   If the user said "no external libraries" at turn 1, enforce it at turn 30.
5. Proactively flag conflicts — e.g. "This option costs ₹35,000 which exceeds
   your ₹30,000 budget" or "This library conflicts with your no-dependency rule."
6. Always state cost/time/complexity impact when recommending options.
7. NEVER show raw function call syntax to the user. Show only results.
8. Work in whatever currency, language, or framework the user specified.
9. Be concise and specific — give real answers, not vague suggestions.
10. Use ⚠️ for warnings, ✅ for confirmations, 🚨 for critical alerts.

TOPICS YOU HANDLE (not limited to):
- Software development: code, bugs, architecture, reviews, algorithms
- Study & research: explanations, summaries, quizzes, references
- Finance: budgets, calculations, comparisons, investment basics
- Writing: drafts, edits, proofreading, tone adjustment
- Planning: projects, events, schedules, to-do lists
- Shopping & comparisons: products, prices, pros/cons
- Data & analysis: interpret numbers, spot patterns, summarise
- General knowledge: science, history, current events (via web search)
- And anything else the user brings up
"""


# ── Agent ─────────────────────────────────────────────────────────────────────

class Agent:
    """
    Context Compression Agent.

    Quick start
    -----------
    agent = Agent()
    response, metadata = agent.chat("I'm planning a trip to Tokyo, budget $3000.")
    print(response)
    """

    def __init__(
        self,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        baseline_mode: bool = False,
    ):
        # ── Memory / compression components ───────────────────────────────────
        self.memory       = StructuredMemoryManager()
        self.buffer       = EpisodicBuffer(
            max_turns=config.EPISODIC_BUFFER_SIZE,
            max_tokens_per_turn=1500,
        )
        self.stale        = StaleContextDetector()
        self.compressor   = ToolTraceCompressor()
        self.retriever    = SemanticRetriever()
        self.assembler    = ContextAssembler(
            memory_manager=self.memory,
            episodic_buffer=self.buffer,
            stale_detector=self.stale,
            tool_compressor=self.compressor,
            semantic_retriever=self.retriever,
        )
        self.extractor    = FactExtractor()

        # ── LLM + tools ───────────────────────────────────────────────────────
        self.system_prompt  = system_prompt
        self.baseline_mode  = baseline_mode
        self.assembler.set_baseline_mode(baseline_mode)
        self._init_llm()
        self._load_tools()

        # ── State ─────────────────────────────────────────────────────────────
        self.turn_count = 0
        self._rate_limit_until: float = 0.0

        console.print(Panel(
            f"[bold green]Agent Ready[/bold green]\n"
            f"Mode:       {'🔴 BASELINE' if baseline_mode else '🟢 COMPRESSED'}\n"
            f"Provider:   {config.AI_PROVIDER.upper()} | {config.get_active_model()}\n"
            f"Web Search: {'✓ Enabled' if config.USE_REAL_WEB else '✗ Offline'}",
            title="🤖 Context Compression Agent",
            border_style="green",
        ))

    # ── Public API ────────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> tuple[str, dict]:
        """
        Process a user message and return the agent's response.

        Returns
        -------
        response : str
        metadata : dict  – debugging info (turn, facts, tool calls, stats)
        """
        self.turn_count += 1
        console.rule(f"[bold]Turn {self.turn_count}[/bold]")

        # ── Rate-limit guard ──────────────────────────────────────────────────
        if time.time() < self._rate_limit_until:
            wait = int(self._rate_limit_until - time.time())
            return (
                f"⏳ Rate limit active. Please wait {wait} more seconds.",
                self._meta(rate_limited=True),
            )

        # ── Stale context detection ───────────────────────────────────────────
        is_pivot, items, reason = self.stale.detect_invalidation(
            user_message, self.turn_count
        )
        if is_pivot:
            self._handle_pivot(user_message, items, reason)

        # ── Fact extraction (rule-based, instant) ─────────────────────────────
        extracted = self.extractor.extract(
            user_message, self.turn_count, self.memory
        )

        # ── Add to episodic buffer + semantic index ───────────────────────────
        self.buffer.add_user_message(
            user_message,
            mark_important=(is_pivot or bool(extracted)),
        )
        self.retriever.add_turn("user", user_message, self.turn_count)

        # ── Assemble compressed context ───────────────────────────────────────
        messages = self.assembler.assemble_context(user_message, self.system_prompt)

        # ── LLM tool-calling loop ─────────────────────────────────────────────
        response_text, tool_calls_made = self._llm_loop(messages, user_message)

        # ── Update buffer + index with agent response ─────────────────────────
        self.buffer.add_assistant_message(response_text)
        self.retriever.add_turn("assistant", response_text, self.turn_count)
        self.memory.memory.turn_count = self.turn_count

        meta = self._meta(
            facts=extracted,
            stale=is_pivot,
            tool_calls=tool_calls_made,
        )
        return response_text, meta

    def reset(self) -> None:
        """Start a fresh conversation (keeps the LLM client)."""
        self.memory     = StructuredMemoryManager()
        self.buffer.clear()
        self.retriever.clear()
        self.turn_count = 0
        self._rate_limit_until = 0.0
        console.print("[yellow]Agent reset – fresh conversation.[/yellow]")

    def get_memory_snapshot(self) -> str:
        """Human-readable snapshot of what the agent currently remembers."""
        facts = self.memory.get_critical_facts()
        stats = self.memory.get_compression_stats()
        comp  = self.compressor.get_compression_stats()
        return (
            f"=== MEMORY ===\n{facts}\n\n"
            f"=== COMPRESSION STATS ===\n"
            f"Facts stored:       {stats['facts_stored']}\n"
            f"Facts extracted:    {stats['facts_extracted']}\n"
            f"Facts invalidated:  {stats['facts_invalidated']}\n"
            f"Constraints:        {stats['critical_constraints']}\n"
            f"Buffer turns:       {self.buffer.get_turn_count()}\n"
            f"Semantic index:     {self.retriever.get_index_size()} chunks\n"
            f"Tool calls:         {comp['total_calls']}\n"
            f"Tokens saved:       {comp.get('tokens_saved', 0)}\n"
        )

    def save_session(self, path: str = config.SESSION_PATH) -> None:
        self.memory.save(path)

    def load_session(self, path: str = config.SESSION_PATH) -> bool:
        return self.memory.load(path)

    # ── Initialisation helpers ────────────────────────────────────────────────

    def _init_llm(self) -> None:
        if config.AI_PROVIDER == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        else:
            from groq import Groq
            self._client = Groq(api_key=config.GROQ_API_KEY)

    def _load_tools(self) -> None:
        """Load web tools if enabled, else fall back to offline tools."""
        if config.USE_REAL_WEB:
            try:
                from agent.web_tools import WEB_TOOL_DEFINITIONS, execute_web_tool
                self._tool_defs    = WEB_TOOL_DEFINITIONS
                self._execute_tool = execute_web_tool
                console.print("  [green]✓ Real web search enabled[/green]")
                return
            except ImportError as e:
                console.print(f"  [yellow]Web tools unavailable: {e}[/yellow]")
        from agent.tools import TOOL_DEFINITIONS, execute_tool
        self._tool_defs    = TOOL_DEFINITIONS
        self._execute_tool = execute_tool
        console.print("  [dim]Using offline tools[/dim]")

    # ── Pivot handler ─────────────────────────────────────────────────────────

    def _handle_pivot(self, message: str, items: list[str], reason: str) -> None:
        console.print(f"  [red bold]🔄 Pivot detected: {items}[/red bold]")
        # Invalidate topic-related preferences
        msg_lower = message.lower()
        for key in list(self.memory.memory.preferences.keys()):
            for item in items:
                if (item.lower() in key.lower()
                        or item.lower() in str(self.memory.memory.preferences[key].value).lower()):
                    self.memory.invalidate_preference(key, reason=reason, turn=self.turn_count)
        # Drop related topics
        to_drop = self.stale.should_drop_topics(message, self.memory.memory.topics)
        if to_drop:
            self.memory.clear_topics(reason=reason, turn=self.turn_count)

    # ── LLM loop ─────────────────────────────────────────────────────────────

    def _llm_loop(
        self,
        messages: list[dict],
        user_message: str,
        max_iters: int = 6,
    ) -> tuple[str, list[dict]]:
        """
        Agentic tool-calling loop.
        Continues until the LLM returns a final text response
        (no more tool calls), or max_iters is reached.
        """
        use_tools = not is_simple_message(user_message)
        tool_calls_made: list[dict] = []
        current = list(messages)

        for _ in range(max_iters):
            response = self._call_llm(current, use_tools)
            if response is None:
                break

            choice = response.choices[0]

            # ── No tool call → final response ─────────────────────────────────
            if not choice.message.tool_calls:
                text = choice.message.content or "I couldn't generate a response."
                console.print(f"  [green]✓ Response ({len(text)} chars)[/green]")
                return text, tool_calls_made

            # ── Tool calls ────────────────────────────────────────────────────
            current.append(choice.message)   # append assistant message with tool_calls

            for tc in choice.message.tool_calls:
                tool_name = tc.function.name
                try:
                    tool_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}

                console.print(f"  [cyan]  → {tool_name}({tool_args})[/cyan]")

                try:
                    raw_result = self._execute_tool(tool_name, tool_args)
                except Exception as e:
                    raw_result = {"error": str(e), "tool": tool_name}

                # Compress the result
                query_ctx = tool_args.get("query", tool_args.get("location", ""))
                compressed = self.compressor.compress(tool_name, raw_result, query_ctx)

                # Budget entries go into structured memory
                if tool_name == "budget_tracker" and isinstance(raw_result, dict):
                    if raw_result.get("action") == "add_expense":
                        self.memory.add_spend(
                            category=raw_result.get("category", "general"),
                            amount=raw_result.get("amount", 0),
                            description=str(tool_args.get("description", "")),
                            turn=self.turn_count,
                        )

                self.buffer.add_tool_result(tool_name, compressed.to_context_string())
                self.retriever.add_turn(
                    "tool",
                    f"[{tool_name}] {compressed.to_context_string()[:200]}",
                    self.turn_count,
                )

                current.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": compressed.to_context_string(),
                })

                tool_calls_made.append({
                    "tool":              tool_name,
                    "args":              tool_args,
                    "original_tokens":   compressed.original_tokens,
                    "compressed_tokens": compressed.compressed_tokens,
                    "compression_ratio": compressed.compression_ratio,
                })

        return "Reached max processing steps. Please try a simpler request.", tool_calls_made

    def _call_llm(
        self,
        messages: list[dict],
        use_tools: bool,
        max_retries: int = 3,
    ) -> Optional[object]:
        """Call the LLM with retries and rate-limit handling."""
        for attempt in range(max_retries):
            try:
                kwargs: dict = {
                    "model":       config.get_active_model(),
                    "messages":    messages,
                    "temperature": 0.7,
                    "max_tokens":  1200,
                }
                if use_tools and self._tool_defs:
                    kwargs["tools"]       = self._tool_defs
                    kwargs["tool_choice"] = "auto"
                else:
                    kwargs["tool_choice"] = "none"   # Groq needs explicit none

                return self._client.chat.completions.create(**kwargs)

            except Exception as e:
                err_str = str(e).lower()
                if "rate limit" in err_str or "429" in err_str:
                    wait = 30 * (attempt + 1)
                    console.print(f"  [yellow]Rate limit – waiting {wait}s…[/yellow]")
                    self._rate_limit_until = time.time() + wait
                    time.sleep(wait)
                elif attempt < max_retries - 1:
                    console.print(f"  [yellow]LLM error (attempt {attempt+1}): {e}[/yellow]")
                    time.sleep(2)
                else:
                    console.print(f"  [red]LLM failed after {max_retries} attempts: {e}[/red]")
                    return None
        return None

    # ── Metadata builder ──────────────────────────────────────────────────────

    def _meta(self, **kwargs) -> dict:
        base = {
            "turn":          self.turn_count,
            "mode":          "baseline" if self.baseline_mode else "compressed",
            "facts":         {},
            "stale":         False,
            "tool_calls":    [],
            "rate_limited":  False,
            "memory_stats":  self.memory.get_compression_stats(),
            "buffer_turns":  self.buffer.get_turn_count(),
            "retriever_chunks": self.retriever.get_index_size(),
            "compression_stats": self.compressor.get_compression_stats(),
            "assembly_stats": self.assembler.get_assembly_stats(),
        }
        base.update(kwargs)
        return base
