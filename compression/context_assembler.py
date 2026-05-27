"""
compression/context_assembler.py
==================================
Assembles the final context window sent to the LLM on every turn.
This is the centrepiece of the compression system.

What gets assembled (in priority order)
────────────────────────────────────────
 1. SYSTEM PROMPT          ~500 tok  – agent persona + hard rules
 2. CRITICAL FACTS BLOCK   ~400 tok  – structured memory (always injected)
 3. BUDGET STATUS           ~150 tok  – live budget (if set)
 4. SEMANTIC RETRIEVAL      ~500 tok  – most relevant past turns
 5. RECENT TURNS           ~2000 tok  – episodic buffer (last 8 turns)
 ─────────────────────────────────────
   TOTAL TARGET            ~3550 tok  (well within 6000 token limit)

Baseline mode (for A/B testing)
────────────────────────────────
 Dumps the entire raw history uncompressed.
 Used to demonstrate how quality degrades without CCM.
"""

import tiktoken
from rich.console import Console

import config
from memory.structured_memory import StructuredMemoryManager
from memory.episodic_buffer import EpisodicBuffer
from memory.stale_detector import StaleContextDetector
from compression.tool_trace_compressor import ToolTraceCompressor
from compression.semantic_retriever import SemanticRetriever

console = Console()


class ContextAssembler:
    """
    Orchestrates all compression components into one coherent context window.
    """

    # Token budgets per section (approximate)
    _BUDGETS = {
        "system":    600,
        "facts":     500,
        "budget":    200,
        "retrieved": 600,
        "recent":   2500,
    }

    def __init__(
        self,
        memory_manager: StructuredMemoryManager,
        episodic_buffer: EpisodicBuffer,
        stale_detector:  StaleContextDetector,
        tool_compressor: ToolTraceCompressor,
        semantic_retriever: SemanticRetriever,
    ):
        self._memory    = memory_manager
        self._buffer    = episodic_buffer
        self._stale     = stale_detector
        self._compressor = tool_compressor
        self._retriever  = semantic_retriever

        self._baseline_mode = False
        self._assembly_log: list[dict] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def set_baseline_mode(self, enabled: bool) -> None:
        self._baseline_mode = enabled
        label = "BASELINE (no compression)" if enabled else "COMPRESSED"
        console.print(f"  [bold]Context Mode: {label}[/bold]")

    def assemble_context(self, current_query: str, system_prompt: str) -> list[dict]:
        """
        Build the complete message list for the LLM API call.
        Returns a list of {"role": …, "content": …} dicts.
        """
        if self._baseline_mode:
            return self._baseline(system_prompt)
        return self._compressed(current_query, system_prompt)

    def get_assembly_stats(self) -> dict:
        if not self._assembly_log:
            return {}
        totals = [a["total_tokens"] for a in self._assembly_log]
        return {
            "total_assemblies": len(self._assembly_log),
            "avg_tokens":       round(sum(totals) / len(totals)),
            "max_tokens":       max(totals),
            "min_tokens":       min(totals),
            "token_limit":      config.MAX_CONTEXT_TOKENS,
            "avg_utilization":  f"{round(sum(totals)/len(totals)/config.MAX_CONTEXT_TOKENS*100, 1)}%",
        }

    # ── Compressed assembly ───────────────────────────────────────────────────

    def _compressed(self, query: str, system_prompt: str) -> list[dict]:
        """
        Build the smart compressed context.

        The system message is enriched with injected memory blocks.
        Recent turns are sent as actual message dicts (not baked into system).
        This keeps the separation of concerns the API expects.
        """
        token_usage: dict[str, int] = {}

        # ── 1. System prompt ──────────────────────────────────────────────────
        system_body = system_prompt
        token_usage["system"] = self._tok(system_body)

        # ── 2. Critical facts ─────────────────────────────────────────────────
        facts = self._memory.get_critical_facts()
        facts_block = ""
        if facts and facts != "No facts captured yet.":
            facts_block = (
                "\n\n╔══════════════════════════════════════╗"
                "\n║   PERSISTENT MEMORY – ALWAYS FOLLOW  ║"
                "\n╚══════════════════════════════════════╝\n"
                + facts +
                "\n════════════════════════════════════════"
            )
            token_usage["facts"] = self._tok(facts_block)

        # ── 3. Budget status ──────────────────────────────────────────────────
        budget_block = ""
        if self._memory.memory.total_budget is not None:
            budget_block = (
                "\n\n[LIVE BUDGET]\n"
                + self._memory.get_budget_summary()
            )
            token_usage["budget"] = self._tok(budget_block)

        # ── 4. Semantically retrieved history ─────────────────────────────────
        retrieved_block = ""
        retrieved_chunks = self._retriever.retrieve(query, top_k=config.SEMANTIC_TOP_K)
        if retrieved_chunks:
            retrieved_block = (
                "\n\n[RELEVANT PAST CONTEXT]\n"
                + "\n---\n".join(retrieved_chunks)
            )
            token_usage["retrieved"] = self._tok(retrieved_block)

        # ── 5. Assemble enriched system message ───────────────────────────────
        enriched_system = system_body + facts_block + budget_block + retrieved_block

        # ── 6. Recent turns as messages ───────────────────────────────────────
        messages = [{"role": "system", "content": enriched_system}]
        messages.extend(self._buffer.get_messages_list())

        total_tokens = sum(self._tok(m["content"]) for m in messages)
        token_usage["total"] = total_tokens

        self._assembly_log.append({
            "query": query[:60],
            "total_tokens": total_tokens,
            "sections": token_usage,
        })
        self._print_summary(token_usage, total_tokens)
        return messages

    # ── Baseline assembly (no compression) ────────────────────────────────────

    def _baseline(self, system_prompt: str) -> list[dict]:
        """
        BASELINE: Naive raw-history dump.
        Demonstrates quality degradation without CCM.
        """
        messages = [{"role": "system", "content": system_prompt}]
        for turn in self._buffer.turns:
            if turn.role in ("user", "assistant"):
                messages.append({
                    "role": turn.role,
                    "content": turn.original_content or turn.content,
                })
        total = sum(self._tok(m["content"]) for m in messages)
        console.print(f"  [red]⚠ BASELINE MODE: {total} raw tokens[/red]")
        return messages

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _tok(self, text: str) -> int:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(str(text)))
        except Exception:
            return max(1, len(str(text)) // 4)

    def _print_summary(self, usage: dict, total: int) -> None:
        pct = total / config.MAX_CONTEXT_TOKENS * 100
        color = "green" if pct < 70 else "yellow" if pct < 90 else "red"
        parts = " | ".join(f"{k}:{v}" for k, v in usage.items() if k != "total")
        console.print(
            f"  [dim]Context:[/dim] [{color}]{total}/{config.MAX_CONTEXT_TOKENS} "
            f"({pct:.0f}%)[/{color}]  {parts}"
        )
