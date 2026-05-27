"""
compression/semantic_retriever.py
===================================
Finds the most relevant past context for the current query using
sentence embeddings (or keyword fallback if the ML library isn't installed).

Why this matters
----------------
After 30 turns the episodic buffer only holds the last 8 turns.
The allergy or budget constraint was mentioned at turn 2.
Without retrieval the LLM would "forget" it.

The retriever indexes every turn as a vector and, on each new turn,
fetches the top-K most semantically similar past chunks.
Those chunks are injected into the compressed context – so the LLM
always "remembers" the relevant facts even from very early in the chat.

Offline fallback
----------------
If `sentence-transformers` is not installed, falls back to simple
TF-IDF-style keyword overlap.  No internet required for either mode.
"""

import numpy as np
from typing import Optional
from rich.console import Console

console = Console()


class SemanticRetriever:
    """
    Maintains a searchable index of conversation chunks.

    Usage
    -----
    retriever = SemanticRetriever()
    retriever.add_turn("user", "I'm allergic to shellfish", turn_number=1)
    retriever.add_turn("assistant", "Noted! I'll avoid all shellfish.", turn_number=1)

    relevant = retriever.retrieve("What restaurants do you recommend?", top_k=3)
    # → ["[Turn 1, user] I'm allergic to shellfish", …]
    """

    _MODEL_NAME = "all-MiniLM-L6-v2"   # 80 MB, fast, CPU-only, offline after first download

    def __init__(self):
        self._model = None
        self._load_model()

        self.chunks: list[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.metadata: list[dict] = []

    # ── Public ────────────────────────────────────────────────────────────────

    def add_turn(self, role: str, content: str, turn_number: int) -> None:
        """Index one conversation turn."""
        if not content or len(content.strip()) < 15:
            return
        # Long turns are split so retrieval is more precise
        sub_chunks = self._split(content) if len(content) > 500 else [content]
        for i, chunk in enumerate(sub_chunks):
            text = f"[Turn {turn_number}, {role}] {chunk}"
            self._add_chunk(text, {"turn": turn_number, "role": role, "sub": i})

    def retrieve(
        self, query: str, top_k: int = 3, min_score: float = 0.25
    ) -> list[str]:
        """Return up to top_k most relevant past chunks for the query."""
        if not self.chunks:
            return []
        if self._model is not None and self.embeddings is not None:
            return self._semantic_search(query, top_k, min_score)
        return self._keyword_search(query, top_k)

    def get_index_size(self) -> int:
        return len(self.chunks)

    def clear(self) -> None:
        self.chunks = []
        self.embeddings = None
        self.metadata = []

    # ── Internal ──────────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._MODEL_NAME)
            console.print("  [green]✓ Semantic retriever ready (sentence-transformers)[/green]")
        except ImportError:
            console.print(
                "  [yellow]sentence-transformers not installed – using keyword retrieval.[/yellow]\n"
                "  [dim]Install with: pip install sentence-transformers[/dim]"
            )
            self._model = None
        except Exception as e:
            console.print(f"  [yellow]Semantic model error: {e} – using keyword retrieval.[/yellow]")
            self._model = None

    def _add_chunk(self, text: str, meta: dict) -> None:
        self.chunks.append(text)
        self.metadata.append(meta)
        if self._model:
            try:
                vec = self._model.encode([text], show_progress_bar=False)
                self.embeddings = vec if self.embeddings is None else np.vstack([self.embeddings, vec])
            except Exception as e:
                console.print(f"  [dim]Embed error: {e}[/dim]")

    def _semantic_search(
        self, query: str, top_k: int, min_score: float
    ) -> list[str]:
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            q_vec = self._model.encode([query], show_progress_bar=False)
            scores = cosine_similarity(q_vec, self.embeddings)[0]

            results: list[str] = []
            seen_turns: set[int] = set()
            for idx in np.argsort(scores)[::-1]:
                if scores[idx] < min_score:
                    break
                turn = self.metadata[idx].get("turn", -1)
                if turn in seen_turns:
                    continue
                seen_turns.add(turn)
                results.append(self.chunks[idx])
                if len(results) >= top_k:
                    break
            return results
        except Exception as e:
            console.print(f"  [dim]Semantic search error: {e}[/dim]")
            return self._keyword_search(query, top_k)

    def _keyword_search(self, query: str, top_k: int) -> list[str]:
        query_words = set(query.lower().split())
        scored: list[tuple[int, int]] = []
        for i, chunk in enumerate(self.chunks):
            overlap = len(query_words & set(chunk.lower().split()))
            if overlap:
                scored.append((overlap, i))
        scored.sort(reverse=True)
        return [self.chunks[i] for _, i in scored[:top_k]]

    @staticmethod
    def _split(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
        words = text.split()
        chunks: list[str] = []
        for start in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[start: start + chunk_size])
            if chunk:
                chunks.append(chunk)
        return chunks
