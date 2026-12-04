"""Retrieval and citation helpers for College Event Planning RAG."""

from __future__ import annotations

from typing import Any, Dict, List

from src.rag.vector_store import get_vector_store


def retrieve(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Return the top-k relevant passages with source, page, section, and score."""
    vector_store = get_vector_store()
    matches = vector_store.similarity_search(query, k=top_k)
    results: List[Dict[str, Any]] = []
    for chunk, score in matches:
        results.append(
            {
                "content": chunk.content,
                "source": chunk.source,
                "page": chunk.page,
                "section": chunk.section,
                "doc_type": chunk.doc_type,
                "score": score,
                "citation": chunk.citation(),
            }
        )
    return results


def format_citations(chunks: List[Dict[str, Any]]) -> str:
    """Create a deduplicated citation string like '[event_guidelines.pdf | Page 1 | Section 1...]'."""
    seen = set()
    citations: List[str] = []
    for ch in chunks:
        cite = ch.get("citation")
        if not cite:
            src = ch.get("source", "doc")
            page = ch.get("page", "?")
            section = ch.get("section", "General")
            cite = f"[{src} | {page} | {section}]"
        if cite not in seen:
            seen.add(cite)
            citations.append(cite)
    return " ".join(citations)
