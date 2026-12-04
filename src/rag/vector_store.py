"""Vector store and document loader for College Event Planning RAG."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import httpx
import numpy as np
import pdfplumber
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DOCS_DIR = BASE_DIR / "samples"
VECTOR_DIM = 384


@dataclass
class DocumentChunk:
    """Single retrievable passage with source, page, and section metadata."""

    content: str
    source: str
    page: str
    section: str
    doc_type: str

    def citation(self) -> str:
        return f"[{self.source} | {self.page} | {self.section}]"


def _detect_section(text: str, default_section: str = "General") -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^Section\s+\d+", stripped, re.IGNORECASE):
            return stripped
    return default_section


def load_documents(docs_dir: Path = DOCS_DIR) -> List[DocumentChunk]:
    """Load PDF pages (via pdfplumber) and CSV rows into DocumentChunk objects."""
    chunks: List[DocumentChunk] = []

    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        with pdfplumber.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                raw_text = (page.extract_text() or "").strip()
                if not raw_text:
                    continue
                # Split by "Section N:" markers when a single page has multiple sections
                lines = raw_text.splitlines()
                current_section = _detect_section(raw_text, f"Page {page_idx}")
                current_lines: List[str] = []

                for line in lines:
                    stripped = line.strip()
                    if re.match(r"^Section\s+\d+", stripped, re.IGNORECASE) and current_lines:
                        text_block = "\n".join(current_lines).strip()
                        if text_block:
                            chunks.extend(
                                _split_chunk(
                                    text_block,
                                    source=pdf_path.name,
                                    page=f"Page {page_idx}",
                                    section=current_section,
                                    doc_type="pdf",
                                )
                            )
                        current_section = stripped
                        current_lines = [stripped]
                    else:
                        if re.match(r"^Section\s+\d+", stripped, re.IGNORECASE):
                            current_section = stripped
                        current_lines.append(line)

                if current_lines:
                    text_block = "\n".join(current_lines).strip()
                    if text_block:
                        chunks.extend(
                            _split_chunk(
                                text_block,
                                source=pdf_path.name,
                                page=f"Page {page_idx}",
                                section=current_section,
                                doc_type="pdf",
                            )
                        )

    csv_path = docs_dir / "cost_catalogue.csv"
    if csv_path.exists():
        with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader, start=1):
                item = row.get("item", "").strip()
                category = row.get("category", "Catalogue").strip()
                unit = row.get("unit", "per_unit").strip()
                price = row.get("unit_price", "0").strip()
                notes = row.get("notes", "").strip()
                content = (
                    f"Catalogue Item: {item} | Category: {category} | "
                    f"Unit: {unit} | Unit Price: USD {price} | Notes: {notes}"
                )
                chunks.append(
                    DocumentChunk(
                        content=content,
                        source=csv_path.name,
                        page=f"Row {row_idx}",
                        section=f"Category: {category} ({item})",
                        doc_type="csv",
                    )
                )

    return chunks


def _split_chunk(
    text: str,
    source: str,
    page: str,
    section: str,
    doc_type: str,
    max_chars: int = 750,
    overlap: int = 100,
) -> List[DocumentChunk]:
    if len(text) <= max_chars:
        return [
            DocumentChunk(
                content=text,
                source=source,
                page=page,
                section=section,
                doc_type=doc_type,
            )
        ]

    parts: List[DocumentChunk] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        snippet = text[start:end].strip()
        if snippet:
            parts.append(
                DocumentChunk(
                    content=snippet,
                    source=source,
                    page=page,
                    section=section,
                    doc_type=doc_type,
                )
            )
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return parts


def _local_embed(texts: List[str], dim: int = VECTOR_DIM) -> np.ndarray:
    """Deterministic local dense embedding combining word unigrams/bigrams and char trigrams."""
    vectors = np.zeros((len(texts), dim), dtype="float32")
    for row_idx, text in enumerate(texts):
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        features: List[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.5))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c:{tok[i:i+3]}", 0.5))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.2))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % dim
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            vectors[row_idx, idx] += sign * weight

        norm = float(np.linalg.norm(vectors[row_idx]))
        if norm > 0:
            vectors[row_idx] /= norm
    return vectors


def _ollama_embed(texts: List[str]) -> Optional[np.ndarray]:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_EMBED_MODEL", os.getenv("OLLAMA_MODEL", "nomic-embed-text"))
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.post(f"{host}/api/embed", json={"model": model, "input": texts})
            if resp.status_code == 200:
                embs = resp.json().get("embeddings")
                if embs and len(embs) == len(texts):
                    arr = np.array(embs, dtype="float32")
                    norms = np.linalg.norm(arr, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    return arr / norms
    except Exception:
        return None
    return None


def embed_texts(texts: List[str]) -> tuple[np.ndarray, str]:
    """Embed texts using configured provider, with local FAISS-compatible fallback."""
    provider = os.getenv("EMBEDDING_PROVIDER", "local").lower()
    if provider == "ollama":
        arr = _ollama_embed(texts)
        if arr is not None:
            return arr, "ollama"
    elif provider == "auto":
        arr = _ollama_embed(texts)
        if arr is not None:
            return arr, "ollama"
    return _local_embed(texts), "local"


class LocalFAISSStore:
    """FAISS IndexFlatIP store paired with DocumentChunk metadata."""

    def __init__(self, chunks: List[DocumentChunk], embeddings: np.ndarray, backend: str):
        self.chunks = chunks
        self.backend = backend
        self.dim = embeddings.shape[1] if len(chunks) > 0 else VECTOR_DIM
        self.index = faiss.IndexFlatIP(self.dim)
        if len(chunks) > 0:
            self.index.add(embeddings)

    def similarity_search(self, query: str, k: int = 5) -> List[tuple[DocumentChunk, float]]:
        if not self.chunks:
            return []
        if self.backend == "ollama":
            q_vec = _ollama_embed([query])
            if q_vec is None or q_vec.shape[1] != self.dim:
                q_vec = _local_embed([query], dim=self.dim)
        else:
            q_vec = _local_embed([query], dim=self.dim)

        top_k = min(max(k * 2, k), len(self.chunks))
        scores, indices = self.index.search(q_vec, top_k)

        query_terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
        rescored: List[tuple[DocumentChunk, float]] = []
        for idx, sim in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            chunk_terms = set(re.findall(r"[a-z0-9_]+", chunk.content.lower()))
            overlap = len(query_terms & chunk_terms) / max(1, len(query_terms))
            combined = float(sim) + 0.35 * overlap
            rescored.append((chunk, round(combined, 4)))

        rescored.sort(key=lambda pair: pair[1], reverse=True)
        return rescored[:k]


_vector_store: Optional[LocalFAISSStore] = None


def build_vector_store(docs_dir: Path = DOCS_DIR) -> LocalFAISSStore:
    chunks = load_documents(docs_dir=docs_dir)
    embeddings, backend = embed_texts([c.content for c in chunks])
    return LocalFAISSStore(chunks=chunks, embeddings=embeddings, backend=backend)


def get_vector_store(force_rebuild: bool = False) -> LocalFAISSStore:
    global _vector_store
    if _vector_store is None or force_rebuild:
        _vector_store = build_vector_store()
    return _vector_store


def load_cost_catalogue(docs_dir: Path = DOCS_DIR) -> Dict[str, Dict[str, Any]]:
    """Return structured cost catalogue keyed by lowercase item name."""
    catalogue: Dict[str, Dict[str, Any]] = {}
    csv_path = docs_dir / "cost_catalogue.csv"
    if not csv_path.exists():
        return catalogue
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader, start=1):
            item = row.get("item", "").strip()
            if not item:
                continue
            catalogue[item.lower()] = {
                "item": item,
                "category": row.get("category", "Catalogue").strip(),
                "unit": row.get("unit", "per_unit").strip(),
                "unit_price": float(row.get("unit_price", 0)),
                "notes": row.get("notes", "").strip(),
                "citation": f"[{csv_path.name} | Row {row_idx} | Category: {row.get('category', '').strip()} ({item})]",
            }
    return catalogue
