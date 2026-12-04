"""Tests for FAISS RAG loading, retrieval relevance, and citation formatting."""

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.rag.retriever import format_citations, retrieve  # noqa: E402
from src.rag.vector_store import load_cost_catalogue, load_documents  # noqa: E402


class TestRAGPipeline(unittest.TestCase):
    def test_load_documents_all_sources(self):
        chunks = load_documents()
        sources = {c.source for c in chunks}
        self.assertIn("event_guidelines.pdf", sources)
        self.assertIn("venue_rules.pdf", sources)
        self.assertIn("cost_catalogue.csv", sources)
        for chunk in chunks:
            self.assertTrue(chunk.page)
            self.assertTrue(chunk.section)
            self.assertTrue(chunk.content.strip())

    def test_retrieve_venue_capacity_citations(self):
        results = retrieve("Engineering Auditorium Hall A maximum capacity 200", top_k=4)
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertIn("content", r)
            self.assertIn("source", r)
            self.assertIn("page", r)
            self.assertIn("section", r)
            self.assertIn("citation", r)
        combined = "\n".join(r["content"] for r in results)
        self.assertIn("200", combined)
        citations = format_citations(results)
        self.assertIn("Page", citations)

    def test_load_cost_catalogue(self):
        cat = load_cost_catalogue()
        self.assertIn("projector", cat)
        self.assertEqual(cat["projector"]["unit_price"], 150.0)
        self.assertIn("hallarental", cat)
        self.assertEqual(cat["hallarental"]["unit_price"], 600.0)


if __name__ == "__main__":
    unittest.main()
