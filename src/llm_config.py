"""Centralized LLM configuration supporting Ollama, OpenAI-compatible APIs, and offline fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


def detect_llm_status() -> dict[str, Any]:
    """Inspect configured LLM provider and availability without exposing secrets."""
    provider = os.getenv("LLM_PROVIDER", "auto").lower()
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama2:7b")
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_base = os.getenv("OPENAI_BASE_URL", "").strip()

    if provider == "openai" or (provider == "auto" and openai_key and not openai_key.startswith("your_")):
        return {
            "provider": "openai",
            "model": openai_model,
            "base_url": openai_base or "https://api.openai.com/v1",
            "available": bool(openai_key and not openai_key.startswith("your_")),
        }

    ollama_reachable = False
    if provider in ("ollama", "auto"):
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.get(f"{ollama_host}/api/tags")
                ollama_reachable = r.status_code == 200
        except Exception:
            ollama_reachable = False

    if provider == "ollama" or (provider == "auto" and ollama_reachable):
        return {
            "provider": "ollama",
            "model": ollama_model,
            "base_url": ollama_host,
            "available": ollama_reachable,
        }

    return {
        "provider": "deterministic-rag",
        "model": "rag-grounded-template",
        "base_url": "local",
        "available": True,
    }


def get_crewai_llm() -> Optional[Any]:
    """Return a configured CrewAI LLM object if a live LLM backend is available."""
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    status = detect_llm_status()
    if not status["available"] or status["provider"] == "deterministic-rag":
        return None

    from crewai import LLM

    if status["provider"] == "openai":
        kwargs: dict[str, Any] = {
            "model": status["model"],
            "api_key": os.getenv("OPENAI_API_KEY"),
            "temperature": 0.2,
        }
        if os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
        return LLM(**kwargs)

    if status["provider"] == "ollama":
        raw_model = status["model"].removeprefix("ollama/").removeprefix("openai/")
        return LLM(
            model=f"openai/{raw_model}",
            base_url=f"{status['base_url']}/v1",
            api_key="ollama",
            temperature=0.2,
            timeout=30,
        )
    return None
