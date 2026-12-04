"""A2A (Agent2Agent) HTTP + JSON-RPC 2.0 client for the remote Policy Reviewer agent."""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, Optional

import httpx

DEFAULT_A2A_URL = os.getenv("A2A_SERVER_URL", f"http://{os.getenv('A2A_HOST', '127.0.0.1')}:{os.getenv('A2A_PORT', '8765')}")


def fetch_agent_card(server_url: Optional[str] = None, timeout: float = 5.0) -> Dict[str, Any]:
    """Discover the remote Policy Reviewer agent via /.well-known/agent.json."""
    base_url = (server_url or os.getenv("A2A_SERVER_URL") or DEFAULT_A2A_URL).rstrip("/")
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(f"{base_url}/.well-known/agent.json")
        resp.raise_for_status()
        return resp.json()


def check_policy(
    proposal: str,
    event_request: Optional[Dict[str, Any]] = None,
    selected_venue: Optional[str] = None,
    requested_items: Optional[Dict[str, int]] = None,
    server_url: Optional[str] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Send proposal & structured metadata to the Policy Reviewer over A2A JSON-RPC 2.0."""
    base_url = (server_url or os.getenv("A2A_SERVER_URL") or DEFAULT_A2A_URL).rstrip("/")
    rpc_id = f"rpc-{uuid.uuid4().hex[:10]}"
    msg_id = f"msg-{uuid.uuid4().hex[:10]}"

    try:
        agent_card = fetch_agent_card(base_url, timeout=3.0)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot reach A2A Policy Reviewer server at {base_url}. "
            f"Start it with `python src/agents/policy_reviewer.py --mode server`. ({exc})"
        ) from exc

    rpc_payload = {
        "jsonrpc": "2.0",
        "id": rpc_id,
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "kind": "message",
                "messageId": msg_id,
                "parts": [
                    {"kind": "text", "text": proposal},
                    {
                        "kind": "data",
                        "data": {
                            "proposal": proposal,
                            "event_request": event_request or {},
                            "selected_venue": selected_venue or "",
                            "requested_items": requested_items or {},
                        },
                    },
                ],
            }
        },
    }

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{base_url}/", json=rpc_payload)
        resp.raise_for_status()
        rpc_resp = resp.json()

    if "error" in rpc_resp:
        raise RuntimeError(f"A2A RPC error: {rpc_resp['error']}")

    task = rpc_resp.get("result") or {}
    verdict: Dict[str, Any] = {}
    for artifact in task.get("artifacts", []):
        for part in artifact.get("parts", []):
            if part.get("kind") == "data" and isinstance(part.get("data"), dict):
                verdict = part["data"]
                break

    verdict["a2a_task_id"] = task.get("id")
    verdict["a2a_context_id"] = task.get("contextId")
    verdict["a2a_status"] = (task.get("status") or {}).get("state")
    verdict["a2a_agent_name"] = agent_card.get("name", "College Event Policy Reviewer")
    verdict["a2a_agent_card_url"] = f"{base_url}/.well-known/agent.json"
    verdict["a2a_rpc_id"] = rpc_id
    return verdict
