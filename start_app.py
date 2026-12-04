"""Single-terminal launcher for all College Event Planning Assistant processes.

Starts each component in its own OS subprocess so the multi-process architecture
(separate A2A Policy Reviewer server, Backend API, Streamlit UI, and optional n8n)
is preserved while running everything from one terminal.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _stream_output(proc: subprocess.Popen, prefix: str) -> None:
    if proc.stdout is None:
        return
    try:
        for line in iter(proc.stdout.readline, ""):
            if not line:
                break
            print(f"[{prefix}] {line.rstrip()}", flush=True)
    except Exception:
        pass


def _wait_for_http(url: str, label: str, timeout_s: float = 25.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=1.5)
            if r.status_code < 500:
                print(f"[LAUNCHER] {label} is ready at {url}", flush=True)
                return True
        except Exception:
            pass
        time.sleep(0.5)
    print(f"[LAUNCHER] Warning: {label} did not respond at {url} within {timeout_s:.0f}s", flush=True)
    return False


def _find_n8n_command() -> Optional[List[str]]:
    n8n_bin = shutil.which("n8n")
    if n8n_bin:
        return [n8n_bin]
    npx_bin = shutil.which("npx.cmd") or shutil.which("npx")
    if npx_bin:
        return [npx_bin, "-y", "n8n"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all College Event Planning services in one terminal")
    parser.add_argument("--with-n8n", action="store_true", help="Also start local n8n (via n8n or npx n8n)")
    args = parser.parse_args()

    py = sys.executable
    a2a_host = os.getenv("A2A_HOST", "127.0.0.1")
    a2a_port = os.getenv("A2A_PORT", "8765")
    api_host = os.getenv("API_HOST", "127.0.0.1")
    api_port = os.getenv("API_PORT", "8000")
    ui_port = os.getenv("STREAMLIT_PORT", "8501")

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")

    processes: List[tuple[str, subprocess.Popen]] = []

    def spawn(label: str, cmd: List[str]) -> subprocess.Popen:
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        processes.append((label, proc))
        threading.Thread(target=_stream_output, args=(proc, label), daemon=True).start()
        return proc

    def shutdown(*_args) -> None:
        print("\n[LAUNCHER] Shutting down all services...", flush=True)
        for label, proc in reversed(processes):
            if proc.poll() is None:
                print(f"[LAUNCHER] Stopping {label} (pid={proc.pid})...", flush=True)
                proc.terminate()
        deadline = time.time() + 5.0
        for _, proc in processes:
            while proc.poll() is None and time.time() < deadline:
                time.sleep(0.2)
            if proc.poll() is None:
                proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        print("[LAUNCHER] Starting A2A Policy Reviewer (separate process)...", flush=True)
        spawn("A2A", [py, "src/agents/policy_reviewer.py", "--mode", "server", "--host", a2a_host, "--port", a2a_port])
        _wait_for_http(f"http://{a2a_host}:{a2a_port}/.well-known/agent.json", "A2A Policy Reviewer")

        print("[LAUNCHER] Starting Backend API Server...", flush=True)
        spawn("API", [py, "src/api.py"])
        _wait_for_http(f"http://{api_host}:{api_port}/health", "Backend API")

        print("[LAUNCHER] Starting Streamlit Faculty UI...", flush=True)
        spawn(
            "UI",
            [
                py,
                "-m",
                "streamlit",
                "run",
                "src/gui/app.py",
                "--server.port",
                ui_port,
                "--server.headless",
                "true",
            ],
        )

        if args.with_n8n:
            n8n_cmd = _find_n8n_command()
            if n8n_cmd:
                print(f"[LAUNCHER] Starting n8n ({' '.join(n8n_cmd)})...", flush=True)
                spawn("n8n", n8n_cmd)
            else:
                print("[LAUNCHER] Node.js / npx not found; skipping n8n.", flush=True)

        print("\n" + "=" * 68, flush=True)
        print("All services running in 1 terminal! Press Ctrl+C to stop all.", flush=True)
        print(f"  - A2A Policy Reviewer Agent Card : http://{a2a_host}:{a2a_port}/.well-known/agent.json", flush=True)
        print(f"  - Backend API (for n8n)          : http://{api_host}:{api_port}/health", flush=True)
        print(f"  - Streamlit Faculty Approval UI  : http://localhost:{ui_port}", flush=True)
        if args.with_n8n:
            print("  - n8n Workflow Editor            : http://localhost:5678", flush=True)
        print("=" * 68 + "\n", flush=True)

        while True:
            for label, proc in processes:
                code = proc.poll()
                if code is not None:
                    print(f"[LAUNCHER] Process {label} exited with code {code}.", flush=True)
                    shutdown()
            time.sleep(1.0)
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()
