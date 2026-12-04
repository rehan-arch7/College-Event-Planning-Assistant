# College Event Planning Assistant (Multi-Agent RAG + LangGraph + CrewAI + A2A + n8n)

A multi-agent **College Event Planning Assistant** built with **CrewAI**, **LangGraph**, the **A2A (Agent2Agent) HTTP/JSON-RPC 2.0 protocol**, **FAISS RAG**, **Streamlit**, and **n8n**. It prepares campus event proposals grounded in official guidelines, venue rules, and a cost catalogue; resolves budget and venue conflicts iteratively; escalates missing evidence or unresolved conflicts to a faculty approver; and verifies real email delivery to a test inbox.

---

## 1. Problem Statement

Organizing a college event requires balancing multiple institutional constraints simultaneously:
- **Event Guidelines** (`samples/event_guidelines.pdf`): mandatory faculty approval, 14–21 day advance notice, \$5,000 budget ceiling, catering rules, evening security staffing, and accessibility requirements.
- **Venue Rules** (`samples/venue_rules.pdf`): room capacities (60 to 350 attendees), noise curfews (70 dB after 22:00; outdoor amplified sound ends at 21:00), fire/pyrotechnic bans, and AV technician requirements.
- **Cost Catalogue** (`samples/cost_catalogue.csv`): verified unit prices for AV gear, furniture, catering, staffing, accessibility kits, venue rentals, and parking permits.

When a request violates venue capacity, exceeds the \$5,000 budget cap, or references items missing from the cost catalogue, the agents must collaborate using **RAG citations** (`[source | Page/Row | Section]`) to resolve conflicts automatically where possible and escalate remaining decisions to a **Faculty Approver** before sending and verifying the final email.

---

## 2. Agent Roles & Architecture

| Agent | Framework / Protocol | Responsibility |
|---|---|---|
| **Event Planner** (`src/agents/event_planner.py`) | **CrewAI Agent + RAG Tool** | Drafts structured event proposals (venue, schedule, equipment, accessibility) grounded in retrieved guidelines/catalogue passages, and revises plans when conflicts are routed back. |
| **Budget Reviewer** (`src/agents/budget_reviewer.py`) | **CrewAI Agent + Catalogue Audit** | Computes itemized costs (`quantity × unit_price`) from `cost_catalogue.csv`, detects budget overages (> \$5,000), and flags unlisted items as missing evidence. |
| **Policy Reviewer** (`src/agents/policy_reviewer.py`) | **Standalone A2A Server (Starlette/Uvicorn)** | Runs in a **separate process** (`http://127.0.0.1:8765`), exposes `/.well-known/agent.json` Agent Card and JSON-RPC 2.0 `message/send`, and validates venue capacity, lead time, noise/security curfews, fire bans, and accessibility rules with RAG citations. |
| **LangGraph Orchestrator** (`src/workflow/graph.py`) | **LangGraph `StateGraph`** | Manages shared `WorkflowState`, conditional routing (`route_after_policy`), conflict-resolution loops (`revise_plan -> event_planner`), faculty human-in-the-loop gating, and approval/rejection finalization. |

### Workflow Diagram

```mermaid
flowchart TD
    A["n8n Webhook: POST /webhook/event-request"] --> B["Backend API: POST /api/events/plan"]
    B --> C["LangGraph: retrieve_context (FAISS RAG)"]
    C --> D["LangGraph: event_planner (CrewAI Agent + RAG)"]
    D --> E["LangGraph: budget_reviewer (CrewAI Agent + cost_catalogue.csv)"]
    E --> F["LangGraph: policy_check (A2A HTTP JSON-RPC Client)"]
    F <-->|"A2A message/send + Agent Card"| G["Separate Process: Policy Reviewer A2A Server :8765"]
    F --> H{"route_after_policy: Resolvable Conflicts & revision < max?"}
    H -->|"Yes (Venue / Budget / Security conflict)"| I["revise_plan (increment revision_count)"]
    I --> D
    H -->|"No / Missing Evidence / Max Revisions"| J["prepare_human_gate (Save state.json & runs/)"]
    J --> K["Streamlit Faculty UI (:8501) / n8n Poll"]
    K --> L{"Faculty Human Decision"}
    L -->|"Approved"| M["n8n Email Send / SMTP Mailer"]
    M --> N["Verify Real Inbox Receipt (IMAP / Mailpit API)"]
    N --> O["Record Verified Decision in logs/decisions_log.json"]
    L -->|"Rejected"| P["Record Rejection (No Approval Email Sent)"]
```

*(Also exported in [docs/workflow_diagram.mmd](docs/workflow_diagram.mmd).)*

---

## 3. Project Structure

```text
Assignment_2/
├─ src/
│  ├─ agents/
│  │  ├─ event_planner.py       # CrewAI Event Planner + RAG + conflict revisions
│  │  ├─ budget_reviewer.py     # CrewAI Budget Reviewer + cost_catalogue.csv audit
│  │  └─ policy_reviewer.py     # Standalone A2A HTTP/JSON-RPC 2.0 Policy Specialist
│  ├─ rag/
│  │  ├─ vector_store.py        # pdfplumber + CSV loader + FAISS IndexFlatIP store
│  │  └─ retriever.py           # Hybrid similarity + keyword retrieval & citations
│  ├─ workflow/
│  │  ├─ langgraph_state.py     # Pydantic WorkflowState schema
│  │  ├─ graph.py               # LangGraph StateGraph routing & decision sub-graph
│  │  └─ a2a_client.py          # A2A Agent Card discovery + JSON-RPC 2.0 client
│  ├─ notifications/
│  │  └─ mailer.py              # Multipart HTML SMTP sender + IMAP/Mailpit receipt verifier
│  ├─ gui/
│  │  └─ app.py                 # Streamlit request submission, approval & audit UI
│  ├─ llm_config.py             # Ollama / OpenAI-compatible / deterministic-RAG config
│  ├─ api.py                    # Starlette HTTP API for n8n & UI integration
│  ├─ run.py                    # CLI runner
│  └─ requirements.txt          # Python dependencies
├─ samples/
│  ├─ event_guidelines.pdf      # 3-page campus event policy document
│  ├─ venue_rules.pdf           # 3-page venue capacities, noise, fire & safety rules
│  └─ cost_catalogue.csv        # 15-item verified unit pricing table
├─ n8n/
│  ├─ workflow.json             # Exported n8n workflow (Webhook -> Plan -> Poll -> Email -> Verify)
│  └─ docker-compose.yml        # n8n + optional local Mailpit test inbox
├─ scripts/
│  ├─ generate_samples.py       # Regenerates multi-page sample PDFs
│  └─ verify_e2e.py             # End-to-end verification script (A2A, conflicts, IMAP verify)
├─ tests/
│  ├─ test_rag.py
│  ├─ test_agents.py
│  ├─ test_a2a.py
│  ├─ test_workflow.py
│  └─ test_email.py
├─ docs/
│  └─ workflow_diagram.mmd
├─ .env.example
├─ .gitignore
└─ README.md
```

---

## 4. Setup & Dependencies

### Prerequisites
- **Python 3.11+** (tested on Python 3.13)
- **Ollama** (e.g., `ollama pull llama3.2`) **or** an **OpenAI-compatible API key**
- **Docker & Docker Compose** (or `npx n8n`) for n8n workflow execution
- **Test Email Account** with SMTP + IMAP enabled (e.g., Gmail with App Password, or local Mailpit via Docker)

### Install Python Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r src/requirements.txt
```

### Configuration (`.env`)
Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
```powershell
copy .env.example .env
```
Key variables in `.env`:
- `LLM_PROVIDER`: `auto`, `ollama`, `openai`, or `deterministic-rag`
- `OLLAMA_HOST`, `OLLAMA_MODEL` (for local LLM) or `OPENAI_API_KEY`, `OPENAI_MODEL` (for API LLM)
- `A2A_HOST`, `A2A_PORT`, `A2A_SERVER_URL` (default `http://127.0.0.1:8765`)
- `SMTP_HOST`, `SMTP_PORT`, `SMTP_SECURITY` (`starttls` / `ssl` / `plain`), `SMTP_USER`, `SMTP_PASS`, `EMAIL_TO`
- `IMAP_HOST`, `IMAP_PORT`, `IMAP_SSL`, `IMAP_USER`, `IMAP_PASS` (used to **verify real inbox receipt**)
- `PROPOSAL_BUDGET_LIMIT` (default `5000`)

---

## 5. Run Instructions

### Quick Start (Recommended — Single Terminal)
Launch the separate **A2A Policy Reviewer** process (`:8765`), **Backend API** (`:8000`), and **Streamlit Faculty UI** (`:8501`) from **1 terminal** while preserving the full multi-process architecture:

```powershell
.\.venv\Scripts\python.exe start_app.py
```

To also start **n8n** (`:5678`) in the same terminal (no Docker required, uses local Node.js/`npx n8n`):
```powershell
.\.venv\Scripts\python.exe start_app.py --with-n8n
```

### Alternative: Start Components in Separate Terminals
1. **A2A Policy Reviewer Specialist Server (`127.0.0.1:8765`)**
   ```powershell
   .\.venv\Scripts\python.exe src/agents/policy_reviewer.py --mode server
   ```
   Verify the A2A Agent Card at `http://127.0.0.1:8765/.well-known/agent.json`.
2. **Backend API Server (`127.0.0.1:8000`)**
   ```powershell
   .\.venv\Scripts\python.exe src/api.py
   ```
3. **Streamlit Faculty Approval UI (`localhost:8501`)**
   ```powershell
   .\.venv\Scripts\streamlit.exe run src/gui/app.py
   ```
4. **n8n (`localhost:5678`)** — run locally with `npx n8n` (default for `n8n/workflow.json` using `127.0.0.1:8000`), or with Docker (`cd n8n; docker compose up -d`, updating `127.0.0.1:8000` to `host.docker.internal:8000` in `n8n/workflow.json`).

### Using n8n + Faculty Approval
1. Open n8n at `http://localhost:5678`.
2. Import `n8n/workflow.json` (**Workflows -> Import from File**).
3. Configure SMTP credentials on the **Email: Send Approved Proposal** node and activate the workflow.
4. Trigger the workflow via webhook:
   ```powershell
   Invoke-RestMethod -Method Post -Uri "http://localhost:5678/webhook/event-request" `
     -ContentType "application/json" `
     -Body '{"title":"AI Symposium","attendees":150,"preferred_venue":"Seminar Room B-204","days_until_event":25,"end_hour":21,"requested_items":{"Projector":1,"Microphone":2,"SoundSystem":1,"CateringFullMeal":150}}'
   ```
5. Review the generated proposal, conflict resolution log, and RAG citations in **Streamlit** (`http://localhost:8501`), then click **Approve & Send Email** or **Reject Proposal**.
6. n8n automatically detects the decision, sends the email if approved, waits 5 seconds, calls `POST /api/email/verify` to confirm real inbox receipt via IMAP/Mailpit, and records the verified result in `logs/decisions_log.json`.

*(CLI-only option without UI/n8n: run `.\.venv\Scripts\python.exe src/run.py` while the A2A server is running.)*

---

## 6. Testing & Verification

Run the automated test suite:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the end-to-end verification demo (exercises RAG citations, live A2A JSON-RPC exchange, venue + budget conflict resolution, missing-evidence escalation, human approval/rejection, and SMTP + IMAP receipt verification):
```powershell
.\.venv\Scripts\python.exe scripts/verify_e2e.py
```
Pass `--real-email` to test against your real SMTP/IMAP inbox configured in `.env`.
