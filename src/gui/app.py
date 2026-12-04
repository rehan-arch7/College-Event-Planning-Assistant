"""Streamlit UI for submitting event requests, inspecting RAG/A2A evidence, and Faculty Approval."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")

from src.llm_config import detect_llm_status  # noqa: E402
from src.notifications.mailer import check_email_configuration  # noqa: E402
from src.rag.vector_store import get_vector_store, load_cost_catalogue  # noqa: E402
from src.workflow.a2a_client import fetch_agent_card  # noqa: E402
from src.workflow.graph import (  # noqa: E402
    DECISIONS_LOG,
    STATE_FILE,
    load_state,
    resume_after_human_decision,
    run_until_human_gate,
)

st.set_page_config(page_title="College Event Planning Assistant", layout="wide")
st.title("College Event Planning Assistant")
st.caption("CrewAI Collaboration • LangGraph Routing • A2A Policy Specialist • FAISS RAG • n8n & Email Verification")

with st.sidebar:
    st.header("System Health")
    llm_info = detect_llm_status()
    st.write(f"**LLM:** `{llm_info['provider']}` (`{llm_info['model']}`)")

    a2a_url = os.getenv("A2A_SERVER_URL", f"http://{os.getenv('A2A_HOST', '127.0.0.1')}:{os.getenv('A2A_PORT', '8765')}")
    try:
        card = fetch_agent_card(a2a_url, timeout=1.5)
        st.success(f"A2A Online: {card.get('name')}")
    except Exception:
        st.error(f"A2A Offline ({a2a_url})")
        st.code("python src/agents/policy_reviewer.py --mode server")

    try:
        vs = get_vector_store()
        st.info(f"RAG Index: {len(vs.chunks)} chunks (`{vs.backend}`)")
    except Exception as exc:
        st.warning(f"RAG error: {exc}")

    st.write(f"**Budget Limit:** USD {os.getenv('PROPOSAL_BUDGET_LIMIT', '5000')}")
    email_ready, email_msg = check_email_configuration()
    if email_ready:
        st.success(f"Email Ready: {os.getenv('EMAIL_TO') or os.getenv('SMTP_USER')}")
    else:
        st.warning(f"Email Setup Needed: {email_msg}")
    n8n_webhook = os.getenv("N8N_WEBHOOK_URL", "").strip()
    if n8n_webhook:
        st.write(f"**n8n Webhook:** `{n8n_webhook}`")

tab_submit, tab_review, tab_logs = st.tabs(
    ["1. Submit Event Request", "2. Faculty Review & Approval", "3. Audit Trail & Evidence"]
)

catalogue = load_cost_catalogue()
catalogue_names = [v["item"] for v in catalogue.values()]

with tab_submit:
    st.subheader("Submit New Event Planning Request")
    with st.form("event_request_form"):
        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Event Title", value="Annual Campus AI Symposium")
            preferred_venue = st.selectbox(
                "Preferred Venue",
                [
                    "Seminar Room B-204",
                    "Student Union Atrium",
                    "Engineering Auditorium (Hall A)",
                    "Main Quad (Outdoor)",
                    "Unlisted Rooftop Terrace",
                ],
                index=0,
            )
            attendees = st.number_input("Expected Attendees", min_value=10, max_value=500, value=150, step=10)
            days_until = st.number_input("Days Until Event", min_value=1, max_value=180, value=25)
        with col2:
            start_hour = st.number_input("Start Hour (24h)", min_value=7, max_value=22, value=17)
            end_hour = st.number_input("End Hour (24h)", min_value=8, max_value=23, value=21)
            requester_email = st.text_input("Test / Faculty Recipient Email (optional)", value=os.getenv("EMAIL_TO", ""))
            special_requests = st.text_input(
                "Special Requests",
                value="Accessible seating and vegetarian catering options.",
            )

        description = st.text_area(
            "Event Description",
            value="Student-led AI technical talks, panel discussion, and networking reception.",
        )

        st.markdown("**Requested Resources (Catalogue & Optional Custom Item)**")
        c1, c2, c3 = st.columns(3)
        with c1:
            projector_qty = st.number_input("Projector", min_value=0, max_value=5, value=1)
            mic_qty = st.number_input("Microphone", min_value=0, max_value=10, value=2)
        with c2:
            sound_qty = st.number_input("SoundSystem", min_value=0, max_value=5, value=1)
            catering_choice = st.selectbox("Catering Option", ["None", "CateringStandard", "CateringFullMeal"], index=2)
        with c3:
            custom_unlisted = st.text_input("Optional Unlisted Item (tests Missing Evidence)", value="")

        submitted = st.form_submit_button("Run Multi-Agent Workflow", type="primary")

    if submitted:
        items = {}
        if projector_qty > 0:
            items["Projector"] = int(projector_qty)
        if mic_qty > 0:
            items["Microphone"] = int(mic_qty)
        if sound_qty > 0:
            items["SoundSystem"] = int(sound_qty)
        if catering_choice != "None":
            items[catering_choice] = int(attendees)
        if custom_unlisted.strip():
            items[custom_unlisted.strip()] = 1

        req_payload = {
            "title": title,
            "description": description,
            "attendees": int(attendees),
            "preferred_venue": preferred_venue,
            "days_until_event": int(days_until),
            "start_hour": int(start_hour),
            "end_hour": int(end_hour),
            "requested_items": items,
            "special_requests": special_requests,
            "requester_email": requester_email.strip(),
        }
        with st.spinner("Running LangGraph + CrewAI + RAG + A2A Policy Reviewer..."):
            try:
                state_obj = run_until_human_gate(event_request=req_payload)
                st.success(f"Workflow completed initial review (`{state_obj.run_id}`). Switch to Tab 2 for Faculty Approval.")
            except Exception as exc:
                st.error(f"Workflow execution failed: {exc}")

with tab_review:
    st.subheader("Faculty Human-in-the-Loop Review")
    if st.button("Refresh State"):
        st.rerun()

    if not STATE_FILE.exists():
        st.info("No active workflow state found yet. Submit a request in Tab 1 or trigger the n8n webhook.")
    else:
        state = load_state()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Run ID", state.run_id)
        m2.metric("Status", state.status.upper())
        m3.metric("Estimated Cost", f"${state.estimated_cost:,.2f}")
        m4.metric("Revisions", state.revision_count)

        if state.escalation_reasons:
            st.warning("**Escalation / Review Reasons:**\n" + "\n".join(f"- {r}" for r in state.escalation_reasons))

        if state.conflict_resolution_log:
            with st.expander("Automated Conflict Resolution Log", expanded=True):
                for entry in state.conflict_resolution_log:
                    st.write(f"- {entry}")

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### Generated Event Proposal")
            st.markdown(state.proposal or "_No proposal generated yet._")
        with col_right:
            st.markdown("### Budget Review")
            st.markdown(state.budget_report or "_No budget report yet._")

            st.markdown("### A2A Policy Reviewer Result")
            policy = state.policy_result or {}
            if policy:
                if policy.get("approved"):
                    st.success("A2A Policy Check: APPROVED")
                else:
                    st.error("A2A Policy Check: ISSUES / CONFLICTS DETECTED")
                    for msg in policy.get("issue_messages", []):
                        st.write(f"- {msg}")
                    for miss in policy.get("missing_evidence", []):
                        st.write(f"- **Missing Evidence:** {miss}")
                st.caption(f"Policy Citations: {policy.get('citations', '')}")
                if state.a2a_exchange:
                    st.json(state.a2a_exchange)

        with st.expander("Retrieved RAG Passages & Source Citations"):
            for idx, chunk in enumerate(state.retrieved_context, start=1):
                st.markdown(f"**{idx}. {chunk.get('citation')}** (score: `{chunk.get('score')}`)")
                st.text(chunk.get("content", ""))

        st.divider()
        if state.human_decision is None and state.status == "awaiting_human":
            notes = st.text_area("Faculty Reviewer Notes", value="", placeholder="Optional approval conditions or rejection reason...")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Approve & Send Email", type="primary", use_container_width=True):
                    with st.spinner("Finalizing approval, sending email, and verifying inbox receipt..."):
                        final_state = resume_after_human_decision(
                            run_id=state.run_id,
                            approved=True,
                            human_notes=notes,
                        )
                        n8n_resume = os.getenv("N8N_RESUME_WEBHOOK_URL", "").strip()
                        if n8n_resume:
                            try:
                                httpx.post(n8n_resume, json=final_state.model_dump(), timeout=5.0)
                            except Exception:
                                pass
                    st.rerun()
            with b2:
                if st.button("Reject Proposal", use_container_width=True):
                    resume_after_human_decision(
                        run_id=state.run_id,
                        approved=False,
                        human_notes=notes or "Rejected by faculty approver.",
                    )
                    st.rerun()
        elif state.human_decision is True:
            st.success(f"Approved by Faculty (`{state.status}`). Notes: {state.human_notes or 'None'}")
            if state.email_status:
                st.markdown("**Email Delivery & Receipt Verification Status:**")
                st.json(state.email_status)
        elif state.human_decision is False:
            st.error(f"Rejected by Faculty (`{state.status}`). Notes: {state.human_notes or 'None'}")
            if state.email_status:
                st.json(state.email_status)
        else:
            st.info(f"Current state: `{state.status}`")

with tab_logs:
    st.subheader("Audit Trail & Evidence Logs")
    if DECISIONS_LOG.exists():
        st.markdown("#### Recorded Decisions (`logs/decisions_log.json`)")
        try:
            st.json(json.loads(DECISIONS_LOG.read_text(encoding="utf-8")))
        except Exception:
            st.text(DECISIONS_LOG.read_text(encoding="utf-8"))
    else:
        st.info("No decisions recorded yet.")

    for log_name in ["a2a_exchange.log", "email_sent.log", "email_verification.log"]:
        log_path = BASE_DIR / "logs" / log_name
        if log_path.exists():
            st.markdown(f"#### `logs/{log_name}`")
            st.code(log_path.read_text(encoding="utf-8"), language="json")
