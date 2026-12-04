"""Email delivery and IMAP/Mailpit receipt verification for approved proposals."""

from __future__ import annotations

import email as stdlib_email
import imaplib
import json
import os
import smtplib
import ssl
import time
import uuid
from datetime import datetime, timezone
from email.header import decode_header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from dotenv import load_dotenv
from markdown_it import MarkdownIt

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
LOGS_DIR = BASE_DIR / "logs"

_md = MarkdownIt("commonmark").enable("table")

_PLACEHOLDERS = {
    "your_app_password_here",
    "your_password",
    "your_test_inbox@gmail.com",
    "your_email@example.com",
    "smtp.example.com",
}


def _is_placeholder(val: str) -> bool:
    return val.strip().lower() in _PLACEHOLDERS


def check_email_configuration() -> tuple[bool, str]:
    """Return (ready, message) indicating whether SMTP credentials are valid non-placeholders."""
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_security = os.getenv("SMTP_SECURITY", "").strip().lower()

    if not smtp_security:
        smtp_security = "ssl" if smtp_port == 465 else ("starttls" if smtp_port == 587 else "plain")

    if not smtp_host or _is_placeholder(smtp_host):
        return False, "SMTP_HOST in .env is missing or still a placeholder."

    if smtp_security in ("ssl", "starttls"):
        if not smtp_user or _is_placeholder(smtp_user):
            return False, "SMTP_USER in .env is missing or still a placeholder."
        if not smtp_pass or _is_placeholder(smtp_pass):
            return (
                False,
                f"SMTP_PASS in .env is still a placeholder for {smtp_user}. "
                "Generate a Google App Password (https://myaccount.google.com/apppasswords) "
                "and set SMTP_PASS and IMAP_PASS in .env.",
            )
    return True, f"Configured ({smtp_host}:{smtp_port}, {smtp_security}, user={smtp_user or 'none'})"


def markdown_to_html(md_text: str) -> str:
    """Render Markdown proposal into clean, email-client-friendly HTML."""
    body_html = _md.render(md_text)
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>"
        "body { font-family: Arial, Helvetica, sans-serif; color: #1f2937; line-height: 1.5; max-width: 780px; margin: 0 auto; padding: 16px; }"
        "h1, h2, h3 { color: #0f172a; }"
        "table { border-collapse: collapse; width: 100%; margin: 12px 0; }"
        "th, td { border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }"
        "th { background-color: #f1f5f9; }"
        "code { background: #f1f5f9; padding: 2px 4px; border-radius: 3px; }"
        "</style></head><body>"
        f"{body_html}"
        "</body></html>"
    )


def _append_log(filename: str, record: Dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOGS_DIR / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _send_via_smtp(
    msg: MIMEMultipart,
    smtp_host: str,
    smtp_port: int,
    smtp_security: str,
    smtp_user: str,
    smtp_pass: str,
) -> tuple[int, str]:
    """Execute SMTP delivery with proper SSL/TLS context and port/security alignment."""
    if smtp_port == 465:
        smtp_security = "ssl"
    elif smtp_port == 587 and smtp_security == "ssl":
        smtp_security = "starttls"

    ctx = ssl.create_default_context()

    try:
        if smtp_security == "ssl":
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20, context=ctx) as server:
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        elif smtp_security == "starttls":
            with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
                server.ehlo()
                server.starttls(context=ctx)
                server.ehlo()
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        return smtp_port, smtp_security
    except smtplib.SMTPServerDisconnected as exc:
        # Retry via SSL on port 465 if STARTTLS on 587 was dropped by network/proxy
        if smtp_security == "starttls" and smtp_port == 587:
            with smtplib.SMTP_SSL(smtp_host, 465, timeout=20, context=ctx) as server:
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.send_message(msg)
            return 465, "ssl"
        raise RuntimeError(
            f"SMTP connection closed unexpectedly ({smtp_host}:{smtp_port}, mode={smtp_security}): {exc}. "
            "Verify network/firewall access and ensure SMTP_PASS is a valid App Password."
        ) from exc


def send_email(
    subject: str,
    body_markdown: str,
    recipient: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a multipart plain+HTML email using SMTP settings from environment variables."""
    ok, cfg_msg = check_email_configuration()
    if not ok:
        raise RuntimeError(cfg_msg)

    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_security = os.getenv("SMTP_SECURITY", "").strip().lower()
    target_to = (recipient or os.getenv("EMAIL_TO") or smtp_user).strip()
    sender_from = (os.getenv("EMAIL_FROM") or smtp_user or "event-planner@college.edu").strip()

    if not smtp_security:
        smtp_security = "ssl" if smtp_port == 465 else ("starttls" if smtp_port == 587 else "plain")

    if not target_to or _is_placeholder(target_to):
        raise RuntimeError("Recipient email (EMAIL_TO or requester_email) must be a valid email address.")

    message_id = f"<event-{run_id or 'run'}-{uuid.uuid4().hex[:10]}@college-events.local>"
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender_from
    msg["To"] = target_to
    msg["Message-ID"] = message_id
    if run_id:
        msg["X-Event-Run-ID"] = run_id

    msg.attach(MIMEText(body_markdown, "plain", "utf-8"))
    msg.attach(MIMEText(markdown_to_html(body_markdown), "html", "utf-8"))

    used_port, used_sec = _send_via_smtp(
        msg=msg,
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        smtp_security=smtp_security,
        smtp_user=smtp_user,
        smtp_pass=smtp_pass,
    )

    sent_at = datetime.now(timezone.utc).isoformat()
    record = {
        "sent": True,
        "timestamp": sent_at,
        "run_id": run_id,
        "subject": subject,
        "recipient": target_to,
        "message_id": message_id,
        "smtp_host": smtp_host,
        "smtp_port": used_port,
        "smtp_security": used_sec,
    }
    _append_log("email_sent.log", record)
    return record


def _decode_hdr(val: Optional[str]) -> str:
    if not val:
        return ""
    parts = decode_header(val)
    decoded = []
    for chunk, enc in parts:
        if isinstance(chunk, bytes):
            decoded.append(chunk.decode(enc or "utf-8", errors="replace"))
        else:
            decoded.append(chunk)
    return "".join(decoded)


def verify_email_receipt(
    subject: str,
    message_id: Optional[str] = None,
    run_id: Optional[str] = None,
    max_attempts: int = 4,
    delay_seconds: float = 2.0,
) -> Dict[str, Any]:
    """Verify actual inbox receipt via Mailpit HTTP API or IMAP polling."""
    mailpit_url = os.getenv("MAILPIT_API_URL", "").strip().rstrip("/")
    if mailpit_url:
        query = run_id or subject
        for attempt in range(1, max_attempts + 1):
            try:
                with httpx.Client(timeout=5.0) as client:
                    resp = client.get(f"{mailpit_url}/api/v1/search", params={"query": query})
                    if resp.status_code == 200:
                        messages = resp.json().get("messages") or []
                        if messages:
                            top = messages[0]
                            result = {
                                "verified": True,
                                "method": "mailpit_api",
                                "attempt": attempt,
                                "id": top.get("ID"),
                                "message_id": top.get("MessageID") or message_id,
                                "subject": top.get("Subject"),
                                "snippet": top.get("Snippet", ""),
                                "verified_at": datetime.now(timezone.utc).isoformat(),
                            }
                            _append_log("email_verification.log", result)
                            return result
            except Exception:
                pass
            if attempt < max_attempts:
                time.sleep(delay_seconds)

    imap_host = os.getenv("IMAP_HOST", "").strip()
    imap_port = int(os.getenv("IMAP_PORT", "993"))
    imap_user = (os.getenv("IMAP_USER") or os.getenv("SMTP_USER") or "").strip()
    imap_pass = (os.getenv("IMAP_PASS") or os.getenv("SMTP_PASS") or "").strip()
    imap_ssl = os.getenv("IMAP_SSL", "true").strip().lower() in ("true", "1", "yes")
    mailbox = os.getenv("IMAP_MAILBOX", "INBOX")

    if not imap_host or not imap_user or not imap_pass or _is_placeholder(imap_pass):
        result = {
            "verified": False,
            "method": "none",
            "reason": "IMAP_HOST / IMAP_USER / IMAP_PASS (or MAILPIT_API_URL) not configured for receipt verification.",
            "verified_at": datetime.now(timezone.utc).isoformat(),
        }
        _append_log("email_verification.log", result)
        return result

    ctx = ssl.create_default_context()
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        conn = None
        try:
            conn = (
                imaplib.IMAP4_SSL(imap_host, imap_port, ssl_context=ctx)
                if imap_ssl
                else imaplib.IMAP4(imap_host, imap_port)
            )
            conn.login(imap_user, imap_pass)
            conn.select(mailbox, readonly=True)

            msg_nums: list[bytes] = []
            if message_id:
                typ, data = conn.search(None, "HEADER", "Message-ID", message_id)
                if typ == "OK" and data and data[0]:
                    msg_nums = data[0].split()
            if not msg_nums and run_id:
                typ, data = conn.search(None, "HEADER", "X-Event-Run-ID", run_id)
                if typ == "OK" and data and data[0]:
                    msg_nums = data[0].split()
            if not msg_nums:
                typ, data = conn.search(None, "SUBJECT", subject)
                if typ == "OK" and data and data[0]:
                    msg_nums = data[0].split()

            if msg_nums:
                latest_id = msg_nums[-1]
                typ, fetched = conn.fetch(latest_id, "(RFC822)")
                if typ == "OK" and fetched and isinstance(fetched[0], tuple):
                    parsed = stdlib_email.message_from_bytes(fetched[0][1])
                    result = {
                        "verified": True,
                        "method": "imap",
                        "attempt": attempt,
                        "mailbox": mailbox,
                        "imap_seq": latest_id.decode("ascii", errors="ignore"),
                        "message_id": parsed.get("Message-ID", ""),
                        "subject": _decode_hdr(parsed.get("Subject")),
                        "from": _decode_hdr(parsed.get("From")),
                        "to": _decode_hdr(parsed.get("To")),
                        "date": parsed.get("Date", ""),
                        "verified_at": datetime.now(timezone.utc).isoformat(),
                    }
                    _append_log("email_verification.log", result)
                    return result
        except Exception as exc:
            last_error = str(exc)
        finally:
            if conn is not None:
                try:
                    conn.logout()
                except Exception:
                    pass
        if attempt < max_attempts:
            time.sleep(delay_seconds)

    result = {
        "verified": False,
        "method": "imap",
        "reason": last_error or f"Message not found in {mailbox} after {max_attempts} attempts.",
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
    _append_log("email_verification.log", result)
    return result
