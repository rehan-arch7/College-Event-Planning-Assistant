"""Tests for HTML email sending and real inbox receipt verification (mocked SMTP + IMAP)."""

import asyncio
import email as stdlib_email
import os
import socket
import sys
import threading
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.notifications.mailer import check_email_configuration, send_email, verify_email_receipt  # noqa: E402


class _InMemoryMailServer:
    """Minimal pure-Python SMTP + IMAP4 test server for deterministic inbox receipt verification."""

    def __init__(self):
        self.messages: list[bytes] = []
        self.smtp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.smtp_sock.bind(("127.0.0.1", 0))
        self.smtp_sock.listen(5)
        self.smtp_port = self.smtp_sock.getsockname()[1]

        self.imap_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.imap_sock.bind(("127.0.0.1", 0))
        self.imap_sock.listen(5)
        self.imap_port = self.imap_sock.getsockname()[1]

        self._stop = threading.Event()
        self.smtp_thread = threading.Thread(target=self._serve_smtp, daemon=True)
        self.imap_thread = threading.Thread(target=self._serve_imap, daemon=True)

    def start(self):
        self.smtp_thread.start()
        self.imap_thread.start()

    def stop(self):
        self._stop.set()
        for s in (self.smtp_sock, self.imap_sock):
            try:
                s.close()
            except Exception:
                pass

    def _serve_smtp(self):
        while not self._stop.is_set():
            try:
                conn, _ = self.smtp_sock.accept()
            except OSError:
                break
            threading.Thread(target=self._handle_smtp_client, args=(conn,), daemon=True).start()

    def _handle_smtp_client(self, conn: socket.socket):
        with conn:
            conn.sendall(b"220 localhost MockSMTP\r\n")
            in_data = False
            buf = bytearray()
            f = conn.makefile("rb")
            while True:
                line = f.readline()
                if not line:
                    break
                if in_data:
                    if line == b".\r\n":
                        self.messages.append(bytes(buf))
                        in_data = False
                        buf.clear()
                        conn.sendall(b"250 OK queued\r\n")
                    else:
                        buf.extend(line)
                    continue
                cmd = line.decode("utf-8", errors="ignore").strip()
                upper = cmd.upper()
                if upper.startswith("EHLO") or upper.startswith("HELO"):
                    conn.sendall(b"250-localhost\r\n250 OK\r\n")
                elif upper.startswith("MAIL FROM") or upper.startswith("RCPT TO"):
                    conn.sendall(b"250 OK\r\n")
                elif upper == "DATA":
                    in_data = True
                    conn.sendall(b"354 End data with <CR><LF>.<CR><LF>\r\n")
                elif upper == "QUIT":
                    conn.sendall(b"221 Bye\r\n")
                    break
                else:
                    conn.sendall(b"250 OK\r\n")

    def _serve_imap(self):
        while not self._stop.is_set():
            try:
                conn, _ = self.imap_sock.accept()
            except OSError:
                break
            threading.Thread(target=self._handle_imap_client, args=(conn,), daemon=True).start()

    def _handle_imap_client(self, conn: socket.socket):
        with conn:
            conn.sendall(b"* OK MockIMAP ready\r\n")
            f = conn.makefile("rb")
            while True:
                line = f.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                parts = text.split(" ", 2)
                tag = parts[0]
                cmd = parts[1].upper() if len(parts) > 1 else ""
                rest = parts[2] if len(parts) > 2 else ""

                if cmd == "CAPABILITY":
                    conn.sendall(b"* CAPABILITY IMAP4rev1\r\n" + f"{tag} OK CAPABILITY completed\r\n".encode())
                elif cmd == "LOGIN":
                    conn.sendall(f"{tag} OK LOGIN completed\r\n".encode())
                elif cmd in ("SELECT", "EXAMINE"):
                    n = len(self.messages)
                    conn.sendall(f"* {n} EXISTS\r\n{tag} OK [READ-ONLY] {cmd} completed\r\n".encode())
                elif cmd == "SEARCH":
                    matches = []
                    for idx, raw in enumerate(self.messages, start=1):
                        parsed = stdlib_email.message_from_bytes(raw)
                        # Match quoted substring in Message-ID, X-Event-Run-ID, or Subject
                        if '"' in rest:
                            needle = rest.split('"')[1]
                        else:
                            needle = rest.split()[-1]
                        haystack = f"{parsed.get('Message-ID', '')} {parsed.get('X-Event-Run-ID', '')} {parsed.get('Subject', '')}"
                        if needle in haystack:
                            matches.append(str(idx))
                    conn.sendall(f"* SEARCH {' '.join(matches)}\r\n{tag} OK SEARCH completed\r\n".encode())
                elif cmd == "FETCH":
                    seq = int(rest.split()[0])
                    raw = self.messages[seq - 1]
                    header = f"* {seq} FETCH (RFC822 {{{len(raw)}}}\r\n".encode()
                    conn.sendall(header + raw + b")\r\n" + f"{tag} OK FETCH completed\r\n".encode())
                elif cmd == "LOGOUT":
                    conn.sendall(b"* BYE MockIMAP logging out\r\n" + f"{tag} OK LOGOUT completed\r\n".encode())
                    break
                else:
                    conn.sendall(f"{tag} OK\r\n".encode())


class TestEmailAndVerification(unittest.TestCase):
    def test_send_and_verify_receipt_via_imap(self):
        srv = _InMemoryMailServer()
        srv.start()
        old_env = {k: os.environ.get(k) for k in ("SMTP_HOST", "SMTP_PORT", "SMTP_SECURITY", "SMTP_USER", "SMTP_PASS", "EMAIL_TO", "IMAP_HOST", "IMAP_PORT", "IMAP_SSL", "IMAP_USER", "IMAP_PASS", "MAILPIT_API_URL")}
        try:
            os.environ["SMTP_HOST"] = "127.0.0.1"
            os.environ["SMTP_PORT"] = str(srv.smtp_port)
            os.environ["SMTP_SECURITY"] = "plain"
            os.environ["SMTP_USER"] = ""
            os.environ["SMTP_PASS"] = ""
            os.environ["EMAIL_TO"] = "faculty@college.edu"
            os.environ["IMAP_HOST"] = "127.0.0.1"
            os.environ["IMAP_PORT"] = str(srv.imap_port)
            os.environ["IMAP_SSL"] = "false"
            os.environ["IMAP_USER"] = "faculty@college.edu"
            os.environ["IMAP_PASS"] = "test"
            os.environ["MAILPIT_API_URL"] = ""

            sent = send_email(
                subject="[Approved Event Proposal] Test Gala (evt-email01)",
                body_markdown="# Approved\n\nVenue: Hall A [venue_rules.pdf | Page 1 | Section 1]",
                recipient="faculty@college.edu",
                run_id="evt-email01",
            )
            self.assertTrue(sent["sent"])
            self.assertEqual(len(srv.messages), 1)

            verified = verify_email_receipt(
                subject=sent["subject"],
                message_id=sent["message_id"],
                run_id="evt-email01",
                max_attempts=2,
                delay_seconds=0.1,
            )
            self.assertTrue(verified["verified"])
            self.assertEqual(verified["method"], "imap")
            self.assertEqual(verified["message_id"], sent["message_id"])
        finally:
            srv.stop()
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_placeholder_password_detected_clearly(self):
        old_env = {k: os.environ.get(k) for k in ("SMTP_HOST", "SMTP_PORT", "SMTP_SECURITY", "SMTP_USER", "SMTP_PASS")}
        try:
            os.environ["SMTP_HOST"] = "smtp.gmail.com"
            os.environ["SMTP_PORT"] = "587"
            os.environ["SMTP_SECURITY"] = "starttls"
            os.environ["SMTP_USER"] = "syedrehan.aids24@cmrit.ac.in"
            os.environ["SMTP_PASS"] = "your_app_password_here"
            ok, msg = check_email_configuration()
            self.assertFalse(ok)
            self.assertIn("App Password", msg)
            with self.assertRaises(RuntimeError) as ctx:
                send_email("Test", "Body", "syedrehan.aids24@cmrit.ac.in", "run-1")
            self.assertIn("App Password", str(ctx.exception))
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
