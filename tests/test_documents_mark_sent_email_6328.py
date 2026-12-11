"""#6328: documents_mark_sent verbucht auch einen Mailversand ueber die Karte „Entwurf pruefen“.

Seit #3983 gehen Belege an Externe per Karte und send_email_from_draft hinaus. Danach
setzt documents_mark_sent den Entwurf mit channel=email und der Comm-ID auf sent.
Ueber den echten Werkzeugaufruf (FastMCP prueft das Schema). Kein Netz."""
import asyncio
import json
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402


@pytest.fixture
def business(monkeypatch):
    gesehen = []

    def handler(request: httpx.Request) -> httpx.Response:
        gesehen.append(request)
        return httpx.Response(200, json={"id": 501, "status": "sent"})

    echt = httpx.AsyncClient

    def _client(*a, **kw):
        kw["transport"] = httpx.MockTransport(handler)
        return echt(*a, **kw)
    monkeypatch.setattr(server.httpx, "AsyncClient", _client)
    monkeypatch.setattr(server, "BUSINESS_API_BASE", "https://business.invalid")
    monkeypatch.setattr(server, "BUSINESS_API_KEYS", {"kunde": "gateway-schluessel"})
    monkeypatch.setattr(auth, "current_caller_home_tenant", lambda: "kunde")
    return gesehen


def test_email_kommt_ueber_den_werkzeugaufruf_an(business):
    asyncio.run(server.business_mcp.call_tool("documents_mark_sent", {
        "doc_id": 501, "channel": "email", "comm_message_id": "00000000-6328-4000-8000-000000000001",
        "sent_at": "2026-12-01T09:30:00Z", "recipient_label": "Empfaenger B"}))
    [r] = business
    assert str(r.url) == "https://business.invalid/api/v1/documents/501/mark-sent"
    assert json.loads(r.content) == {"channel": "email", "comm_message_id": "00000000-6328-4000-8000-000000000001",
                                     "sent_at": "2026-12-01T09:30:00Z", "recipient_label": "Empfaenger B"}


def test_schema_und_beschreibung_kennen_email():
    tools = asyncio.run(server.business_mcp.list_tools())
    [t] = [t for t in tools if t.name == "documents_mark_sent"]
    assert "email" in t.inputSchema["properties"]["channel"]["enum"]
    assert "send_email_from_draft" in t.description
    assert "REQUIRED when channel is whatsapp, telegram or email" in t.description
