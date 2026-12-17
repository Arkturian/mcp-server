"""#7080 (Cloud-worker, 35561 M1): postfach_leser beantragen schickt keinen Rumpf.

comm-api lehnt jeden nicht leeren Rumpf beim Antrag mit 422 `rumpf_nicht_erlaubt` ab.
Geprüft am echten Weg: Werkzeug -> call_comm_api_als_aufrufer -> call_comm_api -> _fetch_json -> httpx.
"""
import asyncio
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")


def _lauf(monkeypatch, args):
    import auth
    import server
    gesehen = []

    def _handler(request):
        gesehen.append(request)
        return httpx.Response(200, json={"stand": "offen"})

    echt = httpx.AsyncClient
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echt(transport=httpx.MockTransport(_handler), **kw))
    t = auth._current_jwt.set("ausweis-nur-im-test")
    try:
        asyncio.run(server.comm_mcp.call_tool("postfach_leser", args))
    finally:
        auth._current_jwt.reset(t)
    return gesehen


def test_beantragen_ohne_rumpf(monkeypatch):
    gesehen = _lauf(monkeypatch, {"kennung": "daniel"})
    assert len(gesehen) == 1
    r = gesehen[0]
    assert r.method == "POST" and r.url.path.endswith("/api/v1/postfaecher/daniel/leser")
    assert r.content == b""
    assert r.headers.get("authorization") == "Bearer ausweis-nur-im-test"


def test_andere_post_aufrufe_behalten_json(monkeypatch):
    gesehen = _lauf(monkeypatch, {"kennung": "daniel", "aktion": "liste"})
    assert gesehen[0].method == "GET" and gesehen[0].content == b""
