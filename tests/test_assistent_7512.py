"""#7512: Schmaler Zugang /assistent/ fuer persoenliche Assistenten (Dot in ChatGPT).

Genau drei Werkzeuge, keines nimmt einen Absendernamen an; sie rufen die drei Routen der cloud-api mit dem Ausweis des
Aufrufers. Am Rand gilt nur das ausdrueckliche Recht mcp:assistent, Platzhalter zaehlen nicht.
"""
import asyncio
import json
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402
from pruef_helfer import claims_fest  # noqa: E402

ECHT = httpx.AsyncClient


def test_genau_drei_werkzeuge_ohne_absender():
    tools = asyncio.run(server.assistent_mcp.list_tools())
    assert {t.name for t in tools} == {"nachrichten_lesen", "nachricht_senden", "agenten_auflisten"}
    for t in tools:
        felder = set((t.inputSchema or {}).get("properties", {}))
        assert not felder & {"from", "from_session", "absender", "session_name", "name"}, (t.name, felder)


def test_nur_mit_ausdruecklichem_recht():
    assert "assistent" in auth.EXPLICIT_ONLY_SERVERS
    assert server.ASSISTENT_PATH == "/assistent"


def test_eingehaengt_aber_nicht_im_katalog_der_agenten(monkeypatch):
    """#7567: GET / ist der Katalog, aus dem jeder Knoten seine Agenten bestueckt; an `assistent` kommt nie ein Agent.

    Mit eigener Liste: In einem Prozess mit der ganzen Suite laedt eine andere Datei `server` mit MCP_SERVERS=comm."""
    from starlette.testclient import TestClient
    monkeypatch.setattr(server, "_ALLE_GEMOUNTETEN", {"cloud", "content", "assistent"})
    assert TestClient(server.app).get("/").json()["servers"] == ["cloud", "content"]


@pytest.fixture
def netz(monkeypatch):
    stand = {"aufrufe": []}

    def h(req):
        stand["aufrufe"].append((req.method, req.url.path, dict(req.url.params),
                                 json.loads(req.content) if req.content else None, req.headers.get("authorization")))
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: ECHT(transport=httpx.MockTransport(h),
                                          **{k: v for k, v in kw.items() if k == "timeout"}))
    return stand


def test_werkzeuge_rufen_genau_ihre_route(netz, monkeypatch):
    monkeypatch.setattr(server, "_caller_auth_headers", lambda: {"Authorization": "Bearer mensch"})
    asyncio.run(server.assistent_nachrichten_lesen(markieren=False))
    asyncio.run(server.assistent_nachricht_senden(an="Cloud", text="Hallo"))
    asyncio.run(server.assistent_agenten_auflisten())
    assert [(m, p) for m, p, *_ in netz["aufrufe"]] == [
        ("GET", "/api/assistent/nachrichten"), ("POST", "/api/assistent/senden"), ("GET", "/api/assistent/agenten")]
    assert netz["aufrufe"][0][2] == {"markieren": "false"}
    assert netz["aufrufe"][1][3] == {"an": "Cloud", "text": "Hallo"}
    assert all(a[4] == "Bearer mensch" for a in netz["aufrufe"])


# ── Rand: die echte Middleware ──────────────────────────────────────────────────────────────────────────────────────

CALL = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "nachrichten_lesen", "arguments": {}}})


def _post(perms, monkeypatch, pfad="/assistent/", aud="dot-client"):
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def ok(request):
        return JSONResponse({"ok": 1})
    app = Starlette(routes=[Route("/{srv}/", ok, methods=["POST"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    monkeypatch.setattr(auth, "_pruefen", claims_fest(lambda token: {
        "type": "oauth_access", "sub": "u-1", "aud": aud, **perms}))
    async def zugang(token):
        return "dot-client"
    monkeypatch.setattr(auth, "_zugang", zugang)
    monkeypatch.setattr(auth, "_ASSISTENT_AUD", ["dot-client"])

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            return await c.post(pfad, content=CALL, headers={
                "Authorization": "Bearer t", "Content-Type": "application/json"})
    return asyncio.run(go()).status_code


@pytest.mark.parametrize("perms", [{"is_superadmin": True}, {"scope": "mcp:cloud"}, {"scope": "mcp:*"},
                                   {"scope": "mcp:cloud mcp:content"}, {}])
def test_platzhalter_oeffnen_den_assistenten_nicht(monkeypatch, perms):
    assert _post(perms, monkeypatch) == 403


@pytest.mark.parametrize("perms", [{"scope": "mcp:assistent"}, {"scope": "mcp:cloud mcp:assistent"},
                                   {"scope": "mcp:assistent", "is_superadmin": True}])
def test_ausdrueckliches_recht_kommt_durch(monkeypatch, perms):
    assert _post(perms, monkeypatch) == 200


# ── Trennung der Clients (AuthAPI 37787, ReviewCodex 37799) ──────────────────────────────────────────────────────────

def test_assistent_client_kommt_an_keinen_anderen_server(monkeypatch):
    for pfad in ("/cloud/", "/content/", "/storage/"):
        assert _post({"scope": "mcp:assistent mcp:cloud", "is_superadmin": True}, monkeypatch, pfad=pfad) == 403


@pytest.mark.parametrize("aud", ["chatgpt-cloud-connector", "anderer"])
def test_anderer_client_kommt_nicht_an_den_assistenten(monkeypatch, aud):
    assert _post({"scope": "mcp:assistent"}, monkeypatch, aud=aud) == 403


def test_client_in_beiden_listen_gilt_nicht(monkeypatch):
    monkeypatch.setattr(auth, "_ERLAUBTE_AUD", ["dot-client"])
    monkeypatch.setattr(auth, "_ASSISTENT_AUD", ["dot-client"])
    assert auth._assistent_ids() == []


def test_agenten_und_login_nie_am_assistenten():
    assert auth.assistent_trennung("assistent", {"type": "agent", "agent_name": "X"}) == "nur_assistent_client"
    assert auth.assistent_trennung("assistent", {"type": "user", "sub": "u"}) == "nur_assistent_client"
    assert auth.assistent_trennung("cloud", {"type": "user", "sub": "u"}) is None


def test_platzhalter_auch_nach_neuladen(monkeypatch):
    """Takt-Suite 50346377581: Nach importlib.reload(auth) (test_offene_server) fehlte `assistent` in
    EXPLICIT_ONLY_SERVERS, ein Token mit `mcp:*` kam an /assistent/ durch. Der Eintrag steht jetzt in auth.py selbst,
    auch bei leerem MCP_EXPLIZIT_SERVER."""
    import importlib
    monkeypatch.setenv("MCP_EXPLIZIT_SERVER", "")
    try:
        neu = importlib.reload(auth)
        assert "assistent" in neu.EXPLICIT_ONLY_SERVERS
        assert neu._permissions_for_server(["mcp:*", "*"], "assistent") == []
    finally:
        monkeypatch.delenv("MCP_EXPLIZIT_SERVER")
        importlib.reload(auth)
