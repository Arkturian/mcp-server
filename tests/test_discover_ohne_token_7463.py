"""#7463: `server/discover` ohne Token beantwortet das Gateway selbst mit -32601 statt 403.

Claude Code ab 2.1.352 schickt beim Start je MCP-Server `server/discover`, bevor der headersHelper greift. Die
eingehaengten Server (mcp 1.27) kennen die Methode nicht. Bei grossen Neustarts standen Hunderte 403 im Journal und
der Alarm 401/403 wurde rot. Getestet am echten Middleware-Pfad vor einer Attrappe, die jede Weiterleitung zaehlt.
"""
import asyncio
import json
import os

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402

WEITER = []


def _app():
    async def ok(request):
        WEITER.append(request.url.path)
        return JSONResponse({"ok": 1})
    app = Starlette(routes=[Route("/{srv}/", ok, methods=["GET", "POST"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    return app


@pytest.fixture
def ruf(monkeypatch):
    monkeypatch.setattr(auth, "AUTH_REQUIRE_JWT", True)
    monkeypatch.setattr(auth, "GATEWAY_SERVER", {"cloud", "content"}, raising=False)
    monkeypatch.setattr(auth, "GATEWAY_PFADE", {"/cloud/", "/content/"}, raising=False)    # was mount_mcp eintraegt
    monkeypatch.setattr(auth, "_ohne_token", {}, raising=False)
    monkeypatch.setattr(auth, "_ohne_token_fenster", [float("-inf"), 0, 0], raising=False)
    WEITER.clear()

    def go(rumpf, pfad="/cloud/", kopf=None):
        k = {"Content-Type": "application/json", "User-Agent": "claude-code/2.1.352", **(kopf or {})}

        async def los():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://gw") as c:
                return await c.post(pfad, content=json.dumps(rumpf), headers=k)
        return asyncio.run(los())
    return go


def _disc(i=7):
    return {"jsonrpc": "2.0", "id": i, "method": "server/discover", "params": {}}


def test_mount_traegt_den_endpunkt_ein(monkeypatch):
    """Am echten Weg wie test_server_traegt_seine_eingehaengten_server_ein (#5871): mount_mcp traegt den Endpunkt genau
    so ein, wie eingehaengt, mit Schraegstrich am Ende und ohne die Schreibweise zu aendern."""
    import server
    monkeypatch.setattr(server.app, "mount", lambda *a, **k: None)
    monkeypatch.setattr(server, "ENABLED_MCPS", None)
    monkeypatch.setattr(auth, "GATEWAY_SERVER", set(), raising=False)
    monkeypatch.setattr(auth, "GATEWAY_PFADE", set(), raising=False)
    monkeypatch.setattr(server, "_ALLE_GEMOUNTETEN", set())
    assert server.mount_mcp("Probe7464", "/Probe7464", object()) is True
    assert server.mount_mcp("zwei", "/zwei/", object()) is True
    import auth as aktuell
    assert aktuell.GATEWAY_PFADE == {"/Probe7464/", "/zwei/"}


@pytest.mark.parametrize("i", [7, "a-1"])
def test_discover_ohne_token_minus_32601_ohne_weiterleitung(ruf, i):
    r = ruf(_disc(i))
    assert r.status_code == 200
    assert r.json() == {"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "Method not found"}}
    assert WEITER == []                                      # nichts erreicht die eingehaengten Server


@pytest.mark.parametrize("rumpf, pfad, kopf", [
    ({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}, "/cloud/", None),      # Befund bleibt Befund
    ({"jsonrpc": "2.0", "method": "server/discover"}, "/cloud/", None),                        # ohne id: keine Ausnahme
    ({"jsonrpc": "2.0", "id": {"x": 1}, "method": "server/discover"}, "/cloud/", None),        # id kein Text/Zahl
    ({"jsonrpc": "2.0", "id": True, "method": "server/discover"}, "/cloud/", None),
    ([_disc(1)], "/cloud/", None),                                                              # Stapel: wie bisher
    ([_disc(1), {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}], "/cloud/", None),
    (_disc(), "/unbekannt/", None),                                                              # kein eingehaengter Server
    (_disc(), "/CLOUD/", None),                                  # ReviewCodex 37503 M1: nur der Endpunkt, wie eingehaengt
    (_disc(), "/cloud/sonst/", None),
    (_disc(), "/cloud", None),                                   # ohne Schraegstrich: 307 vom Server, nicht hier
    (_disc(), "/cloud/", {"X-AgentOS-Weg": "oeffentlich"}),                                     # oeffentlicher Weg
])
def test_alles_andere_bleibt_403(ruf, rumpf, pfad, kopf):
    r = ruf(rumpf, pfad, kopf)
    assert r.status_code == 403 and WEITER == []
