"""#5871 (09.12.2026): Abweisungen ohne Token schrieben keine Zeile.

Am Hub standen Wellen von 403 der Satelliten (oneal 52, tommy 48 in zehn Minuten). Ob ein Recht fehlte
(`RBAC denied`, mit Zeile) oder das Token ganz (`Authorization required`, ohne Zeile), liess sich nur an der Laenge
der Antwort erraten. Jetzt schreibt das Gateway `ohne Token abgewiesen: server=… methode=… von=… ua=… weitere=…`,
je Server, Absender und Programm hoechstens alle OHNE_TOKEN_ABSTAND_S; die dazwischen zaehlt `weitere`.
Getestet am echten Middleware-Pfad (JWTAuthMiddleware vor einer Attrappe der Server).
"""
import asyncio
import json
import logging
import os

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
from pruef_helfer import claims_fest  # noqa: E402


def _app():
    async def ok(request):
        return JSONResponse({"ok": 1})
    app = Starlette(routes=[Route("/{srv}/", ok, methods=["GET", "POST"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    return app


@pytest.fixture
def gw(monkeypatch):
    monkeypatch.setattr(auth, "AUTH_REQUIRE_JWT", True)
    monkeypatch.setattr(auth, "_ohne_token", {}, raising=False)       # alter Stand: Gegenprobe am Verhalten
    monkeypatch.setattr(auth, "_pruefen", claims_fest(
        lambda token: {"type": "agent", "agent_name": "A", "permissions": ["mcp:cloud:*"]}))

    def ruf(pfad="/cloud/", methode="tools/list", token=None, verb="POST", von="62.225.187.68",
            ua="claude-code/2.1.200"):
        kopf = {"Content-Type": "application/json", "User-Agent": ua, "X-Forwarded-For": von}
        if token:
            kopf["Authorization"] = f"Bearer {token}"
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": methode, "params": {}})

        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://gw") as c:
                return await c.request(verb, pfad, content=body if verb == "POST" else None, headers=kopf)
        return asyncio.run(go())
    return ruf


def _zeilen(caplog):
    return [r for r in caplog.records if r.name == "mcp-auth" and r.getMessage().startswith("ohne Token abgewiesen:")]


def test_abweisung_ohne_token_schreibt_eine_zeile(gw, caplog):
    """Gegenprobe: am alten Stand gibt es die Zeile nicht."""
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        r = gw()
    assert r.status_code == 403 and r.json() == {"error": "Authorization required"}
    z = _zeilen(caplog)
    assert len(z) == 1 and z[0].levelno == logging.WARNING
    assert z[0].getMessage() == ("ohne Token abgewiesen: server=cloud methode=tools/list von=62.225.187.68 "
                                 "ua=claude-code/2.1.200 weitere=0")


def test_gedrosselt_je_server_absender_und_programm(gw, caplog, monkeypatch):
    uhr = {"t": 1000.0}
    monkeypatch.setattr(auth, "_uhr", lambda: uhr["t"])
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        for _ in range(4):
            assert gw().status_code == 403
        assert gw(pfad="/content/").status_code == 403                  # anderer Server: eigene Zeile
        assert gw(von="217.149.160.166").status_code == 403             # anderer Absender: eigene Zeile
        uhr["t"] += auth.OHNE_TOKEN_ABSTAND_S
        assert gw().status_code == 403                                  # nach dem Abstand: Zeile mit weitere=3
    texte = [r.getMessage() for r in _zeilen(caplog)]
    assert len(texte) == 4
    assert [t.split("server=")[1].split()[0] for t in texte] == ["cloud", "content", "cloud", "cloud"]
    assert texte[-1].endswith("weitere=3")


def test_mit_token_get_und_handshake_schreiben_keine_zeile(gw, caplog):
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert gw(token="t").status_code == 200
        assert gw(verb="GET").status_code == 405
        assert gw(methode="initialize").status_code == 200
    assert _zeilen(caplog) == []


def test_kopfzeilen_koennen_die_zeile_nicht_umbrechen(gw, caplog):
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        req = type("R", (), {})()
        req.url = type("U", (), {"path": "/cloud/"})()
        req.client = None
        req.headers = {"x-forwarded-for": "1.2.3.4\nohne Token abgewiesen: server=gefaelscht",
                       "user-agent": "x\r\ny" + "z" * 200}
        assert auth.ohne_token_vermerken(req, "tools/list") is True
    msg = _zeilen(caplog)[0].getMessage()
    assert "\n" not in msg and "\r" not in msg and msg.startswith("ohne Token abgewiesen: server=cloud ")
    assert "ua=x??y" + "z" * 76 + " " in msg


def test_speicher_bleibt_begrenzt(gw, monkeypatch, caplog):
    monkeypatch.setattr(auth, "_OHNE_TOKEN_HOECHSTENS", 3)
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        for i in range(10):
            assert gw(von=f"10.0.0.{i}").status_code == 403
    assert len(auth._ohne_token) <= 3 and len(_zeilen(caplog)) == 10
