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
    monkeypatch.setattr(auth, "GATEWAY_SERVER", {"cloud", "content"}, raising=False)   # was mount_mcp eintraegt
    monkeypatch.setattr(auth, "_ohne_token_fenster", [float("-inf"), 0, 0], raising=False)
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


# ── Zweitpruefung Cloud-worker2 (M1, H1, H2) ────────────────────────────────

def test_unbekannter_pfad_heisst_fragezeichen_ohne_steuerzeichen(gw, caplog, monkeypatch):
    """M1: Der Pfad ist Eingabe des Aufrufers. Probe von Cloud-worker2: ESC, NUL und 600 Zeichen. Gegenprobe: am Stand
    6cd2aa9c stehen ESC und NUL in der Zeile."""
    monkeypatch.setattr(auth, "_uhr", lambda: 1000.0)
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert gw(pfad="/%1B%5B2J" + "a" * 600 + "%00x/").status_code in (403, 404)
        for i in range(50):
            gw(pfad=f"/x{i}/")
    z = _zeilen(caplog)
    assert len(z) == 1, z                                      # alle unbekannten Pfade teilen sich einen Schluessel
    msg = z[0].getMessage()
    assert msg.startswith("ohne Token abgewiesen: server=? ") and "\x1b" not in msg and "\x00" not in msg
    assert len(msg) < 300


def test_absender_ist_die_letzte_weitergeleitete_adresse(gw, caplog):
    """H1: Die erste Adresse in X-Forwarded-For gibt der Aufrufer selbst an, die letzte setzt unser nginx."""
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        gw(von="6.6.6.6, 62.225.187.68")
    assert " von=62.225.187.68 " in _zeilen(caplog)[0].getMessage()


def test_gesamtgrenze_je_abstand_mit_sammelzahl(gw, caplog, monkeypatch):
    """H2: Wechselnde Absender umgehen die Drossel je Schluessel nicht ohne Grenze. Was ueber der Grenze liegt, nennt
    die erste Zeile des naechsten Abstands."""
    uhr = {"t": 1000.0}
    monkeypatch.setattr(auth, "_uhr", lambda: uhr["t"])
    monkeypatch.setattr(auth, "OHNE_TOKEN_GRENZE", 3)
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        for i in range(5):
            assert gw(von=f"10.0.0.{i}").status_code == 403
        uhr["t"] += auth.OHNE_TOKEN_ABSTAND_S
        gw(von="10.0.1.1")
    texte = [r.getMessage() for r in _zeilen(caplog)]
    assert len(texte) == 4 and texte[-1].endswith("ueber_grenze=2")
    assert not any("ueber_grenze" in t for t in texte[:3])


def test_sammelzahl_steht_nur_in_der_ersten_zeile_des_abstands(gw, caplog, monkeypatch):
    """H-a (Cloud-worker2, Nachpruefung PR #171): Nach der ersten Zeile mit `ueber_grenze` geht der Zaehler auf 0.
    Eine zweite Zeile im selben Abstand traegt keine Sammelzahl. Mutation „nie zurueckgesetzt“: rot."""
    uhr = {"t": 1000.0}
    monkeypatch.setattr(auth, "_uhr", lambda: uhr["t"])
    monkeypatch.setattr(auth, "OHNE_TOKEN_GRENZE", 3)
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        for i in range(5):
            gw(von=f"10.0.0.{i}")
        uhr["t"] += auth.OHNE_TOKEN_ABSTAND_S
        gw(von="10.0.1.1")
        gw(von="10.0.1.2")
    texte = [r.getMessage() for r in _zeilen(caplog)]
    assert len(texte) == 5
    assert texte[3].endswith("ueber_grenze=2")
    assert "ueber_grenze" not in texte[4]


def test_server_traegt_seine_eingehaengten_server_ein(monkeypatch):
    """M1 am echten Weg: server.mount_mcp traegt den ersten Pfadabschnitt jedes eingehaengten Servers in
    auth.GATEWAY_SERVER ein. Ohne das stuende jeder Server als "?" in der Zeile. Gegenprobe am Stand 6cd2aa9c: kein
    GATEWAY_SERVER. Eingehaengt wird hier nur zum Schein (app.mount ist eine Attrappe); andere Tests laden auth neu,
    deshalb nicht die Menge vom Import des Servers pruefen."""
    import server
    monkeypatch.setattr(server.app, "mount", lambda *a, **k: None)
    monkeypatch.setattr(server, "ENABLED_MCPS", None)
    monkeypatch.setattr(auth, "GATEWAY_SERVER", set(), raising=False)
    monkeypatch.setattr(server, "_ALLE_GEMOUNTETEN", set())
    assert server.mount_mcp("Probe5871", "/probe5871", object()) is True
    import auth as aktuell
    assert aktuell.GATEWAY_SERVER == {"probe5871"}
