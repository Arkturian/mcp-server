"""#6052 (#5585 Punkt 2): Storage-Aufrufe eines Agenten tragen X-Caller-Person = Besitzer.

Die Adresse kommt nur aus `owner_id` des Agenten, aufgeloest von der auth-api
(Feld `besitzer` im Rechte-Abruf, nur fuer den Agenten selbst), nie aus dem
Claim `owner_email`. storage-api bindet den Upload dann auch an den Besitzer
(_mit_person); das Lesen erweitert der Kopf nicht.

Weg wie im Betrieb: Werkzeugfunktion -> call_storage_api/_upload -> _storage_kopf
-> _fetch_json, mit den Kontextwerten, die die Middleware setzt; die auth-api ist
eine Attrappe auf Ebene des HTTP-Clients. Keine storage-api, kein Netz.
"""
import ast
import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402

BESITZER = "marjan@example.org"
ECHTER_ABRUF = auth._besitzer_abruf          # vor der Attrappe aus conftest


@pytest.fixture
def als_agent():
    toks = (auth._current_person.set(""), auth._current_agent_name.set("mp-Buchhaltung"),
            auth._current_is_agent.set(True), auth._current_jwt.set("jwt-des-agenten"),
            auth._current_besitzer.set(None), auth._current_tenants.set(("kunde",)),
            auth._current_is_superadmin.set(False))
    yield
    for var, tok in zip((auth._current_person, auth._current_agent_name, auth._current_is_agent,
                         auth._current_jwt, auth._current_besitzer, auth._current_tenants,
                         auth._current_is_superadmin), toks):
        var.reset(tok)


@pytest.fixture
def als_person():
    toks = (auth._current_person.set("alex@example.org"), auth._current_agent_name.set("2"),
            auth._current_is_agent.set(False), auth._current_jwt.set("jwt-der-person"),
            auth._current_besitzer.set(None))
    yield
    for var, tok in zip((auth._current_person, auth._current_agent_name, auth._current_is_agent,
                         auth._current_jwt, auth._current_besitzer), toks):
        var.reset(tok)


@pytest.fixture
def authapi(monkeypatch):
    """Attrappe der auth-api fuer den echten _besitzer_abruf (HTTP-Client ersetzt)."""
    import httpx

    zustand = {"antwort": (200, {"agent": "mp-Buchhaltung", "effective_permissions": [],
                                 "besitzer": {"owner_id": "u-1", "email": "Marjan@Example.org"}}),
               "abrufe": []}

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None):
            zustand["abrufe"].append((url, headers))
            if isinstance(zustand["antwort"], Exception):
                raise zustand["antwort"]
            status, daten = zustand["antwort"]
            return httpx.Response(status, json=daten)

    import privat_agent

    async def _nicht_privat():
        return False

    # 6701/I10 fragt fuer Agenten ebenfalls die auth-api; hier nicht Gegenstand.
    monkeypatch.setattr(privat_agent, "aufrufer_privat", _nicht_privat)
    monkeypatch.setattr(auth, "_besitzer_abruf", ECHTER_ABRUF)
    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    monkeypatch.setattr(auth, "MCP_JWT_BASE_URL", "http://auth.test")
    return zustand


def _fetches(monkeypatch):
    import server
    calls = []

    async def _f(method, url, **kw):
        calls.append((url, kw))
        return {"ok": True}
    monkeypatch.setattr(server, "_fetch_json", _f)
    return calls


def _kopf(calls):
    return [c[1]["headers"].get("X-Caller-Person") for c in calls]


# ── Antwort der auth-api lesen ─────────────────────────────────────────

@pytest.mark.parametrize("daten, erwartet", [
    ({"besitzer": {"owner_id": "u-1", "email": "Marjan@Example.org"}}, BESITZER),
    ({"besitzer": {"owner_id": None, "email": None}}, ""),
    ({"besitzer": {"owner_id": "u-1", "email": None}}, ""),            # inaktives Konto
    ({"besitzer": {"owner_id": "", "email": BESITZER}}, ""),           # ohne owner_id nichts
    ({"besitzer": {"owner_id": "u-1", "email": "a@b,c@d"}}, ""),
    ({"besitzer": "marjan@example.org"}, ""),
    ({"effective_permissions": []}, ""),                                 # aeltere auth-api
    ([], ""),
])
def test_besitzer_aus_antwort(daten, erwartet):
    assert auth.besitzer_aus_antwort(daten) == erwartet


# ── Echter Weg: Upload eines Agenten ───────────────────────────────────

def test_agent_upload_traegt_besitzer_aus_auth_api(monkeypatch, als_agent, authapi):
    import server
    calls = _fetches(monkeypatch)
    asyncio.run(server.storage_assets_upload_ticket(filename="beleg.pdf"))
    assert _kopf(calls) == [BESITZER]
    # Mit dem eigenen Token des Agenten, an seinen Rechte-Abruf.
    url, kopf = authapi["abrufe"][0]
    assert url == "http://auth.test/api/v1/auth/rbac/agents/mp-Buchhaltung/permissions"
    assert kopf == {"Authorization": "Bearer jwt-des-agenten"}


def test_owner_email_claim_und_argumente_aendern_nichts(monkeypatch, als_agent, authapi):
    """Der Claim owner_email (freier Text) zaehlt nie; Koepfe aus Argumenten auch nicht."""
    import server
    calls = _fetches(monkeypatch)
    # Die Middleware legt den Claim gar nicht ab; selbst ein Menschen-Kontextwert waere
    # fuer einen Agenten wirkungslos.
    tok = auth._current_person.set("alex@example.org")
    try:
        asyncio.run(server.call_storage_api("GET", "/storage/objects/1",
                                            extra_headers={"X-Caller-Person": "fremd@example.org"}))
    finally:
        auth._current_person.reset(tok)
    assert _kopf(calls) == [BESITZER]


@pytest.mark.parametrize("antwort", [
    (200, {"effective_permissions": []}),                                # Feld fehlt (alter Stand)
    (200, {"besitzer": {"owner_id": None, "email": None}}),              # ohne Besitzer
    (404, {"detail": "agent_not_found"}),
    (503, {"detail": "kaputt"}),                                         # auth-api gestoert
    RuntimeError("Verbindung weg"),
])
def test_ohne_besitzer_kein_kopf(monkeypatch, als_agent, authapi, antwort):
    import server
    authapi["antwort"] = antwort
    calls = _fetches(monkeypatch)
    asyncio.run(server.storage_assets_upload_ticket(filename="a.zip"))
    assert _kopf(calls) == [None]


def test_mensch_wie_bisher(monkeypatch, als_person, authapi):
    import server
    calls = _fetches(monkeypatch)
    asyncio.run(server.storage_assets_upload_ticket(filename="a.zip"))
    assert _kopf(calls) == ["alex@example.org"]
    assert authapi["abrufe"] == []                       # fuer Menschen keine Abfrage


def test_zwischenspeicher_je_agent(monkeypatch, als_agent, authapi):
    """Einmal je Aufruf und je Agent 60 s; danach neu (Besitzerwechsel wirkt)."""
    import server
    calls = _fetches(monkeypatch)
    asyncio.run(server.storage_assets_upload_ticket(filename="a.zip"))
    auth._current_besitzer.set(None)                     # naechster Aufruf
    asyncio.run(server.storage_assets_upload_ticket(filename="b.zip"))
    assert len(authapi["abrufe"]) == 1
    authapi["antwort"] = (200, {"besitzer": {"owner_id": "u-2", "email": "neu@example.org"}})
    seit, email = auth._BESITZER["mp-Buchhaltung"]       # Speicher abgelaufen
    auth._BESITZER["mp-Buchhaltung"] = (seit - auth.BESITZER_TTL_S - 1, email)
    auth._current_besitzer.set(None)
    asyncio.run(server.storage_assets_upload_ticket(filename="c.zip"))
    assert len(authapi["abrufe"]) == 2
    assert _kopf(calls) == [BESITZER, BESITZER, "neu@example.org"]


# ── Echte Middleware (Hinweis H1 der Zweitpruefung) ───────────────────

import httpx as _httpx  # noqa: E402

_ECHTER_CLIENT = _httpx.AsyncClient          # vor der Attrappe in `authapi`


def _mw_app():
    import server
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def werkzeug(request):
        await auth.besitzer_laden()
        return JSONResponse({"person": server._storage_person(),
                             "besitzer": auth.current_caller_besitzer()})
    app = Starlette(routes=[Route("/{srv}/", werkzeug, methods=["POST"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    return app


def _mw_post(claims_je_token):
    from pruef_helfer import claims_fest
    import json as _json

    auth._pruefen = claims_fest(lambda t: dict(claims_je_token[t]))
    koerper = _json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "assets_upload_ticket", "arguments": {}}})

    async def go():
        aus = []
        async with _ECHTER_CLIENT(transport=_httpx.ASGITransport(app=_mw_app()), base_url="http://gw") as c:
            for t in claims_je_token:
                r = await c.post("/storage/", content=koerper, headers={
                    "Content-Type": "application/json", "Authorization": f"Bearer {t}"})
                aus.append(r.json())
        return aus
    return asyncio.run(go())


def test_middleware_owner_email_claim_setzt_nie_einen_besitzer(monkeypatch, authapi):
    """Durch die echte JWTAuthMiddleware: Der Claim owner_email zaehlt nicht, nur die auth-api.
    Jeder Aufruf beginnt ohne Besitzer; ein Mensch danach bekommt nie den des Agenten."""
    monkeypatch.setattr(auth, "_pruefen", auth._pruefen)
    monkeypatch.setattr(auth, "EXPLICIT_ONLY_SERVERS", set())
    monkeypatch.setattr(auth, "OFFENE_SERVER", set())
    agent = {"type": "agent", "agent_name": "mp-Buchhaltung", "sub": "agent:mp-Buchhaltung",
             "role": "developer", "permissions": ["mcp:storage:*"], "owner_email": "frei@example.org"}
    mensch = {"type": "user", "sub": "u-9", "email": "mensch@example.org",
              "permissions": ["mcp:storage:*"], "is_superadmin": True}
    authapi["antwort"] = (200, {"besitzer": {"owner_id": None, "email": None}})
    a, m = _mw_post({"t-agent": agent, "t-mensch": mensch})
    assert a == {"person": "", "besitzer": ""}             # Claim zaehlt nicht
    assert m["besitzer"] == "" and m["person"] == "mensch@example.org"
    authapi["antwort"] = (200, {"besitzer": {"owner_id": "u-1", "email": BESITZER}})
    auth._BESITZER.clear()
    a, m = _mw_post({"t-agent": agent, "t-mensch": mensch})
    assert a == {"person": BESITZER, "besitzer": BESITZER}
    assert m == {"person": "mensch@example.org", "besitzer": ""}
    assert auth._current_besitzer.get() is None


# ── Zweitpruefung (Cloud-worker2, PR #176): Speicher je Agent, Fehler nach gutem Stand ──

BESITZER_ZWEI = {"Agent-A": "a-besitzer@example.org", "Agent-B": "b-besitzer@example.org"}


@pytest.fixture
def authapi_zwei(monkeypatch):
    """auth-api-Attrappe: Besitzer je Agent laut URL, mit verschiedener Verzoegerung (verzahnt)."""
    import httpx
    import privat_agent

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None):
            agent = url.rsplit("/agents/", 1)[1].split("/", 1)[0]
            await asyncio.sleep(0.02 if agent == "Agent-A" else 0.0)
            assert headers == {"Authorization": f"Bearer jwt-{agent}"}
            return httpx.Response(200, json={"besitzer": {"owner_id": f"u-{agent}",
                                                          "email": BESITZER_ZWEI[agent]}})

    async def _nicht_privat():
        return False

    monkeypatch.setattr(privat_agent, "aufrufer_privat", _nicht_privat)
    monkeypatch.setattr(auth, "_besitzer_abruf", ECHTER_ABRUF)
    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    monkeypatch.setattr(auth, "MCP_JWT_BASE_URL", "http://auth.test")


def test_zp_zwei_agenten_verzahnt(monkeypatch, authapi_zwei):
    import server
    calls = []

    async def _f(method, url, **kw):
        await asyncio.sleep(0)
        calls.append((kw.get("params", {}).get("filename"), kw["headers"].get("X-Caller-Person")))
        return {"ok": True}
    monkeypatch.setattr(server, "_fetch_json", _f)

    async def lauf(agent):
        # wie die Middleware: je Aufruf die Kontextwerte setzen (eigener Task = eigener Kontext)
        for i in range(3):
            auth._current_person.set("")
            auth._current_agent_name.set(agent)
            auth._current_is_agent.set(True)
            auth._current_jwt.set(f"jwt-{agent}")
            auth._current_besitzer.set(None)
            auth._current_tenants.set(("kunde",))
            auth._current_is_superadmin.set(False)
            await server.storage_assets_upload_ticket(filename=f"{agent}-{i}.zip")

    async def beide():
        await asyncio.gather(asyncio.create_task(lauf("Agent-A")), asyncio.create_task(lauf("Agent-B")),
                             asyncio.create_task(lauf("Agent-A")), asyncio.create_task(lauf("Agent-B")))
    asyncio.run(beide())
    assert len(calls) == 12
    for datei, kopf in calls:
        agent = datei.split("-")[0] + "-" + datei.split("-")[1]
        assert kopf == BESITZER_ZWEI[agent], (datei, kopf)


def test_zp_fehler_nach_gutem_stand_kein_kopf(monkeypatch, als_agent, authapi):
    """Erst ein guter Stand, dann laeuft der Speicher ab und die auth-api faellt aus: kein Kopf, nicht der alte."""
    import server
    calls = []

    async def _f(method, url, **kw):
        calls.append(kw["headers"].get("X-Caller-Person"))
        return {"ok": True}
    monkeypatch.setattr(server, "_fetch_json", _f)
    asyncio.run(server.storage_assets_upload_ticket(filename="a.zip"))
    seit, email = auth._BESITZER["mp-Buchhaltung"]
    auth._BESITZER["mp-Buchhaltung"] = (seit - auth.BESITZER_TTL_S - 1, email)
    authapi["antwort"] = (503, {"detail": "kaputt"})
    auth._current_besitzer.set(None)
    asyncio.run(server.storage_assets_upload_ticket(filename="b.zip"))
    assert calls == ["marjan@example.org", None]


# ── Waechter: storage-Koepfe nur ueber _storage_kopf ──────────────────

def test_waechter_storage_koepfe_nur_ueber_storage_kopf():
    baum = ast.parse((Path(__file__).resolve().parents[1] / "server.py").read_text())
    rufer = []
    for fn in ast.walk(baum):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_storage_headers":
                    rufer.append(fn.name)
    assert rufer == ["_storage_kopf"]
