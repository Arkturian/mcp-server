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


def test_middleware_beginnt_jeden_aufruf_ohne_besitzer():
    """Die Middleware setzt den Besitzer je Aufruf auf „nicht geladen“ und raeumt danach auf."""
    quelle = Path(auth.__file__).read_text()
    assert "_besitzer_token = _current_besitzer.set(None)" in quelle
    assert "_current_besitzer.reset(_besitzer_token)" in quelle
    assert auth._current_besitzer.get() is None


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
