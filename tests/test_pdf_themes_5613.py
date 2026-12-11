"""#5613 (#5605, #5611): Das Gateway prueft das Recht fuer die PDF-Themes der Instanz.

Die storage-api reserviert die Collection `pdf-themes` fuer Schluessel des Profils
`pdf-themes-schreiber`. Das Gateway nimmt diesen Schluessel nur in den Werkzeugen
pdf_themes_hochladen, pdf_themes_liste und pdf_themes_loeschen, und nur fuer Aufrufer mit
`storage:pdf-themes:schreiben` woertlich im Token (bei Agenten auch live in der auth-api).
Die allgemeinen Upload-Werkzeuge weisen die Collection vorher ab.

Weg: Werkzeugfunktion mit den Kontextwerten der Middleware bzw. die echte JWTAuthMiddleware;
die storage-api ist eine Attrappe am HTTP-Client. Kein Netz.
"""
import ast
import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402

RECHT = "storage:pdf-themes:schreiben"
_ECHTER_CLIENT = httpx.AsyncClient


@pytest.fixture
def storage(monkeypatch):
    """Attrappe der storage-api; zaehlt Aufrufe mit Kopf und Formular."""
    import privat_agent

    zustand = {"aufrufe": [], "antwort": (200, {"id": 9001, "collection_id": "pdf-themes"}),
               "live": [RECHT], "privat": False}

    def handler(request: httpx.Request) -> httpx.Response:
        zustand["aufrufe"].append({"methode": request.method, "pfad": request.url.path,
                                   "query": dict(request.url.params), "kopf": dict(request.headers),
                                   "inhalt": request.content})
        status, daten = zustand["antwort"]
        return httpx.Response(status, json=daten)

    def _client(*a, **kw):
        kw.pop("transport", None)
        return _ECHTER_CLIENT(*a, transport=httpx.MockTransport(handler), **kw)

    async def _live(name, token):
        return list(zustand["live"])

    async def _privat(**kw):
        return zustand["privat"]

    monkeypatch.setattr(server.httpx, "AsyncClient", _client)
    monkeypatch.setattr(server, "PDF_THEMES_SCHLUESSEL", "schreiber-schluessel")
    monkeypatch.setattr(auth, "_live_rechte_abruf", _live)
    monkeypatch.setattr(auth, "_LIVE_RECHTE", {})
    monkeypatch.setattr(privat_agent, "aufrufer_privat", _privat)
    return zustand


def _als(rechte, agent="SoftwareEngineer", person=""):
    """Kontextwerte wie die Middleware; gibt die Rueckstell-Funktion."""
    toks = [(auth._current_permissions, auth._current_permissions.set(tuple(rechte))),
            (auth._current_agent_name, auth._current_agent_name.set(agent or "2")),
            (auth._current_is_agent, auth._current_is_agent.set(bool(agent))),
            (auth._current_jwt, auth._current_jwt.set("jwt")),
            (auth._current_person, auth._current_person.set(person)),
            (auth._current_is_superadmin, auth._current_is_superadmin.set(False))]

    def zurueck():
        for var, tok in reversed(toks):
            var.reset(tok)
    return zurueck


def _lauf(coro_fn, rechte=(RECHT,), **als):
    zurueck = _als(rechte, **als)
    try:
        return asyncio.run(coro_fn())
    finally:
        zurueck()


CSS = base64.b64encode(b"body { font-family: serif; }").decode()


def _hochladen(name="adic.css", **kw):
    return lambda: server.storage_pdf_themes_hochladen(filename=name, file_base64=CSS, **kw)


# ── Mit Recht ──────────────────────────────────────────────────────────

def test_mit_recht_laedt_mit_dem_schreiber_schluessel_und_festen_feldern(storage):
    res = _lauf(_hochladen(context="ADIC"))
    assert res["id"] == 9001
    [a] = storage["aufrufe"]
    assert (a["methode"], a["pfad"]) == ("POST", "/storage/upload")
    assert a["kopf"]["x-api-key"] == "schreiber-schluessel"
    # Nur der Schluessel: keine Identitaets- und Restrict-Koepfe, kein X-On-Behalf-Of.
    for k in ("x-caller-person", "x-grant-scope-restrict", "x-grant-scope-tenants", "x-caller-tenant",
              "x-on-behalf-of", "authorization"):
        assert k not in a["kopf"], k
    teil = a["inhalt"].decode("latin-1")
    for feld, wert in (("collection_id", "pdf-themes"), ("private", "true"), ("is_public", "false"),
                       ("reuse_existing", "false"), ("ai_mode", "none")):
        assert f'name="{feld}"\r\n\r\n{wert}' in teil, feld
    assert 'name="grant_scope"' not in teil
    assert 'filename="adic.css"' in teil


def test_liste_und_loeschen_mit_dem_schreiber_schluessel(storage):
    storage["antwort"] = (200, {"items": []})
    _lauf(lambda: server.storage_pdf_themes_liste())
    storage["antwort"] = (200, {"deleted": True})
    _lauf(lambda: server.storage_pdf_themes_loeschen(id=77))
    liste, loeschen = storage["aufrufe"]
    assert (liste["methode"], liste["pfad"], liste["query"]["collection_id"]) == \
        ("GET", "/storage/list", "pdf-themes")
    assert (loeschen["methode"], loeschen["pfad"]) == ("DELETE", "/storage/objects/77")
    assert {liste["kopf"]["x-api-key"], loeschen["kopf"]["x-api-key"]} == {"schreiber-schluessel"}


def test_mensch_mit_recht(storage):
    _lauf(_hochladen(), agent="", person="inhaber@example.org")
    assert len(storage["aufrufe"]) == 1


# ── Ohne Recht: kein Aufruf an die storage-api ─────────────────────────

@pytest.mark.parametrize("rechte", [
    (), ("mcp:storage:*",), ("*",), ("storage:*",), ("storage:pdf-themes:*",), ("storage:pdf-themes:lesen",),
])
def test_ohne_woertliches_recht_kein_aufruf(storage, rechte):
    for werkzeug in (_hochladen(), lambda: server.storage_pdf_themes_liste(),
                     lambda: server.storage_pdf_themes_loeschen(id=5)):
        with pytest.raises(ValueError, match="pdf_themes_recht_fehlt"):
            _lauf(werkzeug, rechte=rechte)
    assert storage["aufrufe"] == []


def test_recht_live_entzogen(storage):
    storage["live"] = ["mcp:storage:*"]
    with pytest.raises(ValueError, match="laut auth-api entzogen"):
        _lauf(_hochladen())
    assert storage["aufrufe"] == []


def test_auth_api_nicht_erreichbar_weist_ab(storage, monkeypatch):
    async def _weg(name, token):
        raise auth.LiveRechteUnbekannt("HTTP 503")
    monkeypatch.setattr(auth, "_live_rechte_abruf", _weg)
    with pytest.raises(ValueError, match="pdf_themes_recht_nicht_pruefbar"):
        _lauf(_hochladen())
    assert storage["aufrufe"] == []


def test_ohne_schluessel_nicht_eingerichtet(storage, monkeypatch):
    monkeypatch.setattr(server, "PDF_THEMES_SCHLUESSEL", "")
    with pytest.raises(ValueError, match="pdf_themes_nicht_eingerichtet"):
        _lauf(_hochladen())
    assert storage["aufrufe"] == []


def test_privates_konto_weist_ab(storage):
    storage["privat"] = True
    with pytest.raises(ValueError, match="pdf_themes_privates_konto"):
        _lauf(_hochladen())
    assert storage["aufrufe"] == []


@pytest.mark.parametrize("name", ["../x.css", "x.exe", "x.css/..", ".css", "a b.css", "x" * 101 + ".css"])
def test_name_und_quelle_geprueft(storage, name):
    with pytest.raises(ValueError, match="pdf_themes_name"):
        _lauf(_hochladen(name=name))
    with pytest.raises(ValueError, match="pdf_themes_quelle"):
        _lauf(lambda: server.storage_pdf_themes_hochladen(filename="a.css"))
    assert storage["aufrufe"] == []


def test_zu_gross(storage, monkeypatch):
    monkeypatch.setattr(server, "PDF_THEMES_MAX_BYTES", 10)
    with pytest.raises(ValueError, match="pdf_themes_zu_gross"):
        _lauf(_hochladen())
    assert storage["aufrufe"] == []


def test_absage_der_storage_api_wird_gemeldet(storage):
    storage["antwort"] = (403, {"detail": {"error": "x", "code": "collection_reserved"}})
    with pytest.raises(ValueError, match="HTTP 403 collection_reserved"):
        _lauf(lambda: server.storage_pdf_themes_loeschen(id=12))


# ── Allgemeine Upload-Werkzeuge ────────────────────────────────────────

ALLGEMEIN = [
    lambda c: server.storage_assets_upload(file_base64=CSS, filename="a.css", collection_id=c),
    lambda c: server.storage_assets_upload(file_base64="TICKET", filename="a.css", collection_id=c),
    lambda c: server.storage_assets_upload_file(path="/tmp/mcp-upload/a.css", collection_id=c),
    lambda c: server.storage_assets_register_reference(path="/x/a.css", collection_id=c),
    lambda c: server.storage_assets_upload_ticket(filename="a.css", collection_id=c),
    lambda c: server.storage_assets_upload_chunked(filename="a.css", chunk_base64="eA==", index=0,
                                                   total_chunks=1, upload_id="u1", collection_id=c),
    lambda c: server.storage_assets_fetch(url="https://example.org/a.css", collection_id=c),
]


@pytest.mark.parametrize("werkzeug", ALLGEMEIN)
def test_allgemeine_werkzeuge_weisen_pdf_themes_ab(storage, werkzeug):
    with pytest.raises(ValueError, match="pdf_themes_eigenes_werkzeug"):
        _lauf(lambda: werkzeug(" pdf-themes "))
    assert storage["aufrufe"] == []


def test_andere_collection_unveraendert_mit_dem_normalen_schluessel(storage, monkeypatch):
    calls = []

    async def _f(method, url, **kw):
        calls.append((url, kw["headers"]))
        return {"ok": True}
    monkeypatch.setattr(server, "_fetch_json", _f)
    _lauf(lambda: server.storage_assets_upload_ticket(filename="a.css", collection_id="handbuch"))
    [(url, kopf)] = calls
    assert url.endswith("/storage/upload-ticket") and kopf["X-API-KEY"] == server.STORAGE_API_KEY
    assert kopf["X-API-KEY"] != "schreiber-schluessel"


# ── Echte Middleware: das Recht kommt aus dem Token ────────────────────

def test_middleware_recht_aus_dem_token(storage, monkeypatch):
    from pruef_helfer import claims_fest
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def werkzeug(request):
        try:
            await server.storage_pdf_themes_liste()
            return JSONResponse({"ok": True})
        except ValueError as e:
            return JSONResponse({"fehler": str(e).split(":", 1)[0]})
    app = Starlette(routes=[Route("/{srv}/", werkzeug, methods=["POST"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    monkeypatch.setattr(auth, "EXPLICIT_ONLY_SERVERS", set())
    monkeypatch.setattr(auth, "OFFENE_SERVER", set())
    claims = {
        "mit": {"type": "agent", "agent_name": "SoftwareEngineer", "sub": "agent:SoftwareEngineer",
                "role": "developer", "permissions": ["mcp:storage:*", RECHT]},
        "ohne": {"type": "agent", "agent_name": "SoftwareEngineer", "sub": "agent:SoftwareEngineer",
                 "role": "developer", "permissions": ["mcp:storage:*"]},
    }
    monkeypatch.setattr(auth, "_pruefen", claims_fest(lambda t: dict(claims[t])))
    koerper = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": "pdf_themes_liste", "arguments": {}}})

    async def go():
        aus = {}
        async with _ECHTER_CLIENT(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            for t in claims:
                r = await c.post("/storage/", content=koerper, headers={
                    "Content-Type": "application/json", "Authorization": f"Bearer {t}"})
                aus[t] = r.json()
        return aus
    storage["antwort"] = (200, {"items": []})
    aus = asyncio.run(go())
    assert aus == {"mit": {"ok": True}, "ohne": {"fehler": "pdf_themes_recht_fehlt"}}
    assert len(storage["aufrufe"]) == 1


# ── Waechter ───────────────────────────────────────────────────────────

_SCHREIBEND = ("/storage/upload", "/storage/fetch", "upload-ticket", "upload-chunk")


def test_waechter_jedes_schreibende_werkzeug_mit_collection_prueft():
    """Jede Funktion mit Parameter collection_id, die in den Storage schreibt, ruft _nicht_pdf_themes."""
    baum = ast.parse((Path(__file__).resolve().parents[1] / "server.py").read_text())
    fehlt, geprueft = [], 0
    for fn in baum.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name.startswith("storage_pdf_themes"):
            continue
        if "collection_id" not in {a.arg for a in fn.args.args + fn.args.kwonlyargs}:
            continue
        quelle = ast.unparse(fn)
        schreibt = any(p in quelle for p in _SCHREIBEND) or "call_storage_upload" in quelle
        if not schreibt:
            continue
        geprueft += 1
        if "_nicht_pdf_themes(collection_id)" not in quelle:
            fehlt.append(fn.name)
    assert geprueft >= 6, geprueft
    assert fehlt == []


def test_waechter_schreiber_schluessel_nur_in_den_drei_werkzeugen():
    baum = ast.parse((Path(__file__).resolve().parents[1] / "server.py").read_text())
    nutzer = sorted({fn.name for fn in baum.body if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                     for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == "PDF_THEMES_SCHLUESSEL"})
    assert nutzer == ["_pdf_themes_aufruf", "_pdf_themes_freigabe"]
