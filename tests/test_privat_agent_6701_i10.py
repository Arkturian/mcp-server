"""Projekt 39, Paket I10 (Beitrag 6701, #4685): Agenten privater Konten laden nur verschluesselt hoch.

Storage, cloud-api, LLM-TIME und die auth-api sind Attrappen. Der Aufrufer wird wie in der Middleware ueber die
Kontextvariablen aus auth.py gesetzt. Belegt: encrypted=False wird fuer private Agenten zu encrypted=true (drei
Werkzeuge), CHUNK:, assets_upload_chunked und assets_fetch lehnen ab, eine Referenz geht mit dem Scope des Agenten an
die storage-api, die entscheidet (7281/N5), der Rueckfall in call_storage_upload, llmtime aus, offene Agenten
unveraendert, Claim und Live-Abfrage der auth-api.
"""
import asyncio
import base64
import os
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 64
PRIVAT, OFFEN = "Tagebuch", "Werkbank"


def _ausfuehren(coro):
    return asyncio.run(coro)


@pytest.fixture
def welt(monkeypatch, tmp_path):
    import auth
    import privat_agent
    import server
    w = {"json": [], "http": [], "live": {PRIVAT: True, OFFEN: False}, "abrufe": [], "fehler": False}

    async def _abruf(name, token):
        w["abrufe"].append(name)
        if w["fehler"]:
            raise privat_agent.AbfrageFehlgeschlagen("HTTP 503")
        return w["live"].get(name)
    monkeypatch.setattr(privat_agent, "_PRUEFUNG", privat_agent.PrivatPruefung(abruf=_abruf))

    async def _fake_json(method, url, **kw):
        w["json"].append((method, url, kw))
        if "/api/agents/self/encrypted-objects" in url:
            return {"id": 55, "registriert": True}
        if "/storage/upload-ticket" in url:
            return {"upload_url": "https://x/put/abc", "expires_in": 900}
        return {"ok": True}

    def _handler(request):
        w["http"].append(request)
        if w.get("antwort"):
            return w["antwort"]
        verschl = b'name="encrypted"\r\n\r\ntrue' in request.content
        return httpx.Response(200, json={"id": 55, "encrypted": verschl, "is_public": False})

    echt = httpx.AsyncClient
    w["echtes_fetch_json"] = server._fetch_json
    monkeypatch.setattr(server, "_fetch_json", _fake_json)
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: echt(transport=httpx.MockTransport(_handler), **kw))
    monkeypatch.setattr(server, "_upload_pfad_erlaubt", lambda p: p)
    datei = tmp_path / "bild.png"
    datei.write_bytes(PNG)
    w["datei"], w["server"] = str(datei), server

    tokens = []

    def als(name, claim=False):
        for var, wert in ((auth._current_agent_name, name), (auth._current_is_agent, True),
                          (auth._current_jwt, "tok-" + name), (auth._current_privat_claim, claim)):
            tokens.append((var, var.set(wert)))
    w["als"] = als
    yield w
    for var, t in reversed(tokens):
        var.reset(t)


def _uploads(w):
    return [r for r in w["http"] if r.url.path == "/storage/upload"]


def _verschluesselt(req) -> bool:
    return b'name="encrypted"\r\n\r\ntrue' in req.content


# -- Upload mit encrypted=False landet verschluesselt -------------------------------------------------------

def test_assets_upload_privat_wird_verschluesselt(welt):
    welt["als"](PRIVAT)                                       # Claim veraltet (false), auth-api sagt privat
    res = _ausfuehren(welt["server"].storage_assets_upload(
        file_base64=base64.b64encode(PNG).decode(), filename="a.png", encrypted=False))
    (up,) = _uploads(welt)
    assert _verschluesselt(up) and res["encrypted"] is True
    assert any("/api/agents/self/encrypted-objects" in u for _, u, _ in welt["json"])   # bei cloud-api angemeldet


def test_assets_upload_file_privat_wird_verschluesselt(welt):
    welt["als"](PRIVAT)
    res = _ausfuehren(welt["server"].storage_assets_upload_file(path=welt["datei"], encrypted=False))
    (up,) = _uploads(welt)
    assert _verschluesselt(up) and res["encrypted"] is True


def test_assets_upload_ticket_privat_wird_verschluesselt(welt):
    welt["als"](PRIVAT)
    _ausfuehren(welt["server"].storage_assets_upload_ticket(filename="a.png", encrypted=False))
    (aufruf,) = [kw for _, u, kw in welt["json"] if "/storage/upload-ticket" in u]
    assert aufruf["params"]["encrypted"] == "true"


def test_ticket_ueber_assets_upload_privat_verschluesselt(welt):
    welt["als"](PRIVAT)
    _ausfuehren(welt["server"].storage_assets_upload(file_base64="TICKET", filename="a.png"))
    (aufruf,) = [kw for _, u, kw in welt["json"] if "/storage/upload-ticket" in u]
    assert aufruf["params"]["encrypted"] == "true"


# -- Ablehnungen -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("aufruf", [
    lambda s: s.storage_assets_upload(file_base64="CHUNK:u1:0:2:" + base64.b64encode(PNG).decode(),
                                      filename="a.png"),
    lambda s: s.storage_assets_upload_chunked(upload_id="u1", index=0, total_chunks=2, filename="a.png",
                                              chunk_base64=base64.b64encode(PNG).decode()),
    lambda s: s.storage_assets_fetch(url="https://example.test/a.png"),
])
def test_wege_ohne_verschluesselung_lehnen_ab(welt, aufruf):
    welt["als"](PRIVAT)
    with pytest.raises(ValueError, match="privat_konto_unverschluesselt"):
        _ausfuehren(aufruf(welt["server"]))
    assert welt["http"] == [] and welt["json"] == []                # nichts ging an den Storage


# -- Referenzen: die storage-api entscheidet (7281/N5, Freigabe Alex Runde 2456) --------------------------------

VIDEO = "/srv/opencloud-views/kunde-web/intro.mp4"


@pytest.mark.parametrize("claim", [False, True])
def test_referenz_eines_privaten_agenten_geht_mit_seinem_scope_an_den_storage(welt, claim):
    """Ohne den Scope erkennt die storage-api den privaten Inhaber nicht und liesse jede Datei durch."""
    welt["als"](PRIVAT, claim)
    _ausfuehren(welt["server"].storage_assets_register_reference(path=VIDEO))
    (methode, url, kw), = welt["json"]
    assert methode == "POST" and url.endswith("/storage/upload") and welt["http"] == []
    assert kw["form"] == {"storage_mode": "reference", "reference_path": VIDEO, "original_filename": "intro.mp4",
                          "is_public": "false", "ai_mode": "none", "reuse_existing": "false", "private": "true",
                          "grant_scope": f"cloud-session:{PRIVAT}"}


def test_referenz_eines_privaten_aufrufers_ohne_scope_bleibt_gesperrt(welt):
    import auth
    welt["als"]("", True)
    t = auth._current_is_agent.set(False)
    try:
        with pytest.raises(ValueError, match="privat_konto_unverschluesselt"):
            _ausfuehren(welt["server"].storage_assets_register_reference(path=VIDEO))
    finally:
        auth._current_is_agent.reset(t)
    assert welt["json"] == [] and welt["http"] == []


def test_ablehnung_der_storage_api_kommt_im_wortlaut_an(welt, monkeypatch):
    """Alles ausser einem Video aus „Webseiten-Medien“ lehnt die storage-api mit 422 ab; der Code steht in der Meldung."""
    welt["als"](PRIVAT)
    welt["antwort"] = httpx.Response(422, json={"detail": {"error": "nope", "code": "privat_konto_unverschluesselt"}})
    monkeypatch.setattr(welt["server"], "_fetch_json", welt["echtes_fetch_json"])
    with pytest.raises(RuntimeError, match="Upstream 422 .*privat_konto_unverschluesselt"):
        _ausfuehren(welt["server"].storage_assets_register_reference(path="/srv/opencloud-views/kunde/vertrag.pdf"))
    assert len(_uploads(welt)) == 1


def test_rueckfall_in_call_storage_upload(welt):
    welt["als"](PRIVAT)
    with pytest.raises(ValueError, match="privat_konto_unverschluesselt"):
        _ausfuehren(welt["server"].call_storage_upload(PNG, "export.csv", form_fields={"private": "true"}))
    assert _uploads(welt) == []


def test_llmtime_privat_abgelehnt_ohne_anfrage(welt):
    welt["als"](PRIVAT)
    with pytest.raises(Exception, match="privat_konto"):
        _ausfuehren(welt["server"].llmtime_mcp.call_tool("items_list", {"projekt": "cloud-api"}))
    assert welt["json"] == []


# -- offene Agenten wie bisher -----------------------------------------------------------------------------

def test_offener_agent_wie_bisher(welt):
    welt["als"](OFFEN)
    _ausfuehren(welt["server"].storage_assets_upload(file_base64=base64.b64encode(PNG).decode(), filename="a.png"))
    (up,) = _uploads(welt)
    assert not _verschluesselt(up)
    _ausfuehren(welt["server"].llmtime_mcp.call_tool("items_list", {"projekt": "cloud-api"}))
    assert any("/items" in u for _, u, _ in welt["json"])


# -- Quellen: Claim und auth-api ---------------------------------------------------------------------------

def test_claim_privat_reicht_ohne_abfrage(welt):
    welt["als"](OFFEN, claim=True)
    _ausfuehren(welt["server"].storage_assets_upload(file_base64=base64.b64encode(PNG).decode(), filename="a.png"))
    assert _verschluesselt(_uploads(welt)[0]) and welt["abrufe"] == []


def _pruefung(live, zeit):
    import privat_agent

    async def _abruf(name, token):
        if live["fehler"]:
            raise privat_agent.AbfrageFehlgeschlagen("Timeout")
        return live[name]
    return privat_agent.PrivatPruefung(abruf=_abruf, uhr=lambda: zeit[0], ttl_s=60, notstand_s=900)


def test_ausfall_gelernter_privat_stand_haelt_unbefristet():
    """Cloud-Security M1a: Abschalten geht nur an der auth-api selbst, also nicht, waehrend sie ausfaellt."""
    zeit, live = [0.0], {PRIVAT: True, OFFEN: False, "fehler": False}
    p = _pruefung(live, zeit)
    assert _ausfuehren(p.ist_privat(agent=PRIVAT, token="t", claim=False)) is True
    live["fehler"] = True
    for t in (300, 1000, 86400 * 7):
        zeit[0] = t
        assert _ausfuehren(p.ist_privat(agent=PRIVAT, token="t", claim=False)) is True


def test_ausfall_nicht_privat_bis_notstand_dann_ungeklaert():
    zeit, live = [0.0], {PRIVAT: True, OFFEN: False, "fehler": False}
    p = _pruefung(live, zeit)
    assert _ausfuehren(p.ist_privat(agent=OFFEN, token="t", claim=False)) is False
    live["fehler"] = True
    zeit[0] = 300
    assert _ausfuehren(p.ist_privat(agent=OFFEN, token="t", claim=False)) is False
    zeit[0] = 1000
    assert _ausfuehren(p.ist_privat(agent=OFFEN, token="t", claim=False)) is None
    assert _ausfuehren(p.ist_privat(agent="Neu", token="t", claim=False)) is None      # kalt: sofort ungeklaert
    assert _ausfuehren(p.ist_privat(agent="Neu", token="t", claim=True)) is True


def test_aufraeumen_behaelt_die_privaten():
    import privat_agent
    zeit, live = [0.0], {"fehler": False}
    p = _pruefung(live, zeit)
    live[PRIVAT] = True
    _ausfuehren(p.ist_privat(agent=PRIVAT, token="t", claim=False))
    for i in range(2001):
        live[f"a{i}"] = False
        _ausfuehren(p.ist_privat(agent=f"a{i}", token="t", claim=False))
    assert PRIVAT in p._stand and p._stand[PRIVAT][1] is True and len(p._stand) < 2001


def test_alte_auth_api_ohne_feld_heisst_nicht_privat(monkeypatch):
    """N1: eine auth-api vor 6701/I3 liefert die Zeile ohne `privat`; das ist kein Ausfall."""
    import privat_agent
    echt = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: echt(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"name": OFFEN, "tenant_id": "t"})), **kw))
    assert _ausfuehren(privat_agent._abruf_auth_api(OFFEN, "t")) is False


def test_llmtime_bei_ungeklaertem_status_abgelehnt_storage_nicht(welt):
    """Cloud-Security M1b: hinter LLM-TIME prueft niemand; dort fail-closed. Storage-Wege fallen auf den Claim,
    die storage-api prueft selbst (N1)."""
    welt["fehler"] = True
    welt["als"](OFFEN)
    with pytest.raises(Exception, match="privat_status_unbekannt"):
        _ausfuehren(welt["server"].llmtime_mcp.call_tool("items_list", {"projekt": "cloud-api"}))
    assert welt["json"] == []
    _ausfuehren(welt["server"].storage_assets_upload(file_base64=base64.b64encode(PNG).decode(), filename="a.png"))
    assert len(_uploads(welt)) == 1 and not _verschluesselt(_uploads(welt)[0])


def test_ohne_agent_kein_abruf():
    import privat_agent
    gerufen = []

    async def _abruf(name, token):
        gerufen.append(name)
        return True
    p = privat_agent.PrivatPruefung(abruf=_abruf)
    assert _ausfuehren(p.ist_privat(agent="", token="t", claim=False)) is False and gerufen == []
