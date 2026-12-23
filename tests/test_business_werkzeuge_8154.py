"""#8154: PDF holen, Buchung korrigieren, Kategorien; Texte ohne Daten des Betreibers."""
import asyncio
import hashlib
import json
import os
import re

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import privat_agent  # noqa: E402
import server  # noqa: E402

PDF = b"%PDF-1.7 erfunden"


def _rufe(werkzeug, argumente):
    return asyncio.run(server.business_mcp.call_tool(werkzeug, argumente))


def _mandant(monkeypatch, name="kunde"):
    monkeypatch.setattr(server, "BUSINESS_API_KEYS", {"kunde": "SCHLUESSEL-KUNDE", "andere": "SCHLUESSEL-ANDERE"})
    monkeypatch.setattr(server, "BUSINESS_API_BASE", "https://business.test")
    monkeypatch.setattr(auth, "current_caller_home_tenant", lambda: name)


@pytest.fixture
def anfragen(monkeypatch):
    gesehen = []

    async def _fetch(method, url, **kw):
        gesehen.append((method, url.removeprefix("https://business.test/api/v1"), kw.get("params"), kw.get("json_body")))
        return [] if method == "GET" else {"id": 1}
    monkeypatch.setattr(server, "_fetch_json", _fetch)
    _mandant(monkeypatch)
    return gesehen


def _abgelegt(grant_scope):
    return httpx.Response(200, json={"id": 4711, "file_url": "https://storage.example/geheim", "grant_scope": grant_scope})


@pytest.fixture
def welt(monkeypatch):
    """business-api und storage-api als MockTransport, der echte Weg dazwischen."""
    w = {"business": [], "storage": [], "ablage": _abgelegt("cloud-user:3,cloud-session:Beispiel"), "antwort": httpx.Response(
        200, content=PDF, headers={"content-disposition": 'inline; filename="HN-2026-001.pdf"'})}

    def senden(request):
        if request.url.host == "business.test":
            w["business"].append(request)
            if isinstance(w["antwort"], Exception):
                raise w["antwort"]
            return w["antwort"]
        w["storage"].append(request)
        if isinstance(w["ablage"], Exception):
            raise w["ablage"]
        return w["ablage"]

    async def nein():
        return False
    echt = httpx.AsyncClient
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echt(transport=httpx.MockTransport(senden), **kw))
    monkeypatch.setattr(privat_agent, "aufrufer_privat", nein)
    monkeypatch.setattr(auth, "besitzer_laden", nein)
    monkeypatch.setattr(auth, "current_caller_verified_agent", lambda: "Beispiel")
    monkeypatch.setattr(auth, "current_caller_besitzer", lambda: "besitzer@example.com")
    monkeypatch.setattr(server, "STORAGE_API_KEY", "test-only")
    _mandant(monkeypatch)
    return w


# --- PDF ---

def test_pdf_liegt_privat_im_storage_und_nur_die_nummer_kommt_zurueck(welt):
    r = asyncio.run(server.business_documents_pdf(7))
    anfrage, = welt["business"]
    assert (anfrage.method, str(anfrage.url)) == ("GET", "https://business.test/api/v1/documents/7/pdf")
    assert anfrage.headers["x-api-key"] == "SCHLUESSEL-KUNDE"
    ablage, = welt["storage"]
    rumpf = ablage.content
    assert PDF in rumpf and b'filename="HN-2026-001.pdf"' in rumpf
    for feld, wert in (("private", "true"), ("is_public", "false"), ("ai_mode", "none"), ("reuse_existing", "false")):
        assert f'name="{feld}"\r\n\r\n{wert}'.encode() in rumpf, feld
    assert server.storage_grant_scope_for("Beispiel").encode() in rumpf
    assert ablage.headers["x-caller-person"] == "besitzer@example.com"
    assert b"SCHLUESSEL" not in rumpf and "SCHLUESSEL" not in str(ablage.headers)
    assert (r["storage_id"], r["dateiname"], r["groesse_bytes"]) == (4711, "HN-2026-001.pdf", len(PDF))
    assert r["sha256"] == hashlib.sha256(PDF).hexdigest()
    assert r["gebunden_an"] == ["agent", "besitzer"]
    assert "geheim" not in str(r) and "%PDF" not in str(r)


def test_ohne_besitzer_wird_nichts_versprochen(welt, monkeypatch):
    monkeypatch.setattr(auth, "current_caller_besitzer", lambda: "")
    welt["ablage"] = _abgelegt("cloud-session:Beispiel")
    r = asyncio.run(server.business_documents_pdf(7))
    assert "x-caller-person" not in welt["storage"][0].headers
    assert r["gebunden_an"] == ["agent"] and "Besitzer sieht sie nicht" in r["hinweis"]


@pytest.mark.parametrize("bestaetigt", [None, "", "cloud-user:3", "cloud-session:Beispiel2"])
def test_ohne_bestaetigte_bindung_kein_erfolg(welt, bestaetigt):
    welt["ablage"] = _abgelegt(bestaetigt)
    with pytest.raises(RuntimeError, match="storage_bindung_fehlt, Datei 4711"):
        asyncio.run(server.business_documents_pdf(7))


def test_pdf_nimmt_den_schluessel_des_eigenen_mandanten(welt, monkeypatch):
    monkeypatch.setattr(auth, "current_caller_home_tenant", lambda: "andere")
    asyncio.run(server.business_documents_pdf(7))
    assert welt["business"][0].headers["x-api-key"] == "SCHLUESSEL-ANDERE"


@pytest.mark.parametrize("mandant", ["fremd", "", None])
def test_pdf_ohne_buchhaltung_fragt_niemanden(welt, monkeypatch, mandant):
    monkeypatch.setattr(auth, "current_caller_home_tenant", lambda: mandant)
    with pytest.raises(PermissionError, match="business_mandant_nicht_eingerichtet"):
        asyncio.run(server.business_documents_pdf(7))
    assert welt["business"] == welt["storage"] == []


def test_pdf_nur_fuer_agenten(welt, monkeypatch):
    monkeypatch.setattr(auth, "current_caller_verified_agent", lambda: "")
    with pytest.raises(ValueError, match="documents_pdf_requires_agent"):
        asyncio.run(server.business_documents_pdf(7))
    assert welt["business"] == welt["storage"] == []


GEHEIM = "Honorar Frau Test, https://business.test/intern"


@pytest.mark.parametrize("antwort, grund", [
    (httpx.Response(404, json={"detail": "Document not found"}), "documents_pdf: beleg_nicht_gefunden (404)"),
    (httpx.Response(404, json={"detail": {"error": "pdf_fehlt", "message": GEHEIM}}),
     "documents_pdf: pdf_fehlt (404), zuerst documents_regenerate_pdf aufrufen"),
    (httpx.Response(404, json={"detail": GEHEIM}), "documents_pdf: business-api antwortet mit HTTP 404"),
    (httpx.Response(503, json={"detail": GEHEIM}), "documents_pdf: business-api antwortet mit HTTP 503"),
    (httpx.Response(503, json={"detail": {"error": GEHEIM, "message": GEHEIM}}),
     "documents_pdf: business-api antwortet mit HTTP 503"),
    (httpx.Response(500, text=GEHEIM), "documents_pdf: business-api antwortet mit HTTP 500"),
    (httpx.Response(200, json={"ok": GEHEIM}), "documents_pdf: kein PDF in der Antwort der business-api"),
    (httpx.ConnectError(GEHEIM), "documents_pdf: business-api nicht erreichbar (ConnectError)"),
    (httpx.ReadTimeout(GEHEIM), "documents_pdf: business-api nicht erreichbar (ReadTimeout)"),
])
def test_absage_hat_festen_text_und_legt_nichts_ab(welt, caplog, antwort, grund):
    welt["antwort"] = antwort
    with pytest.raises(Exception) as exc:
        _rufe("documents_pdf", {"doc_id": 7})
    assert str(exc.value) == f"Error executing tool documents_pdf: {grund}"
    assert welt["storage"] == [] and "Frau Test" not in caplog.text


@pytest.mark.parametrize("ablage, grund", [
    (httpx.Response(503, text=GEHEIM), "documents_pdf: Ablage im Storage gescheitert (HTTP 503)"),
    (httpx.Response(422, json={"detail": GEHEIM}), "documents_pdf: Ablage im Storage gescheitert (HTTP 422)"),
    (httpx.ConnectError(GEHEIM), "documents_pdf: Storage nicht erreichbar (ConnectError)"),
])
def test_fehler_der_ablage_nennt_weder_adresse_noch_text(welt, caplog, ablage, grund):
    welt["ablage"] = ablage
    with pytest.raises(Exception) as exc:
        _rufe("documents_pdf", {"doc_id": 7})
    assert str(exc.value) == f"Error executing tool documents_pdf: {grund}"
    fehler = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert fehler and "Frau Test" not in caplog.text and "://" not in " ".join(fehler)


# --- Buchungen, Entwurf, Kategorien ---

@pytest.mark.parametrize("name, argumente, erwartet", [
    ("transactions_update", {"tx_id": 5, "category": "Reisekosten", "is_business": False},
     ("PATCH", "/transactions/5", None, {"category": "Reisekosten", "is_business": False})),
    ("transactions_update", {"tx_id": 5, "tx_date": "2026-11-03", "vat_rate": 0.0},
     ("PATCH", "/transactions/5", None, {"tx_date": "2026-11-03", "vat_rate": 0.0})),
    ("transactions_set_scope", {"is_business": False, "category": "Lebensmittel"},
     ("POST", "/transactions/bulk-set-scope", {"is_business": False, "category": "Lebensmittel"}, None)),
    ("transactions_set_scope", {"is_business": True, "import_batch_id": "S1"},
     ("POST", "/transactions/bulk-set-scope", {"is_business": True, "import_batch_id": "S1"}, None)),
    ("transactions_list", {"year": 2026, "month": 11, "is_business": False, "offset": 100},
     ("GET", "/transactions", {"year": 2026, "month": 11, "is_business": False, "limit": 100, "offset": 100}, None)),
    ("documents_update_draft", {"doc_id": 3, "notes": ""}, ("PATCH", "/documents/3", None, {"notes": ""})),
    ("categories_create", {"name": "Reise", "cat_type": "expense"},
     ("POST", "/categories", None, {"name": "Reise", "cat_type": "expense"})),
    ("categories_seed", {}, ("POST", "/categories/seed", None, None)),
])
def test_genau_die_genannten_felder_gehen_hinaus(anfragen, name, argumente, erwartet):
    _rufe(name, argumente)
    assert anfragen == [erwartet]


@pytest.mark.parametrize("name, argumente", [
    ("transactions_update", {"tx_id": 5}),
    ("transactions_set_scope", {"is_business": True}),
    ("transactions_set_scope", {"is_business": True, "category": ""}),
    ("transactions_list", {"month": 11}),
    ("categories_create", {"name": "Reise", "cat_type": "sonstiges"}),
])
def test_unvollstaendiges_geht_nicht_hinaus(anfragen, name, argumente):
    with pytest.raises(Exception):
        _rufe(name, argumente)
    assert anfragen == []


def test_betrag_und_bankverbindung_sind_nicht_aenderbar():
    ws = {t.name: t.inputSchema["properties"] for t in asyncio.run(server.business_mcp.list_tools())}
    assert "amount" not in ws["transactions_update"]
    assert set(ws["documents_update_draft"]) == {"doc_id", "notes"}


# --- Texte ---

BETREIBER = re.compile(r"(?i)\b(?:alex|popovic|arkturian|spread ?your ?wings|agentos)\b")


def test_texte_nennen_weder_betreiber_noch_seine_marken():
    funde = [t.name for t in asyncio.run(server.business_mcp.list_tools())
             if BETREIBER.search((t.description or "") + json.dumps(t.inputSchema, ensure_ascii=False))]
    assert funde == []
    leitfaden = asyncio.run(server.business_guide())
    assert BETREIBER.findall(leitfaden) == [] and "0% VAT default" not in leitfaden
