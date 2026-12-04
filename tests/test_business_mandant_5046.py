"""#5046: Das business-Gateway wählt den Buchhaltungs-Mandanten nach dem Aufrufer.

business-api bindet den Mandanten an den Schlüssel. Bisher nahm das Gateway für
jeden Aufrufer denselben Schlüssel, also landete jeder in derselben Buchhaltung.
Jetzt gilt der Schlüssel zum geprüften Heimat-Mandanten (`tenant`-Claim, #3811)
aus ``BUSINESS_API_KEYS``. Ohne Eintrag geht keine Anfrage hinaus.
"""
import asyncio
import logging
import os

import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402

SCHLUESSEL = {"alpha": "KEY-ALPHA", "beta": "KEY-BETA"}


@pytest.fixture
def anfragen(monkeypatch):
    gesehen = []

    async def _fetch(method, url, **kw):
        gesehen.append({"method": method, "url": url, **kw})
        return {"ok": 1}
    monkeypatch.setattr(server, "_fetch_json", _fetch)
    monkeypatch.setattr(server, "BUSINESS_API_BASE", "https://business.test")
    monkeypatch.setattr(server, "BUSINESS_API_KEYS", dict(SCHLUESSEL), raising=False)
    return gesehen


def _mandant(monkeypatch, mandant, agent="Buchhalter", jwt="a.b.c"):
    monkeypatch.setattr(auth, "current_caller_home_tenant", lambda: mandant)
    monkeypatch.setattr(auth, "current_caller_verified_agent", lambda: agent)
    monkeypatch.setattr(auth, "current_caller_jwt", lambda: jwt)


@pytest.mark.parametrize("mandant,schluessel", [("alpha", "KEY-ALPHA"), ("beta", "KEY-BETA")])
def test_schluessel_folgt_dem_heimat_mandanten(anfragen, monkeypatch, mandant, schluessel):
    _mandant(monkeypatch, mandant)
    asyncio.run(server.call_business_api("GET", "/api/v1/clients"))
    assert anfragen[0]["headers"]["X-API-Key"] == schluessel


@pytest.mark.parametrize("mandant", ["gamma", "", "Alpha"])
def test_ohne_eintrag_geht_keine_anfrage_hinaus(anfragen, monkeypatch, mandant):
    _mandant(monkeypatch, mandant)
    with pytest.raises(PermissionError, match="business_mandant_nicht_eingerichtet"):
        asyncio.run(server.call_business_api("GET", "/api/v1/clients"))
    assert anfragen == []


def test_werkzeug_eines_fremden_mandanten_bekommt_einen_fehler(anfragen, monkeypatch):
    _mandant(monkeypatch, "gamma")
    with pytest.raises(Exception, match="business_mandant_nicht_eingerichtet"):
        asyncio.run(server.business_mcp.call_tool("clients_list", {}))
    assert anfragen == []


def test_extra_kopfzeilen_ueberschreiben_den_schluessel_nicht(anfragen, monkeypatch):
    _mandant(monkeypatch, "alpha")
    asyncio.run(server.call_business_api(
        "GET", "/api/v1/clients", extra_headers={"x-api-key": "KEY-BETA", "X-API-Key": "KEY-BETA"}))
    kopf = anfragen[0]["headers"]
    assert [v for k, v in kopf.items() if k.lower() == "x-api-key"] == ["KEY-ALPHA"]


def test_agent_token_nur_beim_eigenen_mandanten(anfragen, monkeypatch):
    _mandant(monkeypatch, "beta", agent="Buchhalter", jwt="t.o.k")
    asyncio.run(server.business_mcp.call_tool("documents_send", {"doc_id": 7}))
    kopf = anfragen[0]["headers"]
    assert kopf["X-Agent-Token"] == "t.o.k" and kopf["X-API-Key"] == "KEY-BETA"


def test_health_braucht_keinen_mandanten(anfragen, monkeypatch):
    _mandant(monkeypatch, "")
    asyncio.run(server.business_service_health())
    assert anfragen[0]["url"] == "https://business.test/health"
    assert not any(k.lower() == "x-api-key" for k in anfragen[0]["headers"])


@pytest.mark.parametrize("roh,erwartet", [
    ('{"alpha": "K1", "beta": " K2 "}', {"alpha": "K1", "beta": "K2"}),
    ("", {}),
    ("   ", {}),
    ("kein json", {}),
    ('["alpha", "K1"]', {}),
    ('{"Alpha": "K1", "be ta": "K2", "gamma": "", "delta": 5, "ok": "K3"}', {"ok": "K3"}),
])
def test_zuordnung_lesen(roh, erwartet):
    assert server._business_schluessel_lesen(roh) == erwartet


def test_ungueltiges_wird_gemeldet_ohne_schluessel_im_log(caplog):
    with caplog.at_level(logging.ERROR, logger="arkturian-mcp"):
        server._business_schluessel_lesen('{"Alpha": "GEHEIM-1"}')
        server._business_schluessel_lesen("kein json GEHEIM-2")
    text = caplog.text
    assert "BUSINESS_API_KEYS" in text
    assert "GEHEIM" not in text


def test_kein_einzelschluessel_mehr():
    assert not hasattr(server, "BUSINESS_API_KEY")
