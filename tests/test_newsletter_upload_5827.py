"""#5827: import_stage holt die Datei mit der Freigabe des Aufrufers beim eigenen Storage
(nie beim Host aus dem Link, ohne Schlüssel) und gibt den JWT nur an die newsletter-api."""
import asyncio
import os
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

ECHT = httpx.AsyncClient
XLSX = b"PK\x03\x04" + b"x" * 200
PFAD = "/api/v1/admin/tenants/hafner/lists/newsletter/imports/stage"


@pytest.fixture
def als_agent():
    import auth
    t = auth._current_agent_name.set("Steward"), auth._current_is_agent.set(True)
    yield
    auth._current_agent_name.reset(t[0])
    auth._current_is_agent.reset(t[1])


def _setup(monkeypatch, *, datei, storage=None, api=None, limit=None):
    import server
    monkeypatch.setattr(server, "STORAGE_API_BASE", "http://127.0.0.1:8002")
    monkeypatch.setattr(server, "NEWSLETTER_API_BASE", "http://127.0.0.1:8123")
    monkeypatch.setattr(server, "_caller_auth_headers", lambda *a: {"Authorization": "Bearer agent-jwt"})
    if limit is not None:
        monkeypatch.setattr(server, "_NEWSLETTER_UPLOAD_MAX", limit)
    anfragen = []

    async def _download(storage_id):
        return datei

    def _handler(request):
        anfragen.append(request)
        if request.url.port == 8002:
            return storage or httpx.Response(200, content=XLSX)
        return api or httpx.Response(201, json={"id": "b1", "status": "staged", "summary": {"to_activate": 2}})

    monkeypatch.setattr(server, "storage_assets_download", _download)
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: ECHT(transport=httpx.MockTransport(_handler), **kw))
    return server, anfragen


def _lauf(server):
    return asyncio.run(server.call_newsletter_upload(
        PFAD, storage_id=7, data={"spec": "{}", "source_reference": "x"}))


OEFFENTLICH = "https://hafner.example/svc/storage/storage/media/7?exp=1&kid=k&sig=s"


def test_datei_kommt_vom_eigenen_storage_ohne_schluessel(monkeypatch, als_agent):
    server, anfragen = _setup(monkeypatch, datei={"url": OEFFENTLICH, "filename": "Liste.xlsx", "size": 204})
    r = _lauf(server)
    assert r["status"] == "staged"
    storage, api = anfragen
    assert storage.url.host == "127.0.0.1" and storage.url.port == 8002
    assert storage.url.path == "/storage/media/7" and storage.url.params["sig"] == "s"
    assert "authorization" not in storage.headers and "x-api-key" not in storage.headers
    assert api.url.port == 8123 and api.url.path == PFAD
    assert api.headers["authorization"] == "Bearer agent-jwt"
    assert b"Liste.xlsx" in api.content and XLSX in api.content


def test_ohne_freigabe_wird_nichts_geholt(monkeypatch, als_agent):
    server, anfragen = _setup(monkeypatch, datei={"id": 7, "error": "not_granted"})
    assert _lauf(server) == {"error": "not_granted", "storage_id": 7}
    assert anfragen == []


def test_fremder_link_wird_nicht_geholt(monkeypatch, als_agent):
    server, anfragen = _setup(monkeypatch, datei={"url": "https://x/storage/media/8?sig=s", "size": 10})
    assert _lauf(server)["error"] == "unexpected_media_url"
    assert anfragen == []


def test_zu_gross_laut_metadaten_und_beim_lesen(monkeypatch, als_agent):
    server, anfragen = _setup(monkeypatch, datei={"url": OEFFENTLICH, "size": 500}, limit=100)
    assert _lauf(server)["error"] == "file_too_large"
    assert anfragen == []
    server, anfragen = _setup(monkeypatch, datei={"url": OEFFENTLICH, "size": None}, limit=100)
    assert _lauf(server)["error"] == "file_too_large"
    assert [a.url.port for a in anfragen] == [8002]   # newsletter-api bekommt nichts


def test_fehler_ohne_json_geht_nicht_roh_weiter(monkeypatch, als_agent):
    server, _ = _setup(monkeypatch, datei={"url": OEFFENTLICH, "size": 204},
                       api=httpx.Response(502, text="<html>leser@example.org</html>"))
    r = _lauf(server)
    assert r == {"error": "http_502", "detail": None}
