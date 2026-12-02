"""#4826: /health des Gateways probt storage ueber den Dienst, den Wissensgraphen eigens.

Fund 02.12. (hafner #4719, Cloud 037b5112): Auf Kundeninstanzen meldete `GET /health`
dauerhaft `storage: fehler`, weil die Probe `GET /storage/kg/stats` war. Ohne
OPENAI_API_KEY antwortet storage-api dort 500, obwohl der Dienst gesund ist.

Echter Pfad: ASGI-Anfrage `GET /health` an `server.app` (JWTAuthMiddleware, health_route,
health, _health_probes, call_storage_api, _fetch_json) -> httpx. Oben antwortet eine
nachgebaute storage-api je Pfad.

Gegenprobe gegen fae2f68: Kundeninstanz, Kern und Ausfall mit Schluessel sind dort rot
(storage haengt an kg/stats, storage_kg gibt es nicht). `test_dienst_aus_bleibt_fehler`
und `test_leere_antwort_anderer_dienste_bleibt` sind auf beiden Staenden gruen; sie
halten nur das Verhalten fest, das bleiben soll.
"""
import asyncio
import json
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402

STORAGE = "http://storage.test"
DIENST_GESUND = (200, {"status": "healthy", "service": "storage-api", "commit": "abc", "encryption_ready": False})
KG_STATS_OHNE_SCHLUESSEL = (500, {"detail": "Failed to get KG stats: Missing credentials. Please pass an `api_key`, "
                                            "or set the `OPENAI_API_KEY` environment variable."})
KG_GESUND = (200, {"status": "healthy", "total_embeddings": 418, "vector_store": "tenant_x_knowledge",
                   "openai_configured": True, "embedding_model": "text-embedding-3-large",
                   "vector_dimensions": 3072, "detail": None})
# Vertrag der storage-api ohne Schluessel (0686665, nach #4830 auch erreichbar)
KG_NICHT_EINGERICHTET = (200, {"status": "degraded", "total_embeddings": 0, "vector_store": "tenant_x_knowledge",
                               "openai_configured": False, "embedding_model": None, "vector_dimensions": None,
                               "detail": "OPENAI_API_KEY is not set — embeddings and semantic search are unavailable."})
# storage-api main f0a1a6e ohne Schluessel: der Import wirft vor dem Feld
KG_ABSTURZ_OHNE_FELD = (200, {"status": "unhealthy", "error": "Missing credentials … OPENAI_API_KEY"})
KG_KAPUTT_MIT_SCHLUESSEL = (200, {"status": "unhealthy", "error": "chroma: database is locked"})


async def _get(app, pfad: str):
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
             "path": pfad, "raw_path": pfad.encode(), "query_string": b"", "root_path": "",
             "headers": [(b"host", b"127.0.0.1:8080")], "client": ("127.0.0.1", 50000),
             "server": ("127.0.0.1", 8080)}
    gesendet, status, teile = [False], [], []

    async def receive():
        if not gesendet[0]:
            gesendet[0] = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg["type"] == "http.response.start":
            status.append(msg["status"])
        elif msg["type"] == "http.response.body":
            teile.append(msg.get("body", b""))
    await app(scope, receive, send)
    return status[0], json.loads(b"".join(teile))


@pytest.fixture
def gateway(monkeypatch):
    """rufe(antworten) -> (HTTP-Status, JSON von GET /health); rufe.oben: Pfade der Anfragen an storage-api."""
    monkeypatch.setattr(server, "STORAGE_API_BASE", STORAGE)
    monkeypatch.setattr(server, "ENABLED_MCPS", {"storage"})          # nur storage proben
    oben = []

    def rufe(antworten):
        monkeypatch.setattr(server, "_HEALTH_CACHE", {"bis": 0.0, "wert": None})

        def handler(request: httpx.Request) -> httpx.Response:
            pfad = request.url.path
            oben.append(pfad)
            if pfad not in antworten:
                return httpx.Response(404, json={"detail": "Not Found"})
            status, inhalt = antworten[pfad]
            return httpx.Response(status, json=inhalt)

        echt = httpx.AsyncClient

        def mit_attrappe(*a, **kw):
            kw["transport"] = httpx.MockTransport(handler)
            return echt(*a, **kw)
        monkeypatch.setattr(httpx, "AsyncClient", mit_attrappe)
        try:
            return asyncio.run(_get(server.app, "/health"))
        finally:
            monkeypatch.setattr(httpx, "AsyncClient", echt)

    rufe.oben = oben
    return rufe


def test_kundeninstanz_ohne_wissensgraph_ist_gesund(gateway):
    status, body = gateway({"/health": DIENST_GESUND, "/storage/kg/stats": KG_STATS_OHNE_SCHLUESSEL,
                            "/storage/kg/health": KG_NICHT_EINGERICHTET})
    assert (status, body) == (200, {"status": "healthy", "checks": {"storage": "ok"}})
    assert "/storage/kg/stats" not in gateway.oben                    # der Dienst wird nicht mehr ueber kg/stats geprobt
    assert "/health" in gateway.oben


def test_kern_mit_wissensgraph_prueft_beide(gateway):
    status, body = gateway({"/health": DIENST_GESUND, "/storage/kg/stats": (200, {"status": "ok"}),
                            "/storage/kg/health": KG_GESUND})
    assert (status, body) == (200, {"status": "healthy", "checks": {"storage": "ok", "storage_kg": "ok"}})


def test_wissensgraph_kaputt_wo_eingerichtet(gateway):
    status, body = gateway({"/health": DIENST_GESUND,
                            "/storage/kg/stats": (500, {"detail": "Failed to get KG stats: database is locked"}),
                            "/storage/kg/health": KG_KAPUTT_MIT_SCHLUESSEL})
    assert status == 207
    assert body == {"status": "degraded", "checks": {"storage": "ok", "storage_kg": "fehler"}}
    assert "locked" not in json.dumps(body)                           # oeffentlich ohne Fehlertext (#2893)


def test_alte_storage_api_ohne_feld_zaehlt_als_fehler(gateway):
    """Mischstand bis #4830: der Gateway raet nicht aus dem Fehlertext, dass der Schluessel fehlt."""
    status, body = gateway({"/health": DIENST_GESUND, "/storage/kg/stats": KG_STATS_OHNE_SCHLUESSEL,
                            "/storage/kg/health": KG_ABSTURZ_OHNE_FELD})
    assert status == 207
    assert body == {"status": "degraded", "checks": {"storage": "ok", "storage_kg": "fehler"}}


def test_dienst_aus_bleibt_fehler(gateway):
    status, body = gateway({"/health": (503, {"detail": "down"}), "/storage/kg/stats": (503, {"detail": "down"}),
                            "/storage/kg/health": (503, {"detail": "down"})})
    assert status == 207
    assert body["status"] == "degraded" and body["checks"]["storage"] == "fehler"


def test_leere_antwort_anderer_dienste_bleibt(monkeypatch):
    """Nur der ausdrueckliche Marker laesst eine Probe aus, nicht None."""
    async def leer():
        return None
    monkeypatch.setattr(server, "_health_probes", lambda: [("tree", "tree", leer)])
    assert asyncio.run(server.health()) == {"status": "healthy", "tree": None}
