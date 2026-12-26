"""#8342: Der Server `review` ist aus dem Gateway entfernt. Der Dienst dahinter, die review-api, ist seit dem 23.12.2026 abgeschaltet
(#2985, Auftrag Cloud 44312). Seine acht Werkzeuge liefen ins Leere, und das Gateway hielt einen Schluessel fuer ihn.

Gegenprobe: Am Stand davor fuehrt `_all_mcps()` review, /review ist eingehaengt, und das Modul haelt REVIEW_API_KEY."""
import os

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

from starlette.testclient import TestClient  # noqa: E402

import auth  # noqa: E402
import server  # noqa: E402


def test_kein_review_server_mehr():
    assert "review" not in [name for name, _stack, _mcp in server._all_mcps()]
    assert not any(getattr(r, "path", "").rstrip("/") == "/review" for r in server.app.routes)
    for name in ("review_mcp", "REVIEW_API_BASE", "REVIEW_API_KEY", "REVIEW_PATH", "call_review_api"):
        assert not hasattr(server, name), name
    assert "review" not in auth._HAUPTSCHLUESSEL_SERVER.split(",")


def test_kataloge_nennen_ihn_nicht():
    """Welche Server da sind, bestimmt MCP_SERVERS (im Dev Branch CI nur `comm`). Leer duerfen die Kataloge nie sein."""
    c = TestClient(server.app)                       # ohne `with`, siehe test_ohne_codepilot_7303
    uebersicht = c.get("/").json()["servers"]
    assert uebersicht and "review" not in uebersicht
    katalog = c.get("/.well-known/mcp.json").json()["mcpServers"]
    assert katalog and "review" not in katalog
    assert not [k for k, v in katalog.items() if "/review" in v.get("url", "")]


def test_die_uebrigen_server_sind_noch_da():
    """Beim Herausnehmen eines Blocks faellt leicht der Nachbar mit weg."""
    namen = {name for name, _stack, _mcp in server._all_mcps()}
    assert {"log", "tarot", "story", "knowledge", "issue", "cloud", "content", "storage", "newsletter"} <= namen
    assert callable(server.call_cloud_api) and callable(server.call_log_api)
