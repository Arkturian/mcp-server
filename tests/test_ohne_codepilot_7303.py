"""#7303: Der Server `codepilot` ist aus dem Gateway entfernt (Entscheidung Cloud 17.12.2026).

Seine Werkzeuge waren tot: create_change_request, list_projects und ask_supervisor zielten auf
localhost:8201 am Hub, wo seit dem Umzug von codepilot-api an den Kern (09.06.) nichts lauscht, mit einem
seit 07.01. abgelaufenen ADMIN-Token. notify_human und ask_human gibt es gleich am Server `comm`.

Gegenprobe: Am Stand davor fuehrt `_all_mcps()` codepilot, der Pfad /codepilot ist eingehaengt, beide
Kataloge nennen ihn, und das Modul haelt CODEPILOT_API_TOKEN.
"""
import os

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

from starlette.testclient import TestClient  # noqa: E402

import auth  # noqa: E402
import server  # noqa: E402


def test_kein_codepilot_server_mehr():
    assert "codepilot" not in [name for name, _stack, _mcp in server._all_mcps()]
    assert not hasattr(server, "codepilot_mcp")
    assert not any(getattr(r, "path", "").rstrip("/") == "/codepilot" for r in server.app.routes)


def test_kein_codepilot_zugang_im_modul():
    for name in ("CODEPILOT_API_BASE", "CODEPILOT_API_TOKEN", "call_codepilot_api"):
        assert not hasattr(server, name), name


def test_kataloge_nennen_codepilot_nicht():
    # Ohne `with`: kein Lebenszyklus der App. Die Sitzungsverwalter laufen je Instanz nur einmal, ein Start hier
    # liesse spaetere Tests mit eigenem Start scheitern (test_ohne_get_strom_4646).
    c = TestClient(server.app)
    for pfad in ("/", "/.well-known/mcp.json"):
        r = c.get(pfad)
        assert r.status_code == 200, pfad
        assert "codepilot" not in r.text.lower(), pfad


def test_comm_behaelt_die_menschen_werkzeuge():
    namen = {t.name for t in server.comm_mcp._tool_manager.list_tools()}
    assert {"notify_human", "ask_human"} <= namen


def test_vorgabe_hauptschluessel_ohne_codepilot():
    assert "codepilot" not in auth._HAUPTSCHLUESSEL_SERVER.split(",")
