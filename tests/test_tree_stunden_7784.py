"""Tree-Werkzeuge fuer Anteile und Stunden (#7784): richtiger Aufruf an die tree-api, richtige Stufe."""
import asyncio
import os

import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402


@pytest.fixture()
def aufrufe(monkeypatch):
    liste = []

    async def fake(method, url, **kw):
        liste.append((method, url.removeprefix(server.TREE_API_BASE), kw.get("params"), kw.get("json_body")))
        return {"ok": True}
    monkeypatch.setattr(server, "_fetch_json", fake)
    return liste


def _rufe(name, **args):
    return asyncio.run(server.tree_mcp._tool_manager.get_tool(name).fn(**args))


def test_update_schickt_nur_die_aenderungen(aufrufe):
    _rufe("activities_update", activity_id=37, changes={"aufgabe": "Oberfläche", "anteil": 12.5})
    _rufe("activities_update", activity_id=38, changes={"anteil": None})
    assert aufrufe == [
        ("PATCH", "/api/v1/activities/37", None, {"aufgabe": "Oberfläche", "anteil": 12.5}),
        ("PATCH", "/api/v1/activities/38", None, {"anteil": None}),
    ]


def test_festschreiben_bis_einschliesslich(aufrufe):
    _rufe("anteile_festschreiben", project_id=5, bis="2026-12-31")
    assert aufrufe == [("POST", "/api/v1/projects/5/activities/anteile/festschreiben", {"bis": "2026-12-31"}, None)]


def test_stunden_list_nur_gesetzte_filter(aufrufe):
    _rufe("stunden_list", project_id=5)
    _rufe("stunden_list", project_id=5, von="2026-12-01", bis="2026-12-31", person="a@example.com")
    assert aufrufe == [
        ("GET", "/api/v1/projects/5/stunden", {}, None),
        ("GET", "/api/v1/projects/5/stunden", {"von": "2026-12-01", "bis": "2026-12-31", "person": "a@example.com"},
         None),
    ]


def test_stufen():
    """Lesen der Stunden: read (tree-api entscheidet je Person); Anteile ändern und festschreiben: status."""
    st = server.TREE_WERKZEUG_STUFEN
    assert st["stunden_list"] == "read"
    assert st["activities_update"] == "status" and st["anteile_festschreiben"] == "status"
    registered = {t.name for t in server.tree_mcp._tool_manager.list_tools()}
    assert {"stunden_list", "activities_update", "anteile_festschreiben"} <= registered
    assert registered <= set(st), registered - set(st)


def test_stunden_regel_lesen_und_setzen(aufrufe):
    regel = {"anteil": 0.45, "projekte": ["repo-x"], "wurzeln": [11, 12], "ausgeschlossen": ["abc1234"]}
    _rufe("stunden_regel", project_id=5)
    _rufe("stunden_regel_setzen", project_id=5, regel=regel)
    _rufe("stunden_regel_setzen", project_id=5, regel=None)
    assert aufrufe == [
        ("GET", "/api/v1/projects/5/stunden/regel", None, None),
        ("PUT", "/api/v1/projects/5/stunden/regel", None, {"regel": regel}),
        ("PUT", "/api/v1/projects/5/stunden/regel", None, {"regel": None}),
    ]


def test_stufen_regel():
    """Regel lesen: read; setzen: status, wie Anteile festschreiben (tree-api prüft Besitzer bzw. PM)."""
    st = server.TREE_WERKZEUG_STUFEN
    assert st["stunden_regel"] == "read" and st["stunden_regel_setzen"] == "status"


def test_commits_offen(aufrufe):
    _rufe("commits_offen", project_id=5)
    _rufe("commits_offen", project_id=5, von="2026-12-01", bis="2026-12-31")
    assert aufrufe == [
        ("GET", "/api/v1/projects/5/commits/offen", {}, None),
        ("GET", "/api/v1/projects/5/commits/offen", {"von": "2026-12-01", "bis": "2026-12-31"}, None)]
    assert server.TREE_WERKZEUG_STUFEN["commits_offen"] == "read"
