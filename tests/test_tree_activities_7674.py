"""Tree-Werkzeuge fuer Taetigkeiten je Tag (#7674): richtiger Aufruf an die tree-api."""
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


def test_list_gibt_nur_gesetzte_filter_weiter(aufrufe):
    _rufe("activities_list", project_id=5)
    _rufe("activities_list", project_id=5, node_id=199, von="2026-09-01", bis="2026-12-19")
    assert aufrufe == [
        ("GET", "/api/v1/projects/5/activities", {}, None),
        ("GET", "/api/v1/projects/5/activities", {"node_id": 199, "von": "2026-09-01", "bis": "2026-12-19"}, None),
    ]


def test_add_schickt_die_eintraege_als_sammelaufruf(aufrufe):
    eintrag = {"node_id": 200, "date": "2026-11-12", "title": "Kern geprüft",
               "evidence": [{"repo": "o/r", "commits": ["f3153ca"]}], "agent_hours": 0.76}
    _rufe("activities_add", project_id=5, activities=[eintrag])
    assert aufrufe == [("POST", "/api/v1/projects/5/activities", None, {"activities": [eintrag]})]
