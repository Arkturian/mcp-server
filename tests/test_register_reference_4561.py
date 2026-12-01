"""#4561: assets_register_reference registers a file in place, private by default.

No network: _fetch_json is replaced, the form sent to storage-api is checked.
"""
import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")


def _capture(monkeypatch):
    import server
    calls = []

    async def _f(method, url, **kw):
        calls.append((method, url, kw))
        return {"id": 1, "reference_state": "ok"}
    monkeypatch.setattr(server, "_fetch_json", _f)
    return server, calls


def _als_agent(name):
    import auth
    return auth._current_agent_name.set(name), auth._current_is_agent.set(True)


def _zurueck(t):
    import auth
    auth._current_agent_name.reset(t[0])
    auth._current_is_agent.reset(t[1])


def test_reference_form_private_no_ai_no_public(monkeypatch):
    server, calls = _capture(monkeypatch)
    t = _als_agent("PI-Projektleitung")
    try:
        asyncio.run(server.storage_assets_register_reference(
            path="/Volumes/Daten/Projekte/OPPN83_Ilirija/Ablage/01_Vertrag.pdf", context="OPPN83"))
    finally:
        _zurueck(t)
    method, url, kw = calls[0]
    assert method == "POST" and url.endswith("/storage/upload")
    form = kw["form"]
    assert form["storage_mode"] == "reference"
    assert form["reference_path"] == "/Volumes/Daten/Projekte/OPPN83_Ilirija/Ablage/01_Vertrag.pdf"
    assert form["original_filename"] == "01_Vertrag.pdf"
    assert form["private"] == "true" and form["is_public"] == "false" and form["ai_mode"] == "none"
    assert form["grant_scope"] == "cloud-session:PI-Projektleitung"
    assert "files" not in kw, "no bytes travel: storage reads the file in place"
    assert kw["headers"]["X-API-KEY"] == server.STORAGE_API_KEY


@pytest.mark.parametrize("bad", ["", "relativ/datei.pdf", "../etc/passwd"])
def test_relative_path_refused_before_any_call(monkeypatch, bad):
    server, calls = _capture(monkeypatch)
    with pytest.raises(ValueError):
        asyncio.run(server.storage_assets_register_reference(path=bad))
    assert calls == []


def test_tool_is_registered():
    import server
    names = {t.name for t in asyncio.run(server.storage_mcp.list_tools())}
    assert "assets_register_reference" in names
