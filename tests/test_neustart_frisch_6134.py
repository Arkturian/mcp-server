"""#6134 (Beitrag 7161): self_restart und session_restart reichen `frisch` an POST /api/sessions/{name}/restart.

Ohne `frisch` geht wie bisher kein Rumpf hinaus: ein alter Knoten (RestartBody mit extra=forbid) bliebe sonst bei 422.
"""
import asyncio
import os
from unittest.mock import AsyncMock, patch

import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402


def _rufen(werkzeug, *args, ich="Release", **kw):
    t = auth._current_agent_name.set(ich), auth._current_is_agent.set(True)
    try:
        with patch.object(server, "call_cloud_api", new=AsyncMock(return_value={"status": "ok"})) as call:
            out = asyncio.run(getattr(server, werkzeug)(*args, **kw))
    finally:
        auth._current_agent_name.reset(t[0])
        auth._current_is_agent.reset(t[1])
    return out, call


@pytest.mark.parametrize("werkzeug", ["cloud_self_restart", "cloud_session_restart"])
def test_frisch_geht_als_rumpf_hinaus(werkzeug):
    _, call = _rufen(werkzeug, "Release", frisch=True)
    assert call.await_args.args[:2] == ("POST", "/api/sessions/Release/restart")
    assert call.await_args.kwargs.get("json_body") == {"frisch": True}


@pytest.mark.parametrize("werkzeug", ["cloud_self_restart", "cloud_session_restart"])
def test_ohne_frisch_kein_rumpf_wie_bisher(werkzeug):
    _, call = _rufen(werkzeug, "Release")
    assert call.await_args.args[:2] == ("POST", "/api/sessions/Release/restart")
    assert call.await_args.kwargs.get("json_body") is None


def test_self_restart_frisch_bleibt_auf_den_eigenen_namen_beschraenkt():
    out, call = _rufen("cloud_self_restart", "Fremd", frisch=True)
    assert out["error"] == "nur_eigener_name" and call.await_count == 0
