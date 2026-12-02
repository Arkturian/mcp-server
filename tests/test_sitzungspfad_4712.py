"""#4712 (Cloud-Security, Projekt 36, 6682/I4): Sitzungswerkzeuge der cloud_mcp wie #3695 und PR #46.

M1: Jeder Wert im Pfad ist genau EIN Segment (`_sitzung_pfad`, `_seg`). Mit "Ziel/suspend?" oder "../x?" im Namen
    trafen die alten Werkzeuge eine andere Route der cloud-api (der angehaengte Teil wurde zum Query-String) und
    umgingen so die Werkzeugsperre des Gateways (`_werkzeug_erlaubt`). Namen mit Leerzeichen gingen nicht.
M2: self_restart startet fuer einen Agenten nur ihn selbst, wie session_rename.
N1: Ein HTTP-Fehler der cloud-api kommt als {status, ...Grund} zurueck, nicht als Ausnahme ohne Rumpf.
Ohne cloud-api: call_cloud_api ist eine Attrappe.
"""
import asyncio
import os
from unittest.mock import AsyncMock, patch

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402

BOESE = "Ziel/suspend?"
KODIERT = "Ziel%2Fsuspend%3F"


def _rufen(werkzeug, *args, ich="Cloud-worker2", ist_agent=True, aufruf=None, **kw):
    t = auth._current_agent_name.set(ich), auth._current_is_agent.set(ist_agent)
    try:
        with patch.object(server, "call_cloud_api",
                          new=aufruf or AsyncMock(return_value={"status": "ok"})) as call:
            out = asyncio.run(getattr(server, werkzeug)(*args, **kw))
    finally:
        auth._current_agent_name.reset(t[0])
        auth._current_is_agent.reset(t[1])
    return out, call


def _fehler(status, rumpf):
    """#4812: so wie `_fetch_json` es wirft -- RuntimeError mit der httpx-Antwort als Ursache (vorher hier faelschlich
    ein direktes HTTPStatusError; der echte Weg wurde deshalb nie geprueft)."""
    req = httpx.Request("POST", "http://cloud.invalid/x")
    resp = httpx.Response(status, json=rumpf, request=req)
    fehler = RuntimeError(f"Upstream {status} from POST {req.url}")
    fehler.__cause__ = httpx.HTTPStatusError(str(status), request=req, response=resp)
    return AsyncMock(side_effect=fehler)


# ── M1: Pfadsegment ──────────────────────────────────────────────────────────

SITZUNG = [  # (werkzeug, args, kw, methode, pfad)
    ("cloud_clone_session", (BOESE, "Neu"), {}, "POST", f"/api/sessions/{KODIERT}/clone"),
    ("cloud_session_set_project", (BOESE,), {"project_id": "p1"}, "PUT", f"/api/sessions/{KODIERT}/project"),
    ("cloud_session_set_assignment", (BOESE,), {"role": "developer"}, "POST", f"/api/sessions/{KODIERT}/zuordnung"),
    ("cloud_session_lifecycle", (BOESE,), {}, "GET", f"/api/sessions/{KODIERT}/lifecycle"),
    ("cloud_session_config", (BOESE,), {"effort": "low"}, "PATCH", f"/api/sessions/{KODIERT}/config"),
    ("cloud_session_mcp_servers", (BOESE,), {}, "GET", f"/api/sessions/{KODIERT}/mcp-servers"),
    ("cloud_session_set_mcp_servers", (BOESE, ["cloud"]), {}, "PUT", f"/api/sessions/{KODIERT}/mcp-servers"),
    ("cloud_session_restart", (BOESE,), {}, "POST", f"/api/sessions/{KODIERT}/restart"),
    ("cloud_set_status", (BOESE, "done"), {}, "POST", f"/api/agents/{KODIERT}/status"),
    ("cloud_get_status", (BOESE,), {}, "GET", f"/api/agents/{KODIERT}/status"),
    ("cloud_turn_initiator", (BOESE,), {}, "GET", f"/api/sessions/{KODIERT}/initiator"),
    ("cloud_read_session", (BOESE,), {}, "GET", f"/api/agents/read/{KODIERT}"),
    ("cloud_read_history", ("Cloud-worker2", BOESE), {}, "GET", f"/api/sessions/{KODIERT}/history"),
    ("cloud_history_export", ("Cloud-worker2", BOESE), {}, "GET", f"/api/sessions/{KODIERT}/history/export"),
    ("cloud_history_activity", ("Cloud-worker2", BOESE), {}, "GET", f"/api/sessions/{KODIERT}/history/activity"),
    ("cloud_inbox", (BOESE,), {}, "GET", f"/api/agents/inbox/{KODIERT}"),
    ("cloud_browser_ergebnis", (BOESE,), {}, "GET", f"/api/browser/requests/{KODIERT}"),
    ("cloud_geraet_ergebnis", (BOESE,), {}, "GET", f"/api/agents/self/geraet-aufrufe/{KODIERT}"),
    ("cloud_delete_pool", (BOESE,), {}, "DELETE", f"/api/pools/{KODIERT}"),
    ("cloud_pool_config", (BOESE,), {"size": 2}, "PATCH", f"/api/pools/{KODIERT}/config"),
    ("cloud_acquire_pool", (BOESE,), {}, "POST", f"/api/pools/{KODIERT}/acquire"),
    ("cloud_release_pool", (BOESE, "../inst?"), {}, "POST", f"/api/pools/{KODIERT}/release/..%2Finst%3F"),
    ("cloud_pool_get_collection_subscriptions", (BOESE,), {}, "GET",
     f"/api/pools/{KODIERT}/collection-subscriptions"),
    ("cloud_pool_set_collection_subscriptions", (BOESE, [1]), {}, "POST",
     f"/api/pools/{KODIERT}/collection-subscriptions"),
    ("cloud_agent_projects_update", ("../konfig-sammel?",), {"name": "x"}, "PATCH",
     "/api/projects/..%2Fkonfig-sammel%3F"),
]


@pytest.mark.parametrize("werkzeug, args, kw, methode, pfad", SITZUNG, ids=[s[0] for s in SITZUNG])
def test_wert_bleibt_ein_pfadsegment(werkzeug, args, kw, methode, pfad):
    """Gegenprobe: am alten Stand ging "/api/sessions/Ziel/suspend?/restart" hinaus, also POST .../Ziel/suspend."""
    _, call = _rufen(werkzeug, *args, ist_agent=False, **kw)
    assert call.await_args.args[:2] == (methode, pfad)


def test_self_restart_eigener_name_mit_leerzeichen():
    _, call = _rufen("cloud_self_restart", "Mein Agent", ich="Mein Agent")
    assert call.await_args.args[:2] == ("POST", "/api/sessions/Mein%20Agent/restart")


def test_session_rename_mit_leerzeichen_im_eigenen_namen():
    _, call = _rufen("cloud_session_rename", "Mein Agent", "Neu", ich="Mein Agent")
    assert call.await_args.args[:2] == ("POST", "/api/sessions/Mein%20Agent/rename")
    assert call.await_args.kwargs["timeout"] == 240.0


def test_projekt_nach_create_und_clone_als_pfadsegment():
    _, call = _rufen("cloud_create_session", "a/b?", ist_agent=False, project_id="p1")
    assert [c.args[:2] for c in call.await_args_list] == [("POST", "/api/sessions"),
                                                          ("PUT", "/api/sessions/a%2Fb%3F/project")]


# ── M2: self_restart nur fuer sich selbst ────────────────────────────────────

@pytest.mark.parametrize("ziel", ["Fremd", "cloud-worker2", "Cloud-worker2/suspend?", ""])
def test_self_restart_fuer_fremden_namen_ohne_aufruf(ziel):
    """Gegenprobe: am alten Stand ging POST /api/sessions/Fremd/restart hinaus."""
    out, call = _rufen("cloud_self_restart", ziel)
    assert out["error"] == "nur_eigener_name" and call.await_count == 0


def test_self_restart_eigener_name_und_mensch_gehen():
    out, call = _rufen("cloud_self_restart", "Cloud-worker2")
    assert call.await_args.args[:2] == ("POST", "/api/sessions/Cloud-worker2/restart") and out == {"status": "ok"}
    _, call = _rufen("cloud_self_restart", "Irgendwer", ich="", ist_agent=False)
    assert call.await_args.args[:2] == ("POST", "/api/sessions/Irgendwer/restart")


# ── N1: Fehler mit Status und Grund ──────────────────────────────────────────

FEHLER = [  # (werkzeug, args, kw)
    ("cloud_create_session", ("Neu",), {}),
    ("cloud_clone_session", ("Alt", "Neu"), {}),
    ("cloud_self_restart", ("Cloud-worker2",), {}),
    ("cloud_session_restart", ("Lab-A",), {}),
    ("cloud_session_rename", ("Cloud-worker2", "Neu"), {}),
    ("cloud_session_config", ("Lab-A",), {"effort": "low"}),
    ("cloud_session_config_bulk", (), {"agents": ["Lab-A"], "effort": "low"}),
    ("cloud_session_mcp_servers", ("Lab-A",), {}),
    ("cloud_session_set_mcp_servers", ("Lab-A", ["cloud"]), {}),
    ("cloud_session_lifecycle", ("Lab-A",), {}),
    ("cloud_session_set_project", ("Lab-A",), {"project_id": "p1"}),
    ("cloud_agent_projects_update", ("p1",), {"name": "x"}),
    ("cloud_session_set_assignment", ("Lab-A",), {"role": "developer"}),
    ("cloud_session_delete", ("Lab-A",), {}),
]


@pytest.mark.parametrize("werkzeug, args, kw", FEHLER, ids=[f[0] for f in FEHLER])
def test_fehler_kommt_mit_status_und_grund(werkzeug, args, kw):
    """Gegenprobe: am alten Stand lief httpx.HTTPStatusError ohne Rumpf in FastMCP."""
    out, _ = _rufen(werkzeug, *args, aufruf=_fehler(403, {"detail": {"error": "recht_fehlt"}}), **kw)
    assert out == {"status": 403, "detail": {"error": "recht_fehlt"}}


def test_kein_projekt_nach_gescheitertem_clone():
    """Scheitert der Clone, wird kein Projekt gesetzt (sonst PUT .../Neu/project auf einen fremden Namen)."""
    out, call = _rufen("cloud_clone_session", "Alt", "Neu", project_id="p1",
                       aufruf=_fehler(409, {"error": "name_vergeben"}))
    assert out == {"status": 409, "error": "name_vergeben"} and call.await_count == 1
