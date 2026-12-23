"""#4324 (Alex 29.11.): Grundfunktionen per MCP wie im Portal.

Acht Werkzeuge rufen genau die Route des Portals, mit dem JWT des Aufrufers: session_migrate,
session_stop_work, session_rewind, session_suspend, session_resume, session_wake, session_switch_agent,
session_rename_agent. Die Rechte entscheidet allein das Tor der cloud-api; das Werkzeug kodiert den Namen
als ein Pfadsegment, gibt HTTP-Fehler mit Grund zurueck und wirkt nie auf den aufrufenden Agenten selbst.
Dazu der Sperrtext fuer Werkzeuge mit ausdruecklichem Recht (#4106, 29.11.). Ohne cloud-api.
"""
import asyncio
import json
import os
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
from pruef_helfer import claims_fest  # noqa: E402
from rollensperre import GESPERRT, code  # noqa: E402
import server  # noqa: E402

NEU = ("session_migrate", "session_stop_work", "session_rewind", "session_suspend", "session_resume",
       "session_wake", "session_switch_agent", "session_rename_agent")


def _rufen(werkzeug, *args, ich="Cloud-worker2", ist_agent=True, antwort=None, **kw):
    t = auth._current_agent_name.set(ich), auth._current_is_agent.set(ist_agent)
    try:
        with patch.object(server, "call_cloud_api",
                          new=AsyncMock(return_value={"status": "ok"} if antwort is None else antwort)) as call:
            out = asyncio.run(getattr(server, werkzeug)(*args, **kw))
    finally:
        auth._current_agent_name.reset(t[0])
        auth._current_is_agent.reset(t[1])
    return out, call


# ── Route, Methode, Rumpf ────────────────────────────────────────────────────

@pytest.mark.parametrize("werkzeug, args, kw, pfad, rumpf", [
    ("cloud_session_migrate", ("Lab-A",), {"target": " mac "}, "/api/sessions/Lab-A/migrate", {"target": "mac"}),
    ("cloud_session_stop_work", ("Lab-A",), {}, "/api/sessions/Lab-A/stop-work", None),
    ("cloud_session_rewind", ("Lab-A",), {}, "/api/sessions/Lab-A/rewind",
     {"mode": "conversation", "clear_draft": False, "steps": 1}),
    ("cloud_session_suspend", ("Lab-A",), {}, "/api/sessions/Lab-A/suspend", None),
    ("cloud_session_resume", ("Lab-A",), {}, "/api/sessions/Lab-A/resume", None),
    ("cloud_session_wake", ("Lab-A",), {}, "/api/sessions/Lab-A/wake", None),
    ("cloud_session_switch_agent", ("Lab-A",), {"agent": "codex"}, "/api/sessions/Lab-A/switch-agent",
     {"agent": "codex", "carry_context": True}),
    ("cloud_session_rename_agent", ("Lab-A",), {"new_name": " Lab-B "}, "/api/sessions/Lab-A/rename",
     {"new_name": "Lab-B"}),
])
def test_ruft_die_route_des_portals(werkzeug, args, kw, pfad, rumpf):
    out, call = _rufen(werkzeug, *args, antwort={"status": "x", "escapes": 1, "vorher": "a", "danach": "b"}, **kw)
    assert out == {"status": "x", "escapes": 1, "vorher": "a", "danach": "b"}, "Antwort unveraendert"
    assert call.call_args.args == ("POST", pfad)
    assert call.call_args.kwargs.get("json_body") == rumpf
    assert "agent_gateway_proof" not in call.call_args.kwargs, "JWT des Aufrufers, nie das des Gateways"


@pytest.mark.parametrize("werkzeug, mindestens", [
    ("cloud_session_migrate", 600), ("cloud_session_rename_agent", 240), ("cloud_session_resume", 240),
    ("cloud_session_wake", 240)])
def test_lange_wege_mit_eigener_zeitgrenze(werkzeug, mindestens):
    kw = {"target": "mac"} if "migrate" in werkzeug else {"new_name": "Lab-B"} if "rename" in werkzeug else {}
    _, call = _rufen(werkzeug, "Lab-A", **kw)
    assert call.call_args.kwargs["timeout"] >= mindestens


def test_rewind_bis_zu_einer_nachricht_und_mit_abbruch():
    _, call = _rufen("cloud_session_rewind", "Lab-A", steps=3, target_uuid=" u-1 ", mode="conversation_and_code",
                     clear_draft=True, zug_abbrechen=True)
    assert call.call_args.kwargs["json_body"] == {"mode": "conversation_and_code", "clear_draft": True,
                                                  "target_uuid": "u-1", "zug_abbrechen": True}
    _, call = _rufen("cloud_session_rewind", "Lab-A", steps=2)
    assert call.call_args.kwargs["json_body"] == {"mode": "conversation", "clear_draft": False, "steps": 2}


def test_switch_agent_mit_modell_und_ohne_verlauf():
    _, call = _rufen("cloud_session_switch_agent", "Lab-A", agent="claude", model="haiku", carry_context=False)
    assert call.call_args.kwargs["json_body"] == {"agent": "claude", "carry_context": False, "model": "haiku"}


@pytest.mark.parametrize("name, pfad", [
    ("Project Manager", "/api/sessions/Project%20Manager/suspend"),
    ("X/restart", "/api/sessions/X%2Frestart/suspend"),
    ("../config", "/api/sessions/..%2Fconfig/suspend"),
    ("Jürgen", "/api/sessions/J%C3%BCrgen/suspend"),
])
def test_name_bleibt_ein_pfadsegment(name, pfad):
    _, call = _rufen("cloud_session_suspend", name)
    assert call.call_args.args[1] == pfad


# ── Pruefungen im Werkzeug, ohne Aufruf ──────────────────────────────────────

@pytest.mark.parametrize("werkzeug, kw", [
    ("cloud_session_migrate", {"target": "mac"}), ("cloud_session_stop_work", {}), ("cloud_session_rewind", {}),
    ("cloud_session_suspend", {}), ("cloud_session_resume", {}), ("cloud_session_wake", {}),
    ("cloud_session_switch_agent", {"agent": "codex"}), ("cloud_session_rename_agent", {"new_name": "X"}),
])
@pytest.mark.parametrize("ziel", ["Cloud-worker2", "cloud-worker2", " Cloud-worker2 "])
def test_nie_auf_sich_selbst(werkzeug, kw, ziel):
    out, call = _rufen(werkzeug, ziel, **kw)
    assert out["error"] == "nicht_fuer_dich_selbst" and out["status"] == "error"
    call.assert_not_called()


def test_gegenprobe_ein_anderer_agent_und_ein_mensch_gehen():
    _, call = _rufen("cloud_session_suspend", "Cloud-worker")
    call.assert_called_once()
    _, call = _rufen("cloud_session_suspend", "Cloud-worker2", ich="", ist_agent=False)
    call.assert_called_once()


@pytest.mark.parametrize("werkzeug, kw, fehler", [
    ("cloud_session_migrate", {"target": " "}, "ziel_fehlt"),
    ("cloud_session_switch_agent", {"agent": ""}, "agent_fehlt"),
    ("cloud_session_rename_agent", {"new_name": ""}, "neuer_name_fehlt"),
    ("cloud_session_rename_agent", {"new_name": "Lab-A"}, "neuer_name_fehlt"),
])
def test_fehlende_angaben_ohne_aufruf(werkzeug, kw, fehler):
    out, call = _rufen(werkzeug, "Lab-A", **kw)
    assert out["error"] == fehler
    call.assert_not_called()


# ── Fehler der cloud-api ─────────────────────────────────────────────────────

def _fehler(status, rumpf=None, text=None):
    """#4812: so wie `_fetch_json` es wirft -- RuntimeError mit der httpx-Antwort als Ursache."""
    req = httpx.Request("POST", "http://x/api/sessions/Lab-A/x")
    resp = (httpx.Response(status, json=rumpf, request=req) if rumpf is not None
            else httpx.Response(status, text=text or "", request=req))
    fehler = RuntimeError(f"Upstream {status} from POST {req.url}")
    fehler.__cause__ = httpx.HTTPStatusError(str(status), request=req, response=resp)
    return AsyncMock(side_effect=fehler)


@pytest.mark.parametrize("status, rumpf", [
    (403, {"detail": {"error": "nicht_erlaubt"}}), (404, {"detail": "session not found"}),
    (409, {"status": "error", "code": "umzug_laeuft"}),
])
def test_fehler_kommt_mit_status_und_grund(status, rumpf):
    with patch.object(server, "call_cloud_api", new=_fehler(status, rumpf)):
        assert asyncio.run(server.cloud_session_suspend("Lab-A")) == {"status": status, **rumpf}


def test_fehler_ohne_json():
    with patch.object(server, "call_cloud_api", new=_fehler(502, text="Bad Gateway")):
        assert asyncio.run(server.cloud_session_wake("Lab-A")) == {"status": 502, "error": "Bad Gateway"}


def test_stop_work_auf_alter_cloud_api_mit_hinweis():
    with patch.object(server, "call_cloud_api", new=_fehler(404, {"detail": "Not Found"})):
        out = asyncio.run(server.cloud_session_stop_work("Lab-A"))
    assert out["status"] == 404 and "stop-work" in out["hinweis"]
    with patch.object(server, "call_cloud_api", new=_fehler(404, {"detail": "session not found"})):
        assert "hinweis" not in asyncio.run(server.cloud_session_stop_work("Lab-A")), \
            "ein unbekannter Agent ist keine alte cloud-api"


def test_werkzeuge_sind_registriert():
    namen = {t.name for t in asyncio.run(server.cloud_mcp.list_tools())}
    assert set(NEU) <= namen and "session_rename" in namen


# ── Gateway: gewoehnliche Rechte, session_rename bleibt woertlich ────────────

def _app():
    async def ok(request):
        return JSONResponse({"ok": 1})
    app = Starlette(routes=[Route("/{srv}/", ok, methods=["POST"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    return app


@pytest.fixture
def rechte(monkeypatch):
    monkeypatch.setattr(auth, "EXPLICIT_ONLY_SERVERS", set())
    monkeypatch.setattr(auth, "OFFENE_SERVER", set())
    monkeypatch.setattr(auth, "NUR_AUSDRUECKLICH_WERKZEUGE", {
        (t.split(":", 1)[0], t.split(":", 1)[1]) for t in auth._NUR_AUSDRUECKLICH_VORGABE.split(",")})

    def setze(perms):
        monkeypatch.setattr(auth, "_pruefen", claims_fest(lambda token: {
            "type": "agent", "agent_name": "Lab-Agent", "role": "customer-agent", "permissions": perms}))
    return setze


def _post(werkzeug):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": werkzeug, "arguments": {}}}

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://gw") as c:
            return await c.post("/cloud/", content=json.dumps(body),
                                headers={"Content-Type": "application/json", "Authorization": "Bearer t"})
    return asyncio.run(go())


@pytest.mark.parametrize("werkzeug", NEU)
def test_neue_werkzeuge_mit_gewoehnlichem_recht_bis_zur_cloud_api(rechte, werkzeug):
    """Das Tor ist das der cloud-api, wie fuer Menschen; das Gateway braucht kein eigenes Recht."""
    rechte(["mcp:cloud:*"])
    assert code(_post(werkzeug)) == 200


@pytest.mark.parametrize("werkzeug", NEU)
def test_gegenprobe_ohne_cloud_recht_gesperrt(rechte, werkzeug):
    rechte(["mcp:cloud:health"])
    assert code(_post(werkzeug)) == GESPERRT


def test_sperrtext_fuer_ausdrueckliches_recht_nennt_den_neustart(rechte):
    rechte(["mcp:cloud:*"])
    text = _post("session_rename").json()["result"]["content"][0]["text"]
    assert text.startswith("rolle_gesperrt: Werkzeug mcp:cloud:session_rename braucht das ausdrueckliche Recht "
                           "mcp:cloud:session_rename")
    assert "naechsten Neustart" in text and "einmal neu versuchen" in text
    assert "ist fuer die Rolle" not in text, "die Sperre haengt nicht an der Rolle"


def test_gegenprobe_sperrtext_gewoehnlicher_werkzeuge_unveraendert(rechte):
    rechte(["mcp:cloud:health"])
    text = _post("session_suspend").json()["result"]["content"][0]["text"]
    assert text.startswith("rolle_gesperrt: Werkzeug mcp:cloud:session_suspend ist fuer die Rolle customer-agent "
                           "gesperrt") and ". Nicht wiederholen, nicht melden." in text and "Neustart" not in text
