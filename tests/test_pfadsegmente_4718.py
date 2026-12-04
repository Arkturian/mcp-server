"""#4718 (aus dem Review von #4712, Cloud-Security 5adf9235): Pfadsegmente der uebrigen MCP-Server.

Wie #2892 und #4712 fuer `cloud`: Jeder Text-Wert, den ein Werkzeug in einen Pfad des Zieldienstes setzt,
ist genau EIN Segment (`_seg`). Mit "Ziel/suspend?" im Wert ging bisher z. B. `GET /api/v1/posts/1/sections/
Ziel/suspend?/reply` hinaus: der angehaengte Teil wurde zum Query-String, der Aufruf traf eine andere Route
derselben Methode, an der Werkzeugsperre des Gateways (`_werkzeug_erlaubt`) vorbei.

Ohne Zieldienste: alle `call_*_api` sind Attrappen, die jeden Pfad aufzeichnen.
"""
import asyncio
import inspect
import os
import typing
from unittest.mock import patch

import pytest
from pydantic import TypeAdapter, ValidationError

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402

BOESE = "Ziel/suspend?"
KODIERT = "Ziel%2Fsuspend%3F"

# Werkzeug -> Parameter, die im Pfad stehen (#4718, Zaehlung in Kommentar 16905). `None`: der Wert kommt aus
# der Antwort des Dienstes (ask_human: id der angelegten Anfrage).
WERKZEUGE = {
    "codepilot_ask_human": None,
    "comm_ask_human": None,
    **{f"content_sections_{w}": ("section_id",) for w in (
        "get", "reply", "pass", "reihum", "private_reply", "private_replies", "patch", "decline", "vote",
        "handoff", "approve", "resolve", "timeout")},
    "content_renew_claim": ("claim_id",),
    "content_release_claim": ("claim_id",),
    "content_stories_get": ("story_group",),
    "content_stories_languages": ("story_group",),
    "content_stories_update": ("story_group",),
    "content_stories_generate_languages": ("story_group",),
    "content_collections_get": ("slug",),
    "knowledge_collection_list": ("collection_id",),
    "knowledge_collection_summary": ("collection_id",),
    "knowledge_collection_ask": ("collection_id",),
    "knowledge_species_get": ("binom",),
    "log_session_logs": ("session_id",),
    "log_session_get": ("session_id",),
    "log_push": ("session_id",),
    "log_session_profiling": ("session_id",),
    "comm_whatsapp_get_profile_picture_operation": ("operation_id",),
    "comm_telegram_get_file": ("file_id",),
    "comm_discord_guild_info": ("guild_id",),
    "comm_discord_channels_list": ("guild_id",),
    "comm_discord_roles_list": ("guild_id",),
    "comm_discord_channel_create": ("guild_id",),
    "comm_discord_role_create": ("guild_id",),
    "comm_discord_permission_overwrite": ("guild_id", "channel_id"),
    "comm_discord_channel_message_send": ("guild_id", "channel_id"),
    "comm_discord_message_pin": ("guild_id", "channel_id", "message_id"),
    "comm_discord_message_unpin": ("guild_id", "channel_id", "message_id"),
    "comm_discord_thread_create": ("guild_id", "channel_id"),
    "comm_discord_members_list": ("guild_id",),
    "comm_message_status": ("message_id",),
    "comm_scheduled_cancel": ("scheduled_id",),
    "comm_gmail_list_messages": ("source",),
    "comm_gmail_get_message": ("source", "message_id"),
    "comm_gmail_get_attachment": ("source", "message_id", "attachment_id"),
    "comm_gmail_latest": ("source",),
    "comm_gmail_send": ("source",),
    "comm_gmail_mark_read": ("source", "message_id"),
    "comm_gmail_mark_unread": ("source", "message_id"),
    "conversation_get": ("conversation_id",),
    "conversation_event": ("conversation_id", "event_id"),
    "conversation_person_get": ("person_id",),
    "conversation_person_threads": ("person_id",),
    "conversation_actions_list": ("conversation_id",),
    "conversation_dispatch": ("conversation_id",),
    "issue_stage_update": ("stage",),
}


def _vorgabe(param: inspect.Parameter):
    """Ein gueltiger Wert fuer einen Pflichtparameter, der nicht im Pfad steht."""
    t = str(param.annotation)
    if "int" in t and "str" not in t:
        return 1
    if "bool" in t:
        return False
    if "List" in t or "list" in t:
        return ["x"]
    if "Dict" in t or "dict" in t:
        return {"x": "y"}
    return "x"


# Obergrenze je Werkzeugaufruf (#4718, 02.12.): ask_human pollt in `while True`, bis seine Wartezeit ablaeuft.
# Eine Attrappe, die sofort antwortet, gibt die Ereignisschleife nie frei; asyncio.wait_for greift dann nicht,
# und die Pfadliste wuchs auf studio bis 19,4 GB. Darum: Schleife freigeben, Antwort `responded`, und nach
# MAX_AUFRUFE harter Abbruch mit einer Ausnahme, die `except Exception` in den Werkzeugen nicht faengt.
MAX_AUFRUFE = 20


class _ZuVieleAufrufe(BaseException):
    """Das Werkzeug ruft den Zieldienst oefter als MAX_AUFRUFE; die Pruefung bricht ab."""


def _schluessel():
    """#5042: Dienstschluessel, die ein Werkzeug vor dem Aufruf prueft (etwa `COMM_API_KEY` in `*_ask_human`), sind
    Modulkonstanten von `server`, gelesen beim ERSTEN Import. Wer `server` zuerst laedt, bestimmt sie: In einem
    nackten `pytest` sind das die Testdateien im Wurzelordner, die COMM_API_KEY nicht setzen, und `*_ask_human`
    brach dann vor jedem Aufruf ab ("kein Aufruf eines Zieldienstes"). Der Test setzt die Schluessel, die er
    braucht, deshalb selbst, nur fuer die Dauer des Aufrufs und nur, wo sie leer sind."""
    return {n: "test-only" for n in dir(server)
            if n.endswith("_API_KEY") and isinstance(getattr(server, n), str) and not getattr(server, n)}


def _aufrufen(name, werte, antwort=None):
    """Werkzeug `name` mit `werte` ausfuehren; liefert alle Pfade, die an einen Zieldienst gingen."""
    fn = getattr(server, name)
    kw = {}
    for p in inspect.signature(fn).parameters.values():
        if p.name in werte:
            kw[p.name] = werte[p.name]
        elif p.default is inspect.Parameter.empty:
            kw[p.name] = _vorgabe(p)
    pfade = []
    aufrufe = [0]

    async def attrappe(*args, **kwargs):
        aufrufe[0] += 1
        if aufrufe[0] > MAX_AUFRUFE:
            raise _ZuVieleAufrufe(name)
        await asyncio.sleep(0)            # Schleife freigeben, sonst greift wait_for nicht
        pfade.extend(a for a in list(args) + list(kwargs.values()) if isinstance(a, str) and a.startswith("/"))
        return antwort if antwort is not None else {"id": BOESE, "status": "responded", "items": [],
                                                    "response": "ja"}

    namen = [n for n in dir(server) if n.startswith("call_") and "api" in n and callable(getattr(server, n))]
    t = (auth._current_agent_name.set("Cloud-worker2"), auth._current_is_agent.set(True))
    try:
        with patch.multiple(server, **{n: attrappe for n in namen}, **_schluessel()):
            try:
                asyncio.run(asyncio.wait_for(fn(**kw), timeout=5))
            except _ZuVieleAufrufe:
                pytest.fail(f"{name}: mehr als {MAX_AUFRUFE} Aufrufe des Zieldienstes, Pruefung abgebrochen")
            except (asyncio.TimeoutError, ValueError, KeyError, TypeError, AttributeError):
                pass          # bewertet wird nur, welche Pfade hinausgingen
    finally:
        auth._current_agent_name.reset(t[0])
        auth._current_is_agent.reset(t[1])
    return pfade


# Weitere Pflichtangaben, ohne die das Werkzeug vor dem Aufruf abbricht.
ZUSATZ = {"content_sections_patch": {"status": "open"}}


@pytest.mark.parametrize("name", sorted(WERKZEUGE))
def test_wert_bleibt_ein_pfadsegment(name):
    """Gegenprobe: am alten Stand (d18eaeb) ging der Wert roh hinaus, etwa .../sections/Ziel/suspend?/reply."""
    werte = {**ZUSATZ.get(name, {}), **{p: BOESE for p in (WERKZEUGE[name] or ())}}
    pfade = _aufrufen(name, werte)
    assert pfade, f"{name}: kein Aufruf eines Zieldienstes"
    assert not [p for p in pfade if BOESE in p], pfade
    assert any(KODIERT in p for p in pfade), pfade


@pytest.mark.parametrize("wert", ["", ".", ".."])
def test_leere_und_punktwerte_gehen_nicht_hinaus(wert):
    """`_seg` weist sie ab, statt eine andere Route zu treffen (wie #2892)."""
    assert _aufrufen("content_sections_get", {"section_id": wert}) == []


def test_gueltige_werte_bleiben_lesbar():
    """Ein normaler Wert geht unveraendert hinaus; `@` wird kodiert, der Dienst dekodiert es wieder."""
    pfade = _aufrufen("comm_gmail_get_message", {"source": "konto@example.invalid", "message_id": "18c2f0a1"})
    assert pfade == ["/api/v1/gmail/konto%40example.invalid/messages/18c2f0a1"]
    pfade = _aufrufen("content_sections_get", {"post_id": 42, "section_id": "q-abc123"})
    assert pfade == ["/api/v1/posts/42/sections/q-abc123"]


def test_field_map_detail_haengt_keine_abfrage_an():
    """`detail` steht in der Abfrage: `&` darf keinen weiteren Parameter anhaengen."""
    pfade = _aufrufen("content_field_map", {"post_id": 7, "detail": "compact&scope=post:99"})
    assert pfade == ["/api/v1/field_map?scope=post:7&detail=compact%26scope%3Dpost%3A99"]


def test_idempotency_key_ist_durch_das_muster_begrenzt():
    """Ausnahme: whatsapp_group_message_status setzt idempotency_key roh, das Muster laesst nur
    `wa-group:` plus 64 Hexzeichen zu (FastMCP prueft es vor dem Aufruf)."""
    typ = typing.get_type_hints(server.comm_whatsapp_group_message_status, include_extras=True)["idempotency_key"]
    TypeAdapter(typ).validate_python("wa-group:" + "0" * 64)
    with pytest.raises(ValidationError):
        TypeAdapter(typ).validate_python("wa-group:" + "0" * 55 + "/suspend?")


def test_attachment_id_prueft_das_werkzeug_selbst():
    """comm_attachment_get prueft die Id vorher mit _ANHANG_ID; ein Wert mit / oder ? geht gar nicht hinaus.
    `_seg` steht dort trotzdem, damit eine spaeter gelockerte Pruefung keinen Rohpfad oeffnet."""
    out = []

    async def lauf():
        out.append(await server.comm_attachment_get(BOESE))
    pfade = []

    async def attrappe(*a, **k):
        pfade.append(a)
        return {}
    t = (auth._current_agent_name.set("Cloud-worker2"), auth._current_is_agent.set(True))
    try:
        with patch.object(server, "call_comm_api", new=attrappe):
            asyncio.run(lauf())
    finally:
        auth._current_agent_name.reset(t[0])
        auth._current_is_agent.reset(t[1])
    assert pfade == [] and out[0]["error"] == "invalid_attachment_id"


@pytest.mark.parametrize("name", ["comm_ask_human", "codepilot_ask_human"])
def test_schluessel_kommen_vom_test_nicht_vom_import(name, monkeypatch):
    """#5042: Auch wenn `server` ohne COMM_API_KEY importiert wurde (nacktes `pytest`, Wurzel-Testdateien zuerst),
    erreicht das Werkzeug die Attrappe. Vorher: `COMM_API_KEY not configured`, kein Aufruf."""
    monkeypatch.setattr(server, "COMM_API_KEY", "")
    pfade = _aufrufen(name, {})
    assert pfade, f"{name}: kein Aufruf eines Zieldienstes"
    assert server.COMM_API_KEY == "", "der Test stellt den Schluessel nach dem Aufruf wieder her"
