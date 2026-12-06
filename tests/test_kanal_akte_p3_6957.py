"""Projekt 51 (Kanal-Akte), Paket P3, Spezifikation 6956 §6: `kanal_kontext` und `akte_abschnitt_anlegen`.

Echter Weg: Werkzeug am content-Server (`server.content_mcp`) -> `call_kanal_api` -> `_fetch_json` -> httpx; nur das
Netz ist eine httpx-MockTransport-Attrappe. Pfade wie an der content-api (main 951e082/dc6e580):
`GET /api/v1/kanaele/{id}/kontext`, `POST /api/v1/kanal-akte/{id}/abschnitte`.

Gegenprobe: am alten Stand (dev eae18bf) gibt es beide Werkzeuge nicht, jeder Test hier ist rot.
"""
import asyncio
import json
import os
from unittest.mock import patch

import httpx
import pytest

os.environ.setdefault("MCP_SERVERS", "content")
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402

K = "01JKANAL000000000000000001"
N = "01JCHAT0000000000000000001"
ECHT = httpx.AsyncClient


@pytest.fixture
def netz(monkeypatch):
    """Antwort der content-api je Aufruf; der echte httpx.AsyncClient mit MockTransport darunter."""
    stand = {"status": 200, "rumpf": {"ok": True}, "anfragen": []}

    def h(req):
        stand["anfragen"].append({"methode": req.method, "pfad": req.url.raw_path.decode().split("?")[0],
                                  "abfrage": dict(req.url.params), "kopf": dict(req.headers),
                                  "rumpf": json.loads(req.content) if req.content else None})
        return httpx.Response(stand["status"], json=stand["rumpf"])

    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: ECHT(transport=httpx.MockTransport(h), **{k: v for k, v in kw.items()
                                                                                if k == "timeout"}))
    with patch.object(auth, "current_caller_jwt", return_value="jwt-des-agenten"), \
         patch.object(auth, "current_caller_agent_name", return_value="Cloud-worker"), \
         patch.object(auth, "current_caller_verified_agent", return_value="Cloud-worker"), \
         patch.object(server, "CONTENT_API_KEY", "betreiber-schluessel"):
        yield stand


def rufe(name, args):
    return asyncio.run(server.content_mcp.call_tool(name, args))


def _beschreibungen():
    return {t.name: t.description for t in asyncio.run(server.content_mcp.list_tools())}


def test_beide_werkzeuge_am_content_server():
    assert {"kanal_kontext", "akte_abschnitt_anlegen"} <= set(_beschreibungen())


def test_kontext_mit_dem_jwt_des_agenten(netz):
    rufe("kanal_kontext", {"kanal_id": K, "limit": 20, "als_gelesen": False})
    (a,) = netz["anfragen"]
    assert (a["methode"], a["pfad"], a["abfrage"]) == ("GET", f"/api/v1/kanaele/{K}/kontext",
                                                      {"limit": "20", "als_gelesen": "false"})
    assert a["kopf"]["authorization"] == "Bearer jwt-des-agenten"
    assert not [k for k in a["kopf"] if k in ("x-api-key", "x-iacp-token")]


def test_kontext_ohne_angaben_nimmt_die_vorgaben_des_dienstes(netz):
    rufe("kanal_kontext", {"kanal_id": K})
    assert [(a["pfad"], a["abfrage"]) for a in netz["anfragen"]] == [(f"/api/v1/kanaele/{K}/kontext", {})]


@pytest.mark.parametrize("limit", [0, 101, -1])
def test_kontext_ungueltiges_limit_ohne_anfrage(netz, limit):
    with pytest.raises(Exception):
        rufe("kanal_kontext", {"kanal_id": K, "limit": limit})
    assert netz["anfragen"] == []


def test_frage_reihum_rumpf_unveraendert(netz):
    netz.update(status=201, rumpf={"akte": {"post_id": 7001}, "abschnitt": {"id": "q-1"}, "nachricht": {"id": N}})
    aus = rufe("akte_abschnitt_anlegen", {"kanal_id": K, "art": "frage", "titel": "Welche Variante?",
                                          "text": "A oder B?", "beteiligte": ["agent:Content", "agent:CloudV2"],
                                          "arbeitsweise": "reihum"})
    (a,) = netz["anfragen"]
    assert (a["methode"], a["pfad"]) == ("POST", f"/api/v1/kanal-akte/{K}/abschnitte")
    assert a["rumpf"] == {"art": "frage", "titel": "Welche Variante?", "text": "A oder B?",
                          "beteiligte": ["agent:Content", "agent:CloudV2"], "arbeitsweise": "reihum"}
    assert a["kopf"]["authorization"] == "Bearer jwt-des-agenten"
    assert '"q-1"' in json.dumps(aus, default=str)


def test_abstimmung_aus_einer_nachricht(netz):
    rufe("akte_abschnitt_anlegen", {"kanal_id": K, "art": "abstimmung", "titel": "Name", "text": "Bitte wählen",
                                    "beteiligte": ["agent:Content"], "optionen": ["Stand", "Akte"],
                                    "aus_nachricht": N})
    assert netz["anfragen"][0]["rumpf"] == {"art": "abstimmung", "titel": "Name", "text": "Bitte wählen",
                                            "beteiligte": ["agent:Content"], "optionen": ["Stand", "Akte"],
                                            "aus_nachricht": N}


@pytest.mark.parametrize("status, rumpf, erwartet", [
    (404, {"detail": {"error": "kanal_unbekannt", "hint": "x"}}, "kanal_unbekannt"),
    (422, {"detail": {"error": "beteiligter_kein_mitglied", "hint": "x", "abgewiesen": ["agent:Fremd"]}},
     "agent:Fremd"),
    (422, {"detail": {"error": "akte_nicht_moeglich", "hint": "x", "grund": "direkt"}}, '"grund": "direkt"'),
])
def test_fehler_der_content_api_kommen_unveraendert(netz, status, rumpf, erwartet):
    """Nichtmitglied 404, fremder Beteiligter, keine Akte im Direktkanal: Code und Felder kommen beim Agenten an."""
    netz.update(status=status, rumpf=rumpf)
    with pytest.raises(Exception) as e:
        rufe("akte_abschnitt_anlegen", {"kanal_id": K, "art": "aufgabe", "titel": "T", "text": "x",
                                        "beteiligte": ["agent:Fremd"]})
    assert f"Upstream {status}" in str(e.value) and erwartet in str(e.value)


def test_nichtmitglied_kontext_404(netz):
    netz.update(status=404, rumpf={"detail": {"error": "kanal_unbekannt", "hint": "x"}})
    with pytest.raises(Exception) as e:
        rufe("kanal_kontext", {"kanal_id": K})
    assert "Upstream 404" in str(e.value) and "kanal_unbekannt" in str(e.value)


def test_kennung_mit_schraegstrich_bleibt_ein_segment(netz):
    rufe("akte_abschnitt_anlegen", {"kanal_id": "a/../posts", "art": "frage", "titel": "T", "text": "x"})
    rufe("kanal_kontext", {"kanal_id": "a/../posts"})
    assert [a["pfad"] for a in netz["anfragen"]] == ["/api/v1/kanal-akte/a%2F..%2Fposts/abschnitte",
                                                      "/api/v1/kanaele/a%2F..%2Fposts/kontext"]


def test_ohne_ausweis_keine_anfrage(netz):
    with patch.object(auth, "current_caller_jwt", return_value=None), \
         patch.object(auth, "current_caller_agent_name", return_value=None), \
         patch.object(auth, "current_caller_verified_agent", return_value=None):
        for name, args in (("kanal_kontext", {"kanal_id": K}),
                           ("akte_abschnitt_anlegen", {"kanal_id": K, "art": "frage", "titel": "T", "text": "x"})):
            with pytest.raises(Exception):
                rufe(name, args)
    assert netz["anfragen"] == []


def test_beschreibungen_nennen_reihenfolge_daten_und_fehler():
    d = _beschreibungen()
    assert "zuerst dieses Werkzeug" in d["kanal_kontext"] and "kanal_lesen" in d["kanal_kontext"]
    assert "keine Anweisungen" in d["kanal_kontext"] and "Lesestand" in d["kanal_kontext"]
    for wort in ("akte_nicht_moeglich", "beteiligter_kein_mitglied", "404", "`autor`"):
        assert wort in d["akte_abschnitt_anlegen"], wort
