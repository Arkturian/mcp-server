"""#6820: `person_rollen` und `person_anlegen` (Auftrag Alex, 15.12.2026), über den echten Weg wie in test_rechte_tools_4809:
Anmeldung des Gateways -> `server.cloud_mcp` -> Werkzeug -> Transport. Nur die cloud-api ist eine Attrappe am Rand."""
import httpx
import pytest

import auth  # noqa: F401  (Umgebung setzt test_rechte_tools_4809)
from test_rechte_tools_4809 import CLOUD, _werkzeug, gateway  # noqa: F401  (Vorrichtung)

RECHT = "nutzer:anlegen:auftrag"
MIT = ("mcp:cloud:*", RECHT)
WERKZEUGE = {"person_rollen", "person_anlegen"}
PERSON = {"mandant": "pruefstand", "email": "probe@example.invalid", "vorname": "Pia", "nachname": "Probe",
          "rolle": "cloud/mitglied"}


@pytest.mark.parametrize("rechte, sichtbar", [(MIT, True), (("mcp:cloud:*",), False), (("*",), False),
                                              (("mcp:cloud:*", "nutzer:*"), False)])
def test_nur_mit_woertlichem_recht_sichtbar(gateway, rechte, sichtbar):  # noqa: F811
    _, antwort = gateway("tools/list", rechte=rechte)
    namen = {t["name"] for t in antwort["result"]["tools"]}
    assert WERKZEUGE & namen == (WERKZEUGE if sichtbar else set()) and "send_message" in namen


def test_rollen_lesen(gateway):  # noqa: F811
    liste = {"mandant": "pruefstand", "portalrollen": ["viewer"], "rollen": [{"system": "cloud", "rolle": "mitglied"}]}
    gateway.antworten[("GET", "/api/personen/pruefstand/rollen")] = (200, liste)
    assert _werkzeug(gateway, "person_rollen", {"mandant": "pruefstand"}, rechte=MIT) == {"http_status": 200, "antwort": liste}
    [a] = gateway.oben
    assert (a["methode"], a["url"], a["auth"]) == ("GET", f"{CLOUD}/api/personen/pruefstand/rollen", "Bearer steward-token")


@pytest.mark.parametrize("mehr, rumpf", [({}, {"link_senden": False}), ({"link_senden": True, "portalrolle": "viewer"},
                                                                       {"link_senden": True, "portalrolle": "viewer"})])
def test_anlegen_reicht_genau_die_felder_durch(gateway, mehr, rumpf):  # noqa: F811
    """Ohne Angabe geht keine Mail hinaus."""
    antwort = {"nutzer": "angelegt", "mandant": "pruefstand", "rolle": "cloud/mitglied", "link_versandt": None}
    gateway.antworten[("POST", "/api/personen/pruefstand")] = (201, antwort)
    assert _werkzeug(gateway, "person_anlegen", {**PERSON, **mehr}, rechte=MIT) == {"http_status": 201, "antwort": antwort}
    [a] = gateway.oben
    assert a["url"] == f"{CLOUD}/api/personen/pruefstand" and a["auth"] == "Bearer steward-token"
    assert a["rumpf"] == {k: v for k, v in PERSON.items() if k != "mandant"} | rumpf


def test_absage_kommt_unveraendert_und_ohne_zweiten_versuch(gateway):  # noqa: F811
    gateway.antworten[("POST", "/api/personen/pruefstand")] = (403, {"detail": {"error": "kein_auftrag", "grund": "kein_zug"}})
    erg = _werkzeug(gateway, "person_anlegen", PERSON, rechte=MIT)
    assert erg == {"http_status": 403, "antwort": {"detail": {"error": "kein_auftrag", "grund": "kein_zug"}}}
    assert len(gateway.oben) == 1


def test_mandant_bleibt_ein_pfadteil(gateway):  # noqa: F811
    _werkzeug(gateway, "person_rollen", {"mandant": "a/../b"}, rechte=MIT)
    assert [a["url"] for a in gateway.oben] == [f"{CLOUD}/api/personen/a%2F..%2Fb/rollen"]


def _bricht_ab(monkeypatch, fehler):
    async def transport(*a, **k):
        raise fehler
    from mcp.server.fastmcp import FastMCP
    import auftrag_person_tools as apt
    m = FastMCP("probe")
    apt.register_auftrag_person_tools(m, transport)
    return m._tool_manager.get_tool("person_anlegen").fn


@pytest.mark.anyio
@pytest.mark.parametrize("fehler", [httpx.ReadTimeout("x"), httpx.RemoteProtocolError("x"), httpx.WriteError("x")])
async def test_keine_antwort_ist_offen_und_nennt_niemanden(monkeypatch, fehler):
    erg = await _bricht_ab(monkeypatch, fehler)(**PERSON)
    assert erg["http_status"] == 0 and erg["antwort"]["error"] == "ausgang_unklar"
    assert not any(PERSON[k] in str(erg) for k in ("email", "vorname", "nachname"))


@pytest.mark.anyio
async def test_nie_angekommen_ist_ein_gewoehnlicher_fehler(monkeypatch):
    with pytest.raises(httpx.ConnectError):
        await _bricht_ab(monkeypatch, httpx.ConnectError("x"))(**PERSON)


@pytest.fixture
def anyio_backend():
    return "asyncio"
