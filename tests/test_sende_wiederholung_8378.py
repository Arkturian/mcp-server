"""#8378: Startet die cloud-api neu, wiederholt das Gateway send_message, und zwar nur, wenn dabei nichts doppelt ankommen kann.

Geprueft wird das Werkzeug selbst bis zur HTTP-Anfrage; nur die Leitung zur cloud-api und die Uhr sind Attrappen."""
from __future__ import annotations

import asyncio
import json
import os

import httpx
import pytest

os.environ.setdefault("MCP_SERVERS", "cloud")
import sende_wiederholung as sw  # noqa: E402
import server  # noqa: E402

NGINX = "<html><head><title>502 Bad Gateway</title></head></html>"
GUT = {"id": "n1", "status": "sent", "kennung_gilt": True}


class Leitung:
    """Antwortet der Reihe nach. Ein Eintrag ist (Status, Rumpf) oder eine Ausnahme von httpx."""

    def __init__(self, *folge):
        self.folge, self.anfragen, self.zeit, self.pausen = list(folge), [], 0.0, []

    def __call__(self, anfrage):
        self.anfragen.append(json.loads(anfrage.content))
        was = self.folge.pop(0) if len(self.folge) > 1 else self.folge[0]
        if callable(was) and not isinstance(was, type):
            was = was(self)
        if isinstance(was, type):
            raise was("weg", request=anfrage)
        status, rumpf = was
        return httpx.Response(status, text=rumpf) if isinstance(rumpf, str) else httpx.Response(status, json=rumpf)

    async def schlafen(self, s):
        self.pausen.append(s)
        self.zeit += s


@pytest.fixture
def senden(monkeypatch):
    echt = httpx.AsyncClient

    def lauf(leitung, kennt=False, **kw):
        monkeypatch.setattr(server.httpx, "AsyncClient", lambda **k: echt(transport=httpx.MockTransport(leitung), **k))
        w = sw.SendeWiederholung(schlafen=leitung.schlafen, uhr=lambda: leitung.zeit)
        w.kennung_gilt = kennt
        monkeypatch.setattr(server, "_SENDEN", w)
        lauf.w = w
        return asyncio.run(server.cloud_send_message(from_session="Cloud", to_session="Login", message="hallo", timeout=0, **kw))
    return lauf


def test_neustart_von_20_sekunden_genau_eine_nachricht(senden):
    def cloud(l):
        return (502, NGINX) if l.zeit < 20 else (200, GUT)
    l = Leitung(cloud)
    assert senden(l, kennt=True) == {"id": "n1", "status": "sent"}
    assert l.pausen == [1, 2, 4, 8, 8] and len({a["sende_kennung"] for a in l.anfragen}) == 1, "alle Versuche tragen dieselbe Kennung"
    assert [a.get("sende_unklar") for a in l.anfragen] == [None, *[True] * 5], "ab dem ersten 502 ist offen, ob schon einer ankam"
    assert all({k: v for k, v in a.items() if k not in ("sende_kennung", "sende_unklar")} ==
               {"from": "Cloud", "to": "Login", "message": "hallo", "wait": False, "timeout": 0} for a in l.anfragen)


@pytest.mark.parametrize("was", [(502, NGINX), (503, NGINX), (504, NGINX), httpx.ReadError, httpx.RemoteProtocolError, httpx.ReadTimeout])
def test_ungewiss_nur_wenn_die_cloud_api_die_kennung_kennt(senden, was):
    l = Leitung(was, (200, GUT))
    assert senden(l, kennt=True)["id"] == "n1" and len(l.anfragen) == 2
    l = Leitung(was, (200, GUT))
    with pytest.raises((RuntimeError, httpx.HTTPError)):
        senden(l, kennt=False)
    assert len(l.anfragen) == 1, "eine aeltere cloud-api stellte sonst doppelt zu"


@pytest.mark.parametrize("was", [httpx.ConnectError, httpx.ConnectTimeout,
                                 (503, {"detail": {"error": "kontakt_nicht_pruefbar", "message": "x"}}),
                                 (503, {"code": "kontakt_nicht_pruefbar"}), (503, {"detail": {"error": "sendung_laeuft"}})])
@pytest.mark.parametrize("kennt", [True, False])
def test_sicher_nicht_gesendet_immer(senden, was, kennt):
    l = Leitung(was, (200, GUT))
    assert senden(l, kennt=kennt)["id"] == "n1" and len(l.anfragen) == 2


@pytest.mark.parametrize("was", [(403, {"detail": {"error": "kontakt_verboten"}}), (422, {"detail": "x"}), (500, "kaputt"), (404, {"detail": "weg"}),
                                 (503, {"detail": "Dienst voll"}), (502, {"detail": {"error": "bruecke_weg"}}), (429, NGINX)])
def test_absagen_der_cloud_api_gehen_sofort_zurueck(senden, was):
    l = Leitung(was, (200, GUT))
    with pytest.raises(RuntimeError, match=f"^Upstream {was[0]} from POST "):
        senden(l, kennt=True)
    assert len(l.anfragen) == 1


def test_bleibt_sie_weg_kommt_der_fehler_wie_bisher(senden):
    l = Leitung((502, NGINX))
    with pytest.raises(RuntimeError, match="^Upstream 502 from POST .*/api/agents/route: <html>"):
        senden(l, kennt=True)
    assert l.pausen == list(sw.PAUSEN_S) and sum(l.pausen) == 39


def test_lange_haengende_versuche_enden_nach_der_gesamtzeit(senden):
    def haengt(l):
        l.zeit += 30
        return httpx.ReadTimeout
    l = Leitung(haengt)
    with pytest.raises(httpx.ReadTimeout):
        senden(l, kennt=True)
    assert len(l.anfragen) == 2 and l.zeit <= sw.GESAMT_S + 30
    assert l.pausen == [1], "nach dem Ende der Frist keine Pause mehr, der Absender wartet nicht umsonst"


ABSAGE = {"error": "Kontaktregel fuer 'Cloud' nicht pruefbar, Sendung nicht zugestellt.", "code": "kontakt_nicht_pruefbar"}


@pytest.mark.parametrize("kennt", [True, False])
def test_absage_mit_status_200_wird_wiederholt(senden, kennt):
    """Cloud-worker2 46526 M5, der Anlassfall vom 23.12.: Die cloud-api meldet mit 200, dass nichts hinausging."""
    l = Leitung((200, {**ABSAGE, "kennung_gilt": True}), (200, ABSAGE), (200, GUT))
    assert senden(l, kennt=kennt) == {"id": "n1", "status": "sent"} and l.pausen == [1, 2]
    assert len({a["sende_kennung"] for a in l.anfragen}) == 1


def test_bleibt_es_bei_der_absage_kommt_sie_unveraendert_zurueck(senden):
    l = Leitung((200, {**ABSAGE, "kennung_gilt": True}))
    assert senden(l) == ABSAGE and l.zeit <= sw.GESAMT_S and len(l.anfragen) == len(sw.PAUSEN_S) + 1


@pytest.mark.parametrize("antwort", [
    {"rund": {"id": "r"}, "ergebnisse": [{"to": "A", "msg_id": "n1"}, {"to": "B", "error": "x"}], "error": "x", "code": "kontakt_nicht_pruefbar"},
    {"error": "nein", "code": "verweigert"}, {"error": "nein"}, {"id": "n1", "status": "unklar", "detail": "nachsehen"}])
def test_was_teilweise_oder_vielleicht_ankam_wird_nie_wiederholt(senden, antwort):
    l = Leitung((200, antwort), (200, GUT))
    assert senden(l, kennt=True) == antwort and len(l.anfragen) == 1


@pytest.mark.parametrize("was, kommt", [(httpx.ConnectError, None), ((200, ABSAGE), ABSAGE)])
def test_spaetes_aufwachen_beginnt_keinen_neuen_versuch(senden, was, kommt):
    """46526 M6: Vor der Pause war noch Zeit, danach nicht mehr. Es bleibt beim letzten Ergebnis."""
    l = Leitung(was, (200, GUT))

    async def verschlafen(s):
        l.pausen.append(s)
        l.zeit += 47
    l.schlafen = verschlafen
    if kommt is None:
        with pytest.raises(httpx.ConnectError):
            senden(l, kennt=True)
    else:
        assert senden(l, kennt=True) == kommt
    assert len(l.anfragen) == 1 and l.pausen == [1]


def test_gemerkt_wird_was_die_letzte_antwort_sagt(senden):
    senden(Leitung((200, GUT)))
    assert senden.w.kennung_gilt is True
    senden(Leitung((200, {"id": "n2", "status": "sent"})), kennt=True)
    assert senden.w.kennung_gilt is False, "nach einem Rueckweg der cloud-api gilt sie nicht mehr"


@pytest.mark.parametrize("vorher, marke", [(True, False), (False, True)])
def test_auch_eine_absage_sagt_ob_die_kennung_gilt(senden, vorher, marke):
    """Cloud-worker2 46585 M6: Wechselt die Zusage zwischen zwei Versuchen, zaehlt fuer den 502 danach die juengste Antwort."""
    l = Leitung((200, {**ABSAGE, **({"kennung_gilt": True} if marke else {})}), (502, NGINX), (200, GUT))
    if marke:
        assert senden(l, kennt=vorher) == {"id": "n1", "status": "sent"} and len(l.anfragen) == 3
    else:
        with pytest.raises(sw.UpstreamFehler):
            senden(l, kennt=vorher)
        assert len(l.anfragen) == 2


@pytest.mark.parametrize("was, unklar", [
    ((502, NGINX), True), (httpx.ReadError, True), (httpx.ReadTimeout, True), (httpx.ConnectError, None), (httpx.ConnectTimeout, None),
    ((503, {"detail": {"error": "sendung_laeuft"}}), None), ((200, {**ABSAGE, "kennung_gilt": True}), None)])
def test_nur_nach_einem_ungewissen_versuch_steht_es_dabei(senden, was, unklar):
    """46585 M4: Ohne lesbares Buch sendet die cloud-api eine solche Wiederholung nicht. Was sicher nicht hinausging, darf sie senden."""
    l = Leitung(was, httpx.ConnectError, (200, GUT))
    assert senden(l, kennt=True) == {"id": "n1", "status": "sent"}
    assert [a.get("sende_unklar") for a in l.anfragen] == [None, unklar, unklar]


def test_die_marke_sieht_der_agent_nicht(senden):
    assert senden(Leitung((200, {"rund": {"id": "r"}, "ergebnisse": [], "kennung_gilt": True}))) == {"rund": {"id": "r"}, "ergebnisse": []}


def test_jede_nachricht_hat_ihre_eigene_kennung(senden):
    a, b = Leitung((200, GUT)), Leitung((200, GUT))
    senden(a), senden(b)
    assert a.anfragen[0]["sende_kennung"] != b.anfragen[0]["sende_kennung"]


def test_der_fehler_bleibt_ein_runtimeerror_mit_status():
    f = server.UpstreamFehler("Upstream 502 from X", 502, None)
    assert isinstance(f, RuntimeError) and str(f) == "Upstream 502 from X" and (f.status, f.kennung) == (502, None)
    assert sw.UpstreamFehler("x", 503, ["liste"]).kennung == "" and sw.UpstreamFehler("x", 503, {"detail": "text"}).kennung == ""
