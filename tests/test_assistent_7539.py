"""Vertrag 42314 am Gateway mit lokaler Signatur und Cloud-Attrappe."""

import pytest
import test_agentos_jwt_3161 as v
from test_agentos_jwt_3161 import gw, auth
from test_assistent_7512 import CALL


@pytest.fixture
def verbindung(gw, monkeypatch):
    monkeypatch.setattr(v, "CALL", CALL)
    antwort = [v.FREMD]

    async def zugang(token):
        return antwort[0]

    monkeypatch.setattr(auth, "_zugang", zugang, raising=False)
    bauen = auth._verifier_bauen

    def lokal(**kw):
        kw.setdefault("afetch", gw.afetch)
        kw.setdefault("clock", lambda: gw.uhr)
        return bauen(**kw)

    monkeypatch.setattr(auth, "_verifier_bauen", lokal)
    return antwort


def ausweis(**kw):
    return v._token(
        v._connector(**{"aud": v.FREMD, "vbd": "verbindung", "vgen": 1, "scope": "mcp:assistent", **kw})
    )


def test_je_aufruf(gw, verbindung):
    token = ausweis()
    r = gw.ruf(token, "/assistent/")
    assert r.status_code == 200
    assert r.json()["superadmin"] is False
    assert r.json()["perms"] == ["mcp:assistent:*"]
    verbindung[0] = ""
    assert gw.ruf(token, "/assistent/").status_code == 401
    assert gw.ruf(token, "/cloud/").status_code == 401
    assert v.FREMD not in auth._annahme()["oauth_access"]


def test_uebergang(gw, verbindung, monkeypatch):
    monkeypatch.setattr(auth, "_ASSISTENT_AUD", [v.FREMD])
    token = v._token(v._connector(aud=v.FREMD, scope="mcp:assistent"))
    gw.neu()
    assert gw.ruf(token, "/assistent/").status_code == 200
    verbindung[0] = ""
    assert gw.ruf(token, "/assistent/").status_code == 401


def test_connector(gw, verbindung):
    assert gw.ruf(ausweis(aud=v.CHATGPT, scope="mcp:cloud"), "/cloud/").status_code == 401


@pytest.mark.parametrize(
    "werte",
    [
        {"aud": "fremd"},
        {"vgen": True},
        {"vbd": ""},
        {"scope": "mcp:*"},
        {"scope": "mcp:assistent mcp:cloud"},
        {"client_id": "fremd"},
    ],
)
def test_unpassend(gw, verbindung, werte):
    assert gw.ruf(ausweis(**werte), "/assistent/").status_code == 401
