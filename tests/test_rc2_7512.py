"""Vertrag aus 37864 mit den lokalen Testdaten und dem ASGI-Prüfer des Repos."""
import pytest
from test_rc_7512 import auth, gw, v, CALL, DOT

@pytest.fixture
def listen(monkeypatch, gw):
    monkeypatch.setattr(v, "CALL", CALL)
    monkeypatch.setattr(auth, "_ASSISTENT_AUD", [DOT, "weiterer-assistent"])
    monkeypatch.setattr(auth, "_ERLAUBTE_AUD", [DOT, v.CHATGPT])
    async def zugang(token):
        return "weiterer-assistent"
    monkeypatch.setattr(auth, "_zugang", zugang)
    gw.neu()
    return gw

def test_nur_eindeutige_clients(listen):
    assert auth._annahme()["oauth_access"] == {v.CHATGPT, "weiterer-assistent"}

@pytest.mark.parametrize("client,pfad,erwartet", [
    (DOT, "/assistent/", False), (DOT, "/cloud/", False),
    ("weiterer-assistent", "/assistent/", True), ("weiterer-assistent", "/cloud/", False),
    (v.CHATGPT, "/assistent/", False), (v.CHATGPT, "/cloud/", True),
])
def test_zuordnung(listen, client, pfad, erwartet):
    ident = v._connector(aud=client, scope="mcp:assistent mcp:cloud", superadmin=False)
    status = listen.ruf(v._token(ident), pfad).status_code
    assert status in ((200,) if erwartet else (401, 403))
