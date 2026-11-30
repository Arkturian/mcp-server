"""#4421 Stufe 2: session_config setzt die Laufart eines Codex-Agenten (knoten | tmux | app-server).

Die Werkzeugfunktion wird aus server.py herausgeloest und mit ersetztem call_cloud_api ausgefuehrt (wie
test_session_config_pin_3786). Wert, Agent und Knoten prueft cloud-api (422); deren Tests stehen in cloud-api
tests/test_session_manager_laufart_4421.py.
"""
import asyncio

from tests.test_session_config_pin_3786 import _werkzeug


def test_laufart_ohne_neustart():
    f, rufe = _werkzeug({"name": "Pilot", "action": "updated", "laufart_wirkt": "beim_neustart"})
    r = asyncio.run(f("Pilot", codex_laufart="app-server"))
    assert rufe == [("PATCH", "/api/sessions/Pilot/config", {"codex_laufart": "app-server"})]
    assert r["laufart_wirkt"] == "beim_neustart"


def test_laufart_mit_neustart():
    f, rufe = _werkzeug({"name": "Pilot", "action": "updated", "laufart_wirkt": "jetzt"})
    asyncio.run(f("Pilot", codex_laufart="tmux", neu_starten=True))
    assert rufe[0][2] == {"codex_laufart": "tmux", "restart": True}


def test_neu_starten_ohne_laufart_ruft_nichts():
    f, rufe = _werkzeug({"name": "X", "action": "updated"})
    r = asyncio.run(f("X", model="opus", neu_starten=True))
    assert rufe == [] and r["error"] == "neu_starten_nur_mit_codex_laufart"


def test_ohne_angabe_keine_laufart_im_rumpf():
    f, rufe = _werkzeug({"name": "X", "action": "updated"})
    asyncio.run(f("X", model="opus", neu_starten=False))
    assert rufe == [("PATCH", "/api/sessions/X/config", {"model": "opus"})]
