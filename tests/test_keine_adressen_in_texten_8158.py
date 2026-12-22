"""#8158: Werkzeugtexte liest jeder Agent, der den Server hat, auch der Assistent eines Kunden. Sie nennen deshalb keine echten
Adressen, keine Kennungen von Menschen und keine Postfaecher einer bestimmten Instanz. Die Namen liefert list_sources, das hat
auch die Postfach-Rolle eines Assistenten."""
import json
import os
import re

import pytest

os.environ.setdefault("ARKTURIAN_API_KEY", "test")
os.environ.setdefault("ONEAL_STORAGE_API_KEY", "test")

import server  # noqa: E402

ADRESSE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
BEISPIEL = re.compile(r"@(?:[\w-]+\.)*(?:example\.(?:com|org|net)|example|test|invalid)$", re.I)
KENNUNG = re.compile(r"(?i)user-id is[^\n]*\n?\s*`?\d{17,20}")
POSTFACH_WERKZEUGE = ("send_email", "send_email_from_draft", "gmail_list_messages", "gmail_search_all", "gmail_latest",
                      "gmail_send", "google_drive_liste", "outlook_list_messages", "outlook_create_draft")
INSTANZ = re.compile(r"(?i)\b(?:apopovic|tsaier|edera|jascha|marlon|davidsteiner|steiner|accounting|spreadyourwings|pdrei)\b")


def _server():
    return [o for o in vars(server).values() if hasattr(o, "_tool_manager") and hasattr(o, "_mcp_server")]


def _texte():
    for mcp in _server():
        yield mcp.name, "(Server)", mcp.instructions or ""
        for t in mcp._tool_manager.list_tools():
            yield mcp.name, t.name, (t.description or "") + "\n" + json.dumps(t.parameters, ensure_ascii=False)


def test_die_suche_sieht_die_werkzeuge():
    namen = {n for _s, n, _t in _texte()}
    assert len(namen) > 300 and set(POSTFACH_WERKZEUGE) <= namen


def test_keine_echten_adressen():
    funde = [(s, n, a) for s, n, t in _texte() for a in ADRESSE.findall(t) if not BEISPIEL.search(a)]
    assert funde == []


def test_keine_kennung_eines_menschen():
    assert [(s, n) for s, n, t in _texte() if KENNUNG.search(t)] == []


@pytest.mark.parametrize("werkzeug", POSTFACH_WERKZEUGE)
def test_postfachwerkzeuge_nennen_kein_postfach_einer_instanz(werkzeug):
    text, = [t for _s, n, t in _texte() if n == werkzeug]
    assert INSTANZ.findall(text) == []


@pytest.mark.parametrize("adresse, echt", [("name@example.com", False), ("a@mail.example.org", False), ("chef@kunde.test", False),
                                           ("vorname.name@firma.at", True), ("x@example.com.firma.at", True)])
def test_beispieladressen_gelten_nicht_als_echt(adresse, echt):
    assert ADRESSE.findall(adresse) == [adresse] and (BEISPIEL.search(adresse) is None) is echt
