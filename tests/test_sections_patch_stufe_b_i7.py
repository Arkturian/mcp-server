"""Stufe B (Projekt 43, Paket 6725/I7): `sections_patch` auf einem Aufgaben-Abschnitt.

Der Aufruf geht unverändert an die content-api. Betrifft er Status, `wartet_*` oder `assignee` eines
`task`-Abschnitts der project-api (`aufgabe_id` oder `planschluessel`), trägt die Antwort den Hinweis auf
`paket_status`, und eine Warnzeile mit fester Marke entsteht (Messwert für I12/I12a). Andere Abschnitte und
andere Felder bleiben still.
"""
import asyncio
import logging
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

PAKET = {"id": "t-562624f27c5b", "type": "task", "status": "in_progress",
         "attrs": {"assignee": "Cloud-worker", "planschluessel": "I7", "plan": "p-5f085fe3af6b",
                   "status": "in_progress"}}
MENSCHENAUFGABE = {"id": "t-aaa", "type": "task", "status": "open", "attrs": {"aufgabe_id": "32", "assignee": "user:x"}}
FREIE_AUFGABE = {"id": "t-bbb", "type": "task", "status": "open", "attrs": {"assignee": "Writer"}}
FRAGE = {"id": "q-ccc", "type": "question", "status": "open", "attrs": {"planschluessel": "I7"}}


@pytest.fixture
def patch(monkeypatch):
    import auth
    import server
    aufrufe = []
    state = {"antwort": PAKET}

    async def _fetch(method, url, **kw):
        aufrufe.append((method, url, kw.get("json_body")))
        return state["antwort"]

    monkeypatch.setattr(server, "_fetch_json", _fetch)
    monkeypatch.setattr(auth, "current_caller_verified_agent", lambda: "Cloud-worker")

    def rufe(antwort, **args):
        state["antwort"] = antwort
        return asyncio.run(server.content_sections_patch(post_id=6725, section_id=antwort["id"], **args))

    return rufe, aufrufe


@pytest.mark.parametrize("args", [
    {"status": "in_progress"},
    {"attrs": {"wartet_auf": "agent:Cloud-release", "wartet_was": "Takt", "wartet_kurz": "Takt abwarten"}},
    {"attrs": {"assignee": "Cloud"}},
])
def test_paket_abschnitt_bekommt_hinweis_und_warnzeile(patch, caplog, args):
    rufe, aufrufe = patch
    with caplog.at_level(logging.WARNING, logger="aufgaben-uebergang"):
        ergebnis = rufe(PAKET, **args)
    assert "paket_status" in ergebnis["hinweis"]
    assert ergebnis["id"] == PAKET["id"] and ergebnis["attrs"] == PAKET["attrs"]   # Antwort sonst unverändert
    assert aufrufe and aufrufe[0][0] == "PATCH" and aufrufe[0][1].endswith("/api/v1/posts/6725/sections/t-562624f27c5b")
    zeilen = [r.getMessage() for r in caplog.records if r.name == "aufgaben-uebergang"]
    assert len(zeilen) == 1
    assert zeilen[0].startswith("stufe_b_sections_patch agent=Cloud-worker post=6725 section=t-562624f27c5b felder=")


def test_menschenaufgabe_ebenso(patch, caplog):
    rufe, _ = patch
    with caplog.at_level(logging.WARNING, logger="aufgaben-uebergang"):
        ergebnis = rufe(MENSCHENAUFGABE, status="resolved")
    assert "hinweis" in ergebnis
    assert "felder=status" in caplog.records[-1].getMessage()


@pytest.mark.parametrize("antwort,args", [
    (FREIE_AUFGABE, {"status": "resolved"}),            # task ohne Aufgabe der project-api
    (FRAGE, {"status": "resolved"}),                    # keine Aufgabe, auch mit planschluessel
    (PAKET, {"attrs": {"priority": "high"}}),           # Feld, das nicht der project-api gehört
])
def test_ohne_aufgabe_oder_fremdes_feld_still(patch, caplog, antwort, args):
    rufe, aufrufe = patch
    with caplog.at_level(logging.WARNING, logger="aufgaben-uebergang"):
        ergebnis = rufe(antwort, **args)
    assert "hinweis" not in ergebnis
    assert not [r for r in caplog.records if r.name == "aufgaben-uebergang"]
    assert len(aufrufe) == 1


def test_fehler_der_content_api_bleibt_fehler(monkeypatch, caplog):
    import server

    async def _fetch(method, url, **kw):
        raise RuntimeError("Upstream 403 from PATCH: forbidden")

    monkeypatch.setattr(server, "_fetch_json", _fetch)
    with caplog.at_level(logging.WARNING, logger="aufgaben-uebergang"), pytest.raises(RuntimeError):
        asyncio.run(server.content_sections_patch(post_id=6725, section_id="t-562624f27c5b", status="resolved"))
    assert not [r for r in caplog.records if r.name == "aufgaben-uebergang"]
