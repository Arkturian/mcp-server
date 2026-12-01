"""#4582 (Teil von #4580, Vertrag v1): gemini_text liest Belege aus dem Storage im Auftrag des Aufrufers.

Bilder oder PDFs gehen als `storage_ids` hinein. Das Werkzeug signiert sie mit der Identitaet des Agenten
(`/api/agents/self/media-urls`, Post 5782, wie transcribe_audio), schickt die Adressen nur im Rumpf als
`image_paths` an `/ai/gemini` und nie zurueck ins Ergebnis. Lokale Pfade nimmt es nicht an.
Am echten Weg des Werkzeugs; nur `_fetch_json` (Netz) ist eine Attrappe.
"""
import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

S7 = "https://storage.example/storage/media/7?exp=1&kid=k1&sig=geheim7"
S8 = "https://storage.example/storage/media/8?exp=1&kid=k1&sig=geheim8"
ANTWORT = {"text": "Summe 12,40 EUR", "model": "gemini-4-carbon-medium"}


@pytest.fixture
def als_agent():
    import auth
    t = auth._current_agent_name.set("Buchhaltung"), auth._current_is_agent.set(True)
    yield
    auth._current_agent_name.reset(t[0])
    auth._current_is_agent.reset(t[1])


@pytest.fixture
def netz(monkeypatch):
    import server
    stand = {"aufrufe": [], "items": [{"id": 7, "url": S7}, {"id": 8, "url": S8}], "antwort": ANTWORT}

    async def fetch(method, url, **kw):
        stand["aufrufe"].append((url, kw))
        if "media-urls" in url:
            return {"items": stand["items"]}
        if url.endswith("/ai/gemini"):
            return stand["antwort"]
        raise AssertionError(url)

    monkeypatch.setattr(server, "_fetch_json", fetch)
    return stand


def _aufruf(**kw):
    import server
    return asyncio.run(server.ai_gemini_text(prompt="Lies den Beleg als JSON", **kw))


def _ai(netz):
    return [(u, kw) for u, kw in netz["aufrufe"] if u.endswith("/ai/gemini")]


def test_ein_signier_aufruf_und_adressen_nur_im_rumpf(als_agent, netz):
    """Gegenprobe: Vor #4582 kannte gemini_text keine storage_ids (TypeError)."""
    r = _aufruf(storage_ids=[7, 8, 7], model="gemini-4-carbon-medium")
    signier = [kw for u, kw in netz["aufrufe"] if "media-urls" in u]
    assert [kw["json_body"] for kw in signier] == [{"ids": [7, 8]}]                 # ein Aufruf, ohne Doppelte
    ((_, kw),) = _ai(netz)
    assert kw["json_body"]["image_paths"] == [S7, S8]
    assert kw["json_body"]["model"] == "gemini-4-carbon-medium"
    assert r == ANTWORT


def test_signatur_steht_nie_im_ergebnis(als_agent, netz):
    netz["antwort"] = {"text": f"gelesen aus {S7}", "quellen": [S8, {"pfad": S7}]}
    r = _aufruf(storage_ids=[7, 8])
    assert "sig=" not in str(r)
    assert r == {"text": "gelesen aus [signiert]", "quellen": ["[signiert]", {"pfad": "[signiert]"}]}


def test_nicht_gebunden_kein_aufruf_der_api_ai(als_agent, netz):
    netz["items"] = [{"id": 7, "url": S7}, {"id": 8, "error": "not_granted"}]
    assert _aufruf(storage_ids=[7, 8]) == {"error": "not_granted", "ids": [8]}
    assert _ai(netz) == []


def test_fehlende_antwort_zaehlt_als_nicht_gebunden(als_agent, netz):
    netz["items"] = [{"id": 7, "url": S7}]
    assert _aufruf(storage_ids=[7, 9]) == {"error": "not_granted", "ids": [9]}
    assert _ai(netz) == []


def test_nur_fuer_agenten(netz):
    with pytest.raises(Exception, match="requires_agent"):
        _aufruf(storage_ids=[7])
    assert netz["aufrufe"] == []


@pytest.mark.parametrize("ids", [[], list(range(1, 12)), [0], [-3], ["7"], [True], "7"])
def test_ungueltige_ids_vor_jedem_aufruf(als_agent, netz, ids):
    with pytest.raises(ValueError):
        _aufruf(storage_ids=ids)
    assert netz["aufrufe"] == []


def test_zehn_gehen(als_agent, netz):
    netz["items"] = [{"id": i, "url": f"https://storage.example/storage/media/{i}?sig=s{i}"} for i in range(1, 11)]
    _aufruf(storage_ids=list(range(1, 11)))
    assert len(_ai(netz)[0][1]["json_body"]["image_paths"]) == 10


def test_ohne_storage_ids_unveraendert(netz):
    """Ohne Belege: derselbe Rumpf wie bisher, kein Signier-Aufruf, auch ohne Agent."""
    r = _aufruf(system="kurz", model="gemini-4-hydrogen-low")
    ((url, kw),) = netz["aufrufe"]
    assert kw["json_body"] == {"prompt": "Lies den Beleg als JSON", "system": "kurz", "max_tokens": 1000,
                               "temperature": 0.7, "model": "gemini-4-hydrogen-low"}
    assert r == ANTWORT


def test_werkzeug_kennt_keine_lokalen_pfade():
    import inspect

    import server
    assert "image_paths" not in inspect.signature(server.ai_gemini_text).parameters
