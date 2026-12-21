"""#5843 (Cloud-worker2, Zweitpruefung #167): Das Gateway schrieb signierte Storage-Links samt `sig=` ins Journal.

httpx 0.28.1 meldet jede Anfrage als INFO "HTTP Request: GET <volle URL> ...". Nach dem Laden von `server` stehen im Log
nur noch die Namen der Abfrage, nie ihre Werte; Pfad und Status bleiben.
"""
from __future__ import annotations

import logging
import os

import httpx
import pytest

os.environ.setdefault("MCP_SERVERS", "ai")
import server  # noqa: E402,F401  - richtet den Schutz ein wie im Dienst
import log_schutz  # noqa: E402

GEHEIM = "GEHEIMsig5843xyz"


def _abruf(url: str) -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"x"))) as c:
        c.get(url)


def test_httpx_anfrage_ohne_signatur_im_log(caplog):
    """Seit #4647 steht httpx im Dienst auf WARNING. Die Maske muss auch halten, wenn jemand INFO wieder einschaltet."""
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.INFO, logger="httpx")
    _abruf(f"https://api-storage.example/storage/media/9?exp=1795172586&kid=k1&sig={GEHEIM}")
    zeilen = [r.getMessage() for r in caplog.records if r.name == "httpx"]
    assert zeilen, "httpx hat nichts gemeldet -- die Probe prueft dann nichts"
    text = "\n".join(zeilen)
    assert GEHEIM not in text and "1795172586" not in text, text
    assert "/storage/media/9?exp=***&kid=***&sig=***" in text and "200 OK" in text, text


def test_eigene_meldung_ueber_den_wurzel_handler(capsys):
    """Auch eine eigene Meldung mit URL (etwa `HTTP error %s %s`) kommt ueber den Handler aus basicConfig ohne Werte an."""
    log = logging.getLogger("arkturian-mcp")
    wurzel = logging.getLogger()
    assert any(isinstance(f, log_schutz.OhneUrlWerte) for h in wurzel.handlers for f in h.filters)
    datensatz = log.makeRecord(log.name, logging.ERROR, __file__, 1, "HTTP error %s %s: %s",
                               ("GET", f"https://s.example/m/7?sig={GEHEIM}&token=abc", "kaputt"), None)
    for h in wurzel.handlers:
        h.handle(datensatz)
    assert GEHEIM not in datensatz.getMessage() and "token=***" in datensatz.getMessage()


@pytest.mark.parametrize("ein,aus", [
    ("GET https://h/x?a=1&b=2 ok", "GET https://h/x?a=***&b=*** ok"),
    ('url="https://h/x?sig=s"', 'url="https://h/x?sig=***"'),
    ("https://h/x?nackt", "https://h/x?***"),
    ("https://h/x?a=1#frag", "https://h/x?a=***#frag"),
    ("ohne URL, mit ?frage=ja", "ohne URL, mit ?frage=ja"),
    ("https://h/x ohne Abfrage", "https://h/x ohne Abfrage"),
])
def test_maskierung(ein, aus):
    assert log_schutz.ohne_url_werte(ein) == aus


def test_einrichten_haengt_nichts_doppelt_an():
    log_schutz.einrichten()
    log_schutz.einrichten()
    for name in log_schutz.QUELL_LOGGER:
        assert sum(isinstance(f, log_schutz.OhneUrlWerte) for f in logging.getLogger(name).filters) == 1
