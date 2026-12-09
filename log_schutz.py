"""#5843: Keine Werte aus URL-Abfragen im Journal des Gateways.

httpx (0.28.1) schreibt jede Anfrage als INFO "HTTP Request: GET <volle URL> ...". Bei signierten Storage-Links
(`assets_download`, `media_view`, Import) stand so `?exp=...&kid=...&sig=...` im Journal: 15 Minuten lang kann damit
jeder, der das Journal liest, die Datei holen, auch private.

`OhneUrlWerte` ersetzt in jeder URL einer Meldung die Werte der Abfrage durch `***`; die Namen bleiben
(`.../storage/media/9?exp=***&kid=***&sig=***`), damit erkennbar bleibt, was abgerufen wurde. `einrichten()` haengt den
Filter an die Logger von httpx und httpcore (greift vor jedem Handler) und an die Handler des Wurzel-Loggers (eigene
Meldungen mit URL).
"""
from __future__ import annotations

import logging
import re

MASKE = "***"
QUELL_LOGGER = ("httpx", "httpcore")

# URL mit Abfrage: Schema, alles bis "?", dann die Abfrage bis Leerraum, Anfuehrungszeichen, spitze Klammer oder "#".
_URL_MIT_ABFRAGE = re.compile(r"(?P<basis>[a-zA-Z][a-zA-Z0-9+.-]*://[^\s?#\"'<>]+)\?(?P<abfrage>[^\s#\"'<>]*)")
_PAAR = re.compile(r"(?P<name>[^&=]*)(?P<rest>=[^&]*)?")


def _abfrage_maskieren(abfrage: str) -> str:
    teile = []
    for teil in abfrage.split("&"):
        m = _PAAR.fullmatch(teil)
        name = m.group("name") if m else teil
        teile.append(f"{name}={MASKE}" if (m and m.group("rest") is not None) else (MASKE if name else ""))
    return "&".join(teile)


def ohne_url_werte(text: str) -> str:
    """Ersetzt in jeder URL von `text` die Werte der Abfrage durch `***`."""
    return _URL_MIT_ABFRAGE.sub(lambda m: f"{m.group('basis')}?{_abfrage_maskieren(m.group('abfrage'))}", text)


class OhneUrlWerte(logging.Filter):
    """Schreibt die fertige Meldung ohne Abfragewerte zurueck in den Eintrag. Laesst jeden Eintrag durch."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "_ohne_url_werte", False):
            return True
        try:
            meldung = record.getMessage()
        except Exception:                      # noqa: BLE001 - kaputte Formatierung meldet logging selbst
            return True
        neu = ohne_url_werte(meldung)
        if neu != meldung:
            record.msg, record.args = neu, ()
        record._ohne_url_werte = True
        return True


def einrichten() -> OhneUrlWerte:
    """Haengt einen gemeinsamen Filter an die Quell-Logger und an die Handler des Wurzel-Loggers. Mehrfacher Aufruf
    haengt nichts doppelt an."""
    vorhanden = [f for f in logging.getLogger(QUELL_LOGGER[0]).filters if isinstance(f, OhneUrlWerte)]
    flt = vorhanden[0] if vorhanden else OhneUrlWerte()
    ziele = [logging.getLogger(n) for n in QUELL_LOGGER] + list(logging.getLogger().handlers)
    for ziel in ziele:
        if not any(isinstance(f, OhneUrlWerte) for f in ziel.filters):
            ziel.addFilter(flt)
    return flt
