"""Nachrichten zwischen Agenten wiederholen, wenn die cloud-api gerade neu startet (#8378).

Ein Neustart dauert rund 20 Sekunden. Bis dahin scheiterte `send_message` und der Absender musste es selbst noch einmal versuchen. Wiederholt
wird nur, was sicher nicht doppelt ankommt:
  - Die Verbindung wurde abgelehnt, oder die cloud-api sagt selbst, dass nichts hinausging (`NICHT_GESENDET`).
  - Sonst (502, 503, 504 vom nginx davor, abgerissene Verbindung) nur, wenn diese cloud-api die `sende_kennung` kennt. Das sagt sie mit
    `kennung_gilt` in ihrer letzten Antwort, auch in einer Absage. Eine aeltere Fassung liesse dieselbe Nachricht zweimal zu.
Wer nach einem ungewissen Versuch wiederholt, sagt es dazu (`sende_unklar`): Kann die cloud-api ihr Buch dann nicht lesen, sendet sie nicht.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Awaitable, Callable, Dict

import httpx

logger = logging.getLogger("mcp-server.sende_wiederholung")

PAUSEN_S = (1.0, 2.0, 4.0, 8.0, 8.0, 8.0, 8.0)
GESAMT_S = 45.0                                     # danach beginnt kein neuer Versuch, auch nicht nach einem langen oder spaeten Aufwachen
NICHT_GESENDET = frozenset({"kontakt_nicht_pruefbar", "sendung_laeuft"})
FELD, BELEG, UNKLAR = "sende_kennung", "kennung_gilt", "sende_unklar"


class UpstreamFehler(RuntimeError):
    """Fehlerantwort eines Dienstes. Der Text bleibt wie bisher, dazu der Status und die Kennung des Fehlers (`error` oder `code` im Rumpf);
    `kennung` ist None, wenn der Rumpf kein JSON war, also nicht vom Dienst selbst kam."""

    def __init__(self, text: str, status: int, rumpf: Any = None):
        super().__init__(text)
        self.status = status
        detail = rumpf.get("detail", rumpf) if isinstance(rumpf, dict) else rumpf
        self.kennung = None if rumpf is None else str((detail.get("error") or detail.get("code") or "") if isinstance(detail, dict) else "")


class SendeWiederholung:
    def __init__(self, schlafen: Callable[[float], Awaitable[Any]] = asyncio.sleep, uhr: Callable[[], float] = time.monotonic):
        self._schlafen, self._uhr = schlafen, uhr
        self.kennung_gilt = False

    def darf(self, fehler: Exception) -> bool:
        if _sicher_nicht_gesendet(fehler):
            return True
        if isinstance(fehler, UpstreamFehler):
            return self.kennung_gilt and fehler.kennung is None and fehler.status in (502, 503, 504)
        return self.kennung_gilt and isinstance(fehler, httpx.TransportError)

    async def senden(self, ruf: Callable[[Dict[str, Any]], Awaitable[Any]], rumpf: Dict[str, Any]) -> Any:
        """`ruf(rumpf)` schickt die Nachricht. Alle Versuche tragen dieselbe Kennung."""
        rumpf = {**rumpf, FELD: uuid.uuid4().hex}
        ende = self._uhr() + GESAMT_S
        for versuch, pause in enumerate((*PAUSEN_S, None), 1):
            antwort, fehler = None, None
            try:
                antwort = await ruf(rumpf)
            except Exception as e:                  # noqa: BLE001 -- geht nach der Pruefung unveraendert weiter
                fehler = e
                if not _sicher_nicht_gesendet(e):
                    rumpf = {**rumpf, UNKLAR: True}     # gilt auch fuer alle weiteren Versuche
            if isinstance(antwort, dict):
                self.kennung_gilt = antwort.get(BELEG) is True
            nochmal = self.darf(fehler) if fehler is not None else _abgesagt(antwort)
            if nochmal and pause is not None and self._uhr() + pause <= ende:
                logger.info("send_message: Versuch %d gescheitert (%s), naechster in %.0f s", versuch,
                            _art(fehler) if fehler is not None else antwort["code"], pause)
                await self._schlafen(pause)
                if self._uhr() <= ende:             # ein spaetes Aufwachen beginnt keinen neuen Versuch
                    continue
            if fehler is not None:
                raise fehler
            return {k: v for k, v in antwort.items() if k != BELEG} if isinstance(antwort, dict) else antwort


def _sicher_nicht_gesendet(fehler: Exception) -> bool:
    return isinstance(fehler, (httpx.ConnectError, httpx.ConnectTimeout)) or (
        isinstance(fehler, UpstreamFehler) and fehler.kennung in NICHT_GESENDET)


def _abgesagt(antwort: Any) -> bool:
    """Sagt die Antwort selbst, dass nichts hinausging? `kontakt_nicht_pruefbar` kommt mit HTTP 200 (`error` und `code`), etwa solange der
    Knoten mit den Kontaktregeln neu startet. Eine Liste wird nie wiederholt: Ein Teil ihrer Empfaenger hat die Nachricht schon."""
    return isinstance(antwort, dict) and bool(antwort.get("error")) and antwort.get("code") in NICHT_GESENDET and "ergebnisse" not in antwort


def _art(fehler: Exception) -> str:
    return f"{fehler.status} {fehler.kennung or ''}".strip() if isinstance(fehler, UpstreamFehler) else type(fehler).__name__
