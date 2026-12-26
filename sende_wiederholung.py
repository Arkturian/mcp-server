"""Nachrichten zwischen Agenten wiederholen, wenn die cloud-api gerade neu startet (#8378).

Ein Neustart dauert rund 20 Sekunden. Bis dahin scheiterte `send_message` und der Absender musste es selbst noch einmal versuchen. Wiederholt
wird nur, was sicher nicht doppelt ankommt:
  - Die Verbindung wurde abgelehnt, oder die cloud-api sagt selbst, dass nichts hinausging (`NICHT_GESENDET`).
  - Sonst (502, 503, 504 vom nginx davor, abgerissene Verbindung) nur, wenn diese cloud-api die `sende_kennung` kennt. Das sagt sie mit
    `kennung_gilt` in ihrer letzten Antwort. Eine aeltere Fassung liesse dieselbe Nachricht zweimal zu.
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
GESAMT_S = 45.0                                     # danach beginnt kein neuer Versuch, auch wenn ein Versuch selbst lange hing
NICHT_GESENDET = frozenset({"kontakt_nicht_pruefbar", "sendung_laeuft"})
FELD, BELEG = "sende_kennung", "kennung_gilt"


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
        if isinstance(fehler, (httpx.ConnectError, httpx.ConnectTimeout)):
            return True
        if isinstance(fehler, UpstreamFehler):
            if fehler.kennung in NICHT_GESENDET:
                return True
            return self.kennung_gilt and fehler.kennung is None and fehler.status in (502, 503, 504)
        return self.kennung_gilt and isinstance(fehler, httpx.TransportError)

    async def senden(self, ruf: Callable[[Dict[str, Any]], Awaitable[Any]], rumpf: Dict[str, Any]) -> Any:
        """`ruf(rumpf)` schickt die Nachricht. Alle Versuche tragen dieselbe Kennung."""
        rumpf = {**rumpf, FELD: uuid.uuid4().hex}
        beginn = self._uhr()
        for versuch, pause in enumerate((*PAUSEN_S, None), 1):
            try:
                antwort = await ruf(rumpf)
            except Exception as fehler:             # noqa: BLE001 -- geht nach der Pruefung unveraendert weiter
                if pause is None or not self.darf(fehler) or self._uhr() - beginn + pause > GESAMT_S:
                    raise
                logger.info("send_message: Versuch %d gescheitert (%s), naechster in %.0f s", versuch, _art(fehler), pause)
                await self._schlafen(pause)
                continue
            if not isinstance(antwort, dict):
                return antwort
            self.kennung_gilt = antwort.get(BELEG) is True
            return {k: v for k, v in antwort.items() if k != BELEG}


def _art(fehler: Exception) -> str:
    return f"{fehler.status} {fehler.kennung or ''}".strip() if isinstance(fehler, UpstreamFehler) else type(fehler).__name__
