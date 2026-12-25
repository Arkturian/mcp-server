"""Gilt der Nachweis dieses Gateways bei der cloud-api? (#8460)

Das Gateway weist sich bei der cloud-api mit `IACP_TOKEN` aus. Vom 18. bis 24.12.2026 stand nach einem Umzug ein
ueberholter Wert in der Umgebung (#8458): Einzelne Werkzeuge scheiterten, und niemand merkte es. Jetzt fragt das Gateway
beim Start und bei jeder Gesundheitsprobe selbst nach.

Gefragt wird `GET /api/sendetor/stand`: nur lesend, prueft genau diesen Kopf und antwortet 200 oder 401. Eine eigene Route
in der cloud-api braucht es dafuer nicht. Der Wert steht nie in einer Antwort oder im Journal, der Rumpf wird nicht gelesen.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Optional

import httpx

from gesundheit_proben import NICHT_EINGERICHTET

logger = logging.getLogger(__name__)

GILT, UNGUELTIG, NICHT_GEPRUEFT = "gilt", "ungueltig", "nicht_geprueft"
PFAD = "/api/sendetor/stand"
FRIST_S = 10.0


async def _status_holen(url: str, kopf: dict) -> int:
    async with httpx.AsyncClient(timeout=FRIST_S) as client:
        return (await client.get(url, headers=kopf)).status_code


class GatewayNachweis:
    """Letztes Urteil ueber den eigenen Nachweis. `adresse` und `token` werden bei jeder Pruefung neu gelesen."""

    def __init__(self, adresse: Callable[[], str], token: Callable[[], str],
                 holen: Optional[Callable[[str, dict], Awaitable[int]]] = None) -> None:
        self._adresse, self._token, self._holen = adresse, token, holen or _status_holen
        self.stand = NICHT_GEPRUEFT

    async def pruefen(self) -> str:
        """Einmal fragen. Nur 200, 401 und 403 sind ein Urteil; alles andere heisst nicht geprueft, nie „gilt“."""
        token = self._token()
        if not token:
            return self._setzen(NICHT_GEPRUEFT, "IACP_TOKEN ist nicht gesetzt")
        try:
            status = await self._holen(self._adresse().rstrip("/") + PFAD, {"X-IACP-Token": token})
        except httpx.HTTPError as e:
            return self._setzen(NICHT_GEPRUEFT, f"cloud-api nicht erreichbar ({type(e).__name__})")
        if status == 200:
            return self._setzen(GILT, "")
        if status in (401, 403):
            return self._setzen(UNGUELTIG, f"HTTP {status}")
        return self._setzen(NICHT_GEPRUEFT, f"cloud-api antwortet HTTP {status}")

    def _setzen(self, neu: str, grund: str) -> str:
        if neu != self.stand or (neu == NICHT_GEPRUEFT and grund):
            if neu == UNGUELTIG:
                logger.error("Nachweis des Gateways gilt nicht (%s): IACP_TOKEN passt nicht zur cloud-api. "
                             "Werkzeuge der Agenten scheitern, bis der Wert in der Umgebungsdatei stimmt.", grund)
            elif neu == GILT:
                logger.info("Nachweis des Gateways gilt")
            else:
                logger.warning("Nachweis des Gateways nicht geprueft: %s", grund)
        self.stand = neu
        return neu

    async def beim_start(self, versuche: int = 10, pause_s: float = 30.0) -> None:
        """Pruefen, bis es ein Urteil gibt. Startet die cloud-api gleichzeitig neu, ist sie erst nach einer Weile da."""
        for nr in range(versuche):
            if await self.pruefen() != NICHT_GEPRUEFT or not self._token():
                return
            if nr + 1 < versuche:
                await asyncio.sleep(pause_s)

    async def probe(self) -> Any:
        """Fuer GET /health: ungueltig ist ein Fehler. Ohne Urteil zaehlt die Probe nicht, dann klemmt ein anderer Dienst."""
        stand = await self.pruefen()
        if stand == UNGUELTIG:
            raise RuntimeError("gateway_nachweis_ungueltig")
        return {"stand": stand} if stand == GILT else NICHT_EINGERICHTET
