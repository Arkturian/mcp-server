"""privat_agent.py - Gehoert der Aufrufer zu einem privaten Konto? (Projekt 39, Paket I10, Beitrag 6701, #4685)

Das Merkmal fuehrt die auth-api am Konto; Agenten erben es (I3). Zwei Quellen, eine Richtung:
- der Claim `privat` im geprueften JWT (beim Ausstellen gesetzt; ein Agenten-Token gilt ein Jahr),
- fuer Agenten zusaetzlich live `GET /api/v1/auth/rbac/agents/{name}` mit dem JWT des Aufrufers (Feld `privat`),
  zwischengespeichert. Faellt die Abfrage aus, gilt der letzte Stand bis NOTSTAND_S, danach der Claim.

Privat ist, wer in einer der Quellen privat ist. Der Rueckfall fuer alles, was hier nicht erkannt wird, ist die
storage-api (N1): Sie ermittelt die Inhaber eines Uploads selbst aus den Scopes und verschluesselt bzw. weist ab.
"""
from __future__ import annotations

import logging
import time
from typing import Awaitable, Callable, Optional
from urllib.parse import quote

logger = logging.getLogger("mcp-privat")

TTL_S = 60.0
NOTSTAND_S = 900.0
CODE = "privat_konto_unverschluesselt"


class AbfrageFehlgeschlagen(Exception):
    """auth-api lieferte keinen verwertbaren Stand."""


async def _abruf_auth_api(name: str, token: str) -> Optional[bool]:
    """`privat` des Agenten aus auth-api; None, wenn es den Agenten dort nicht gibt."""
    import httpx
    from auth import _auth_api_basis
    url = f"{_auth_api_basis()}/api/v1/auth/rbac/agents/{quote(name, safe='')}"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(url, headers={"Authorization": f"Bearer {token}"})
    except Exception as e:
        raise AbfrageFehlgeschlagen(type(e).__name__) from None
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        raise AbfrageFehlgeschlagen(f"HTTP {r.status_code}")
    try:
        wert = (r.json() or {}).get("privat")
    except Exception:
        raise AbfrageFehlgeschlagen("keine JSON-Antwort") from None
    if not isinstance(wert, bool):
        raise AbfrageFehlgeschlagen("Feld privat fehlt")
    return wert


class PrivatPruefung:
    """Entscheidet fuer den geprueften Aufrufer. Quelle und Uhr kommen ueber den Konstruktor."""

    def __init__(self, abruf: Callable[[str, str], Awaitable[Optional[bool]]] = _abruf_auth_api,
                 uhr: Callable[[], float] = time.monotonic, ttl_s: float = TTL_S, notstand_s: float = NOTSTAND_S):
        self._abruf = abruf
        self._uhr = uhr
        self._ttl_s = ttl_s
        self._notstand_s = notstand_s
        self._stand: dict[str, tuple[float, bool]] = {}

    async def ist_privat(self, *, agent: str, token: str, claim: bool) -> bool:
        if claim:
            return True
        if not agent or not token:
            return False
        jetzt = self._uhr()
        stand = self._stand.get(agent)
        if stand and jetzt - stand[0] < self._ttl_s:
            return stand[1]
        try:
            wert = bool(await self._abruf(agent, token))
        except AbfrageFehlgeschlagen as e:
            if stand and jetzt - stand[0] < self._notstand_s:
                logger.warning("privat-agent: auth-api fuer %s nicht abfragbar (%s), es gilt der Stand von vor "
                               "%.0f s", agent, e, jetzt - stand[0])
                return stand[1]
            logger.warning("privat-agent: auth-api fuer %s nicht abfragbar (%s), es gilt der Claim; die storage-api "
                           "prueft selbst", agent, e)
            return False
        if len(self._stand) > 2000:
            self._stand.clear()
        self._stand[agent] = (jetzt, wert)
        return wert


_PRUEFUNG = PrivatPruefung()


async def aufrufer_privat() -> bool:
    """Ist der gepruefte Aufrufer dieser Anfrage privat? (Claim oder, bei Agenten, auth-api live.)"""
    from auth import current_caller_jwt, current_caller_privat_claim, current_caller_verified_agent
    return await _PRUEFUNG.ist_privat(agent=current_caller_verified_agent(), token=current_caller_jwt(),
                                      claim=current_caller_privat_claim())


def ablehnung(werkzeug: str, ersatz: str = "assets_upload_ticket") -> ValueError:
    """Klare Ablehnung fuer einen Weg, der fuer private Konten nicht verschluesselt ablegen kann."""
    hinweis = f" Verschluesselt hochladen mit {ersatz}." if ersatz else ""
    return ValueError(f"{CODE}: Dein Konto ist privat; {werkzeug} legt nicht verschluesselt ab.{hinweis}")
