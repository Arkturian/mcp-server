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
        daten = r.json()
    except Exception:
        raise AbfrageFehlgeschlagen("keine JSON-Antwort") from None
    if not isinstance(daten, dict):
        raise AbfrageFehlgeschlagen("keine Agentenzeile")
    if "privat" not in daten:
        return False          # auth-api vor 6701/I3 kennt das Merkmal nicht: dort ist niemand privat (N1, Cloud-Security)
    wert = daten.get("privat")
    if not isinstance(wert, bool):
        raise AbfrageFehlgeschlagen("Feld privat unlesbar")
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

    async def ist_privat(self, *, agent: str, token: str, claim: bool) -> Optional[bool]:
        """True/False; None, wenn sich der Status eines Agenten gerade nicht klaeren laesst (auth-api faellt aus,
        kein verwertbarer Stand). Was der Aufrufer daraus macht, entscheidet er (`aufrufer_privat`)."""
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
            # Ein gelernter Stand "privat" gilt unbefristet: Abschalten geht nur an der auth-api selbst (I3, mit TOTP),
            # also nicht, waehrend sie ausfaellt (Cloud-Security M1a). "Nicht privat" gilt bis NOTSTAND_S.
            if stand and (stand[1] or jetzt - stand[0] < self._notstand_s):
                logger.warning("privat-agent: auth-api fuer %s nicht abfragbar (%s), es gilt der Stand von vor "
                               "%.0f s", agent, e, jetzt - stand[0])
                return stand[1]
            logger.warning("privat-agent: auth-api fuer %s nicht abfragbar (%s), Status ungeklaert", agent, e)
            return None
        if len(self._stand) > 2000:
            # Positive Eintraege bleiben (M1a); geraeumt werden nur die nicht privaten.
            self._stand = {k: v for k, v in self._stand.items() if v[1]}
        self._stand[agent] = (jetzt, wert)
        return wert


_PRUEFUNG = PrivatPruefung()


class StatusUngeklaert(Exception):
    """Der Status des Agenten liess sich nicht klaeren; ein Weg ohne Rueckfall dahinter lehnt dann ab."""


async def aufrufer_privat(*, bei_ausfall_abweisen: bool = False) -> bool:
    """Ist der gepruefte Aufrufer dieser Anfrage privat? (Claim oder, bei Agenten, auth-api live.)

    Ungeklaert (auth-api faellt aus, kein Stand): Fuer Storage-Wege gilt der Claim, denn die storage-api prueft
    selbst (N1). Wege ohne solchen Rueckfall (LLM-TIME) setzen `bei_ausfall_abweisen` und bekommen
    StatusUngeklaert (Cloud-Security M1b)."""
    from auth import current_caller_jwt, current_caller_privat_claim, current_caller_verified_agent
    wert = await _PRUEFUNG.ist_privat(agent=current_caller_verified_agent(), token=current_caller_jwt(),
                                      claim=current_caller_privat_claim())
    if wert is None:
        if bei_ausfall_abweisen:
            raise StatusUngeklaert("privat_status_unbekannt")
        return False
    return wert


def ablehnung(werkzeug: str, ersatz: str = "assets_upload_ticket") -> ValueError:
    """Klare Ablehnung fuer einen Weg, der fuer private Konten nicht verschluesselt ablegen kann."""
    hinweis = f" Verschluesselt hochladen mit {ersatz}." if ersatz else ""
    return ValueError(f"{CODE}: Dein Konto ist privat; {werkzeug} legt nicht verschluesselt ab.{hinweis}")
