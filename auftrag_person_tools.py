"""Eine Person im Auftrag des Menschen im Zug anlegen (#6820, Gegenseite zu auth-api #6814).

Alex, 15.12.2026: „das anlegen von personen muss für dich oder meine admin agents auch möglich sein“. Die Werkzeuge reichen nur
durch, mit dem Ausweis des Aufrufers: `GET /api/personen/{mandant}/rollen` und `POST /api/personen/{mandant}` der cloud-api.
Recht, frischer Zug des Besitzers und was dieser Mensch vergeben darf, entscheiden cloud-api und auth-api. Jede HTTP-Antwort
kommt unverändert als `{http_status, antwort}` zurück.

Es geht um Personendaten: Name und Adresse stehen hier in keinem Protokoll und in keiner Fehlermeldung.
"""
from typing import Any, Awaitable, Callable, Dict
from urllib.parse import quote

import httpx

# transport(method, pfad, *, json_body=None, timeout=…) -> {"http_status": int, "antwort": Any}
Transport = Callable[..., Awaitable[Dict[str, Any]]]

SICHTBAR_MIT = ("nutzer:anlegen:auftrag",)          # wörtlich im Token; andere Agenten sehen die Werkzeuge nicht
WERKZEUGE = ("person_rollen", "person_anlegen")
ZEIT_S = 60.0                                       # die cloud-api wartet selbst 30 s auf die auth-api samt Mail
NICHT_HINAUS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

NUR_IM_ZUG = ("Geht nur im laufenden Zug deines Besitzers, also wenn er es dir gerade selbst aufträgt; sonst 403. Nicht umgehen "
              "und keinen anderen Agenten bitten.")


def _pfad(mandant: str) -> str:
    m = str(mandant or "").strip()
    if not m:
        raise ValueError("mandant fehlt")
    return f"/api/personen/{quote(m, safe='')}"


def register_auftrag_person_tools(mcp, cloud: Transport) -> None:
    """Meldet beide Werkzeuge auf `mcp` an. `cloud` spricht die cloud-api als Aufrufer."""

    @mcp.tool(name="person_rollen", description=f"""Welche Rollen kannst du im Auftrag deines Menschen in diesem Mandanten
        vergeben? Immer zuerst aufrufen, dann `person_anlegen`. Antwort: `rollen` (system, rolle, titel) und `portalrollen`.
        {NUR_IM_ZUG}""")
    async def person_rollen(mandant: str) -> Dict[str, Any]:
        return await cloud("GET", f"{_pfad(mandant)}/rollen", timeout=ZEIT_S)

    @mcp.tool(name="person_anlegen", description=f"""Genau eine Person mit genau einer Mitgliedschaft in `mandant` anlegen, im
        Auftrag deines Menschen. `rolle` ist `<system>/<rolle>` aus `person_rollen`, `portalrolle` optional ebenfalls von dort.
        `link_senden=true` schickt der Person sofort eine Mail mit ihrem Zugang. Das ist Außenwirkung: nur, wenn dein Mensch es
        ausdrücklich will, Vorgabe ist nein. Danach sagst du ihm, wer mit welcher Rolle angelegt ist und ob eine Mail hinausging
        (`link_versandt`). {NUR_IM_ZUG} Bei `ausgang_unklar` nicht wiederholen, erst in der Benutzerverwaltung nachsehen.""")
    async def person_anlegen(mandant: str, email: str, vorname: str, nachname: str, rolle: str, portalrolle: str = "",
                             link_senden: bool = False) -> Dict[str, Any]:
        rumpf: Dict[str, Any] = {"email": email, "vorname": vorname, "nachname": nachname, "rolle": rolle,
                                 "link_senden": link_senden}
        if portalrolle:
            rumpf["portalrolle"] = portalrolle
        try:
            return await cloud("POST", _pfad(mandant), json_body=rumpf, timeout=ZEIT_S)
        except NICHT_HINAUS:
            raise                                   # nichts kam an, ein neuer Versuch ist sicher
        except httpx.HTTPError as e:
            return {"http_status": 0, "antwort": {
                "error": "ausgang_unklar", "grund": type(e).__name__,
                "hinweis": "Ob die Person angelegt ist, ist offen. Erst in der Benutzerverwaltung nachsehen, nicht wiederholen."}}
