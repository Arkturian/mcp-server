"""Rechte-Werkzeuge für den Rechte-Agenten einer Instanz (#4809, Anlass #4765).

Steward (Kundeninstanz, `rechte:verwalten`) und AuthAPI (Kern) arbeiten damit über MCP statt mit dem eigenen
Token gegen REST. Die Werkzeuge reichen nur durch, mit dem Ausweis des Aufrufers:
- auth-api: `/api/v1/auth/rbac/rechte/{anfordern,entziehen,rolle,vermerke}` und
  `/api/v1/auth/rbac/agents/{name}/permissions`;
- cloud-api: `/api/rbac-freigaben` (Karte an den Menschen, #4744).

Rechte prüft das Gateway nicht, das tun auth-api (`rechte:verwalten` aus der Datenbank, `nur_authapi`,
`rights:audit:read`, der Guard mit der Freigabe) und cloud-api (`rbac:approvals:request`). Jede HTTP-Antwort kommt
unverändert als `{http_status, antwort}` zurück, auch 409 mit `entscheidet` und 403 mit Grund. Ohne Ausweis des
Aufrufers geht keine Anfrage hinaus; das stellt der Transport sicher.
"""
import re
from typing import Any, Awaitable, Callable, Dict, Optional
from urllib.parse import quote

# transport(method, pfad, *, json_body=None, params=None) -> {"http_status": int, "antwort": Any}
Transport = Callable[..., Awaitable[Dict[str, Any]]]

RECHTE = "/api/v1/auth/rbac/rechte"
AGENTEN = "/api/v1/auth/rbac/agents"
FREIGABEN = "/api/rbac-freigaben"

# Wer die Werkzeuge in tools/list sieht (werkzeug_sichtbarkeit), wörtlich im Token: der Rechte-Agent einer
# Kundeninstanz (`app.cli role verwalter`) bzw. am Kern AuthAPI (Katalog: nur_ressource=agent:AuthAPI).
SICHTBAR_MIT = ("rechte:verwalten", "rbac:approvals:request")
WERKZEUGE = ("rechte_anfordern", "rechte_entziehen", "rechte_rolle", "rechte_vermerke",
             "rbac_freigabe_anlegen", "rechte_nach_ja_setzen")

_CHANGE = re.compile(r"(add|remove)_permission:(\S+)")

ANTWORT = ("Antwort: `{http_status, antwort}` genau wie von oben, auch 409 (`entscheidet`: der Mensch, der "
           "entscheidet) und 403 mit Grund.")
FELDER = ("`im_auftrag_von`: wer es braucht (`agent:<Name>` oder `mensch:<Mail>`); `auftrag`: prüfbarer Bezug "
          "(Issue, Nachricht); `begruendung` optional.")


def _seg(value: Any) -> str:
    s = str(value or "").strip()
    if not s:
        raise ValueError("leerer Name")
    return quote(s, safe="")


def _ohne_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def neue_liste(alt: list, change: str) -> Optional[list]:
    """Die Sonderrechte nach genau dieser einen Änderung, oder None, wenn sie schon erreicht ist.

    `change` hat dieselbe Form wie auf der Karte und im Guard der auth-api: `add_permission:<recht>` oder
    `remove_permission:<recht>`. Anders geformt: ValueError, es geht keine Anfrage hinaus."""
    treffer = _CHANGE.fullmatch(str(change or "").strip())
    if not treffer:
        raise ValueError("change_ungueltig: erwartet add_permission:<recht> oder remove_permission:<recht>")
    art, recht = treffer.groups()
    if art == "add":
        return None if recht in alt else [*alt, recht]
    return [p for p in alt if p != recht] if recht in alt else None


def register_rechte_tools(mcp, auth: Transport, cloud: Transport) -> None:
    """Meldet die Rechte-Werkzeuge auf `mcp` an. `auth` spricht die auth-api, `cloud` die cloud-api der Instanz."""

    @mcp.tool(name="rechte_anfordern", description=f"""Ein Recht für einen Agenten eintragen lassen.
        `ressource`: `agent:<Name>` (am Kern auch `role:`/`service:`), `recht` wörtlich, `fuer`: wofür.
        Technische Rechte trägt die auth-api sofort ein (201, signierter Vermerk); sonst 409 mit `entscheidet`.
        {FELDER} {ANTWORT}""")
    async def rechte_anfordern(ressource: str, recht: str, im_auftrag_von: str, fuer: str, auftrag: str,
                               begruendung: Optional[str] = None) -> Dict[str, Any]:
        return await auth("POST", f"{RECHTE}/anfordern", json_body=_ohne_none({
            "ressource": ressource, "recht": recht, "im_auftrag_von": im_auftrag_von, "fuer": fuer,
            "auftrag": auftrag, "begruendung": begruendung}))

    @mcp.tool(name="rechte_entziehen", description=f"""Genau dieses eine Recht wegnehmen.
        `ressource`: `agent:<Name>` (am Kern auch `role:`/`service:`). {FELDER} {ANTWORT}""")
    async def rechte_entziehen(ressource: str, recht: str, im_auftrag_von: str, auftrag: str,
                               begruendung: Optional[str] = None) -> Dict[str, Any]:
        return await auth("POST", f"{RECHTE}/entziehen", json_body=_ohne_none({
            "ressource": ressource, "recht": recht, "im_auftrag_von": im_auftrag_von, "auftrag": auftrag,
            "begruendung": begruendung}))

    @mcp.tool(name="rechte_rolle", description=f"""Einem Agenten der Instanz eine Rolle geben (`rolle`:
        `<abteilung>/<slug>`). Sind alle Rechte der Rolle technisch, gilt sie sofort; sonst 409 an den Inhaber.
        {FELDER} {ANTWORT}""")
    async def rechte_rolle(agent: str, rolle: str, im_auftrag_von: str, auftrag: str,
                           begruendung: Optional[str] = None) -> Dict[str, Any]:
        return await auth("POST", f"{RECHTE}/rolle", json_body=_ohne_none({
            "agent": agent, "rolle": rolle, "im_auftrag_von": im_auftrag_von, "auftrag": auftrag,
            "begruendung": begruendung}))

    @mcp.tool(name="rechte_vermerke", description=f"""Die signierten Vermerke der Rechte-Regel lesen, optional
        ab `seit` (ISO-Zeitpunkt). Recht `rights:audit:read`. {ANTWORT}""")
    async def rechte_vermerke(seit: Optional[str] = None) -> Dict[str, Any]:
        return await auth("GET", f"{RECHTE}/vermerke", params=_ohne_none({"seit": seit}) or None)

    @mcp.tool(name="rbac_freigabe_anlegen", description=f"""Eine Karte an den Menschen `an` (Mail), der über
        genau eine Änderung entscheidet: `target` `agent:<Name>`, `change` `add_permission:<recht>` oder
        `remove_permission:<recht>`. 202; der Bescheid kommt per IACP, nicht erneut anfragen. Recht
        `rbac:approvals:request` wörtlich. Nach dem Ja: `rechte_nach_ja_setzen` mit demselben `change`. {ANTWORT}""")
    async def rbac_freigabe_anlegen(target: str, change: str, an: str) -> Dict[str, Any]:
        return await cloud("POST", FREIGABEN, json_body={"target": target, "change": change, "an": an})

    @mcp.tool(name="rechte_nach_ja_setzen", description=f"""Nach dem Ja auf einer Karte genau diese eine Änderung
        an den Sonderrechten eines Agenten ausführen (`change` wie auf der Karte). Liest die Sonderrechte und
        schreibt sie mit genau dieser Änderung zurück; der Guard der auth-api verbraucht dabei die Freigabe.
        Hat sich die Liste dazwischen geändert, antwortet er 403. Ist der Zustand schon erreicht, geht nichts
        hinaus: `{{gesendet: false, status: "unveraendert"}}`, die Freigabe bleibt unverbraucht. {ANTWORT}""")
    async def rechte_nach_ja_setzen(agent: str, change: str) -> Dict[str, Any]:
        pfad = f"{AGENTEN}/{_seg(agent)}/permissions"
        neue_liste([], change)                                   # Form prüfen, bevor etwas hinausgeht
        gelesen = await auth("GET", pfad)
        if gelesen.get("http_status") != 200:
            return gelesen
        alt = (gelesen.get("antwort") or {}).get("extra_permissions")
        if not isinstance(alt, list):
            raise ValueError("extra_permissions fehlt in der Antwort der auth-api")
        neu = neue_liste([str(p) for p in alt], change)
        if neu is None:
            return {"gesendet": False, "status": "unveraendert", "extra_permissions": alt}
        return await auth("PUT", pfad, json_body={"extra_permissions": neu})
