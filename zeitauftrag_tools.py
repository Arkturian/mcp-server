"""Zeitaufträge als Werkzeuge am Server `cloud` (#7078, Owner swfme-api: SWFME).

Ein Zeitauftrag weckt zu festen Zeiten einen Agenten der eigenen Instanz mit einem festen Text (IACP). Die swfme-api
der Instanz führt sie (`/api/zeitauftraege`), prüft Rechte, Mandant, Schalter `swfme.zeitauftraege` und Grenzen. Diese
Werkzeuge reichen nur durch, mit dem Ausweis des aufrufenden Agenten.

`ZeitauftragKlient` hat keine Vorgabe-Adresse (wie `DriveKlient`, #5242 M3): Ist `SWFME_API_BASE` am Gateway nicht
gesetzt, antwortet jedes Werkzeug `swfme_nicht_eingerichtet`, und kein Agenten-JWT verlässt den Gateway. So landet
der Ausweis eines Kundenagenten nie bei der Engine einer anderen Instanz.
"""

import re
from typing import Any, Callable, Dict, Optional

import httpx

PFAD = "/api/zeitauftraege"
ZEIT_S = 30.0
_CODE = re.compile(r"^[a-z][a-z0-9_]{2,80}$")

RECHT = (
    "Recht: `swfme:zeitauftrag:eigene` (nur Aufträge an dich selbst) oder `swfme:zeitauftrag:verwalten` (Steward: an "
    "Agenten des eigenen Mandanten). Fehlt es, kommt 403; nicht umgehen, das Recht beim Steward bzw. AuthAPI beantragen."
)
RECHT_LESEN = (
    "Recht: `swfme:zeitauftrag:eigene` (nur Aufträge an dich selbst) oder `swfme:read` (alle deines Mandanten). Fehlt "
    "es, kommt 403; nicht umgehen."
)
NUR_WENN = (
    "Vorbedingung `nur_wenn` (#7684): `{\"neue_post\": \"<Kennung des Postfachs>\"}` weckt nur, wenn comm dort neue Post "
    "meldet; ohne neue Post kostet der Termin keinen Zug. Die Form prüft die Engine (422 `zeitauftrag_ungueltig` mit "
    "`grund`, etwa `postfach_weg_nicht_unterstuetzt`)."
)
KOSTEN = (
    "Kosten: Jeder Termin weckt den Agenten, also einen Zug. Die Antwort nennt `weckrufe_je_tag`; alle 15 Minuten "
    "sind 96 Züge am Tag. Reicht ein Ereignis (etwa eine eingehende Mail), ist das sparsamer."
)


def _fehler(code: str, detail: Any, status: int) -> Dict[str, Any]:
    return {"error": code, "detail": detail, "status": status}


def _code_aus(detail: Any, status: int) -> str:
    """Den maschinenlesbaren Code der Engine übernehmen: `{"fehler": …}` oder ein Code als Text, sonst http_<status>."""
    if isinstance(detail, dict) and isinstance(detail.get("fehler"), str):
        return detail["fehler"]
    if isinstance(detail, str) and _CODE.fullmatch(detail):
        return detail
    return f"http_{status}"


class ZeitauftragKlient:
    """Spricht die swfme-api der eigenen Instanz mit dem Ausweis des aufrufenden Agenten.

    Args:
        basis: SWFME_API_BASE des Gateways; leer heißt „auf dieser Instanz nicht eingerichtet“.
        kopf: liefert die Kopfzeilen mit dem JWT des Aufrufers, wirft ValueError ohne Aufrufer.
        neuer_client: Fabrik für httpx-Clients (Tests geben eine Attrappe).
    """

    def __init__(self, basis: str, kopf: Callable[[], Dict[str, str]],
                 neuer_client: Callable[..., httpx.AsyncClient] = httpx.AsyncClient) -> None:
        self._basis = (basis or "").strip().rstrip("/")
        self._kopf = kopf
        self._neu = neuer_client

    async def rufen(self, method: str, endpoint: str = "", json_body: Optional[Dict[str, Any]] = None) -> Any:
        """Antwort der Engine; Fehler als {error, detail, status} mit dem `detail` der Engine unverändert."""
        if not self._basis:
            return _fehler("swfme_nicht_eingerichtet",
                           "Auf dieser Instanz ist keine swfme-api eingetragen (SWFME_API_BASE fehlt am Gateway).", 503)
        try:
            kopf = self._kopf()
        except ValueError:
            return _fehler("ausweis_fehlt", "Zeitaufträge gehen nur mit dem Ausweis des aufrufenden Agenten.", 401)
        try:
            async with self._neu(timeout=ZEIT_S) as c:
                r = await c.request(method, f"{self._basis}{PFAD}{endpoint}", headers=kopf, json=json_body)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return _fehler("swfme_nicht_erreichbar", "Die swfme-api der Instanz ist nicht erreichbar, nichts geschah.", 503)
        except httpx.HTTPError as e:
            if method == "GET":
                return _fehler("swfme_nicht_erreichbar", f"Keine Antwort der swfme-api ({type(e).__name__}).", 503)
            return _fehler("ausgang_unklar",
                           f"Keine Antwort der swfme-api ({type(e).__name__}). Ob die Änderung ankam, ist offen: erst "
                           "mit `zeitauftraege` nachsehen, nicht blind wiederholen.", 0)
        try:
            body = r.json()
        except ValueError:
            body = {"detail": (r.text or "")[:500]}
        if r.status_code >= 400:
            detail = body.get("detail") if isinstance(body, dict) else body
            return _fehler(_code_aus(detail, r.status_code), detail, r.status_code)
        # Erfolg nur mit 2xx in der erwarteten Form (Cloud-worker2 35841 M1): Liste beim Lesen, Objekt mit
        # ganzzahliger id beim Schreiben. Umleitungen folgt der Klient nicht (httpx-Vorgabe), sie zaehlen hier mit.
        if method == "GET":
            if 200 <= r.status_code < 300 and isinstance(body, list):
                return body
            return _fehler("swfme_antwort_unerwartet",
                           f"Die swfme-api antwortete mit HTTP {r.status_code} ohne die erwartete Liste.", 502)
        if (200 <= r.status_code < 300 and isinstance(body, dict)
                and isinstance(body.get("id"), int) and not isinstance(body.get("id"), bool)):
            return body
        return _fehler("ausgang_unklar",
                       f"Die swfme-api antwortete mit HTTP {r.status_code} ohne bestätigten Zeitauftrag. Ob die "
                       "Änderung ankam, ist offen: erst mit `zeitauftraege` nachsehen, nicht blind wiederholen.", 0)


def register_zeitauftrag_tools(mcp, klient: ZeitauftragKlient) -> None:
    """Meldet die vier Werkzeuge auf `mcp` (Server `cloud`) an."""

    @mcp.tool(name="zeitauftraege", description=f"""Deine Zeitaufträge auflisten: id, an, cron, zone, text, aktiv,
        naechster Termin und `weckrufe_je_tag`. Mit `swfme:zeitauftrag:eigene` siehst du nur die an dich selbst, mit
        `swfme:read` alle deines Mandanten. {RECHT_LESEN}""")
    async def zeitauftraege() -> Any:
        return await klient.rufen("GET")

    @mcp.tool(name="zeitauftrag_anlegen", description=f"""Einen Zeitauftrag anlegen: Zu jedem Termin von `cron`
        (5 Felder, Minute Stunde Tag Monat Wochentag, in `zone`) bekommt der Agent `an` den Text `text` als Nachricht.
        Leg ihn nur an, wenn dein Mensch es ausdrücklich will, und nenn ihm danach `weckrufe_je_tag` aus der Antwort.
        Nur Agenten des eigenen Mandanten; mit `swfme:zeitauftrag:eigene` nur du selbst und mindestens 15 Minuten
        zwischen zwei Weckrufen, mit `swfme:zeitauftrag:verwalten` mindestens 5. Höchstens 3 aktive Aufträge je Agent.
        Text höchstens 2000 Zeichen. Geht nur, wenn die Instanz Zeitaufträge eingeschaltet hat (sonst 403
        `zeitauftraege_aus`). {NUR_WENN} {KOSTEN} {RECHT}""")
    async def zeitauftrag_anlegen(an: str, cron: str, text: str, zone: str = "Europe/Vienna",
                                  nur_wenn: Optional[Dict[str, Any]] = None) -> Any:
        rumpf: Dict[str, Any] = {"an": an, "cron": cron, "text": text, "zone": zone}
        if nur_wenn is not None:
            rumpf["nur_wenn"] = nur_wenn       # unverändert, die Engine prüft die Form (#7893)
        return await klient.rufen("POST", json_body=rumpf)

    @mcp.tool(name="zeitauftrag_aendern", description=f"""Einen Zeitauftrag ändern: nur die angegebenen Felder
        (`cron`, `zone`, `text`, `aktiv`, `nur_wenn`). `aktiv=true` schaltet einen abgeschalteten wieder ein; der
        nächste Termin liegt dann in der Zukunft, nachgeholt wird nichts. `nur_wenn` setzt oder ersetzt die
        Vorbedingung, `nur_wenn_entfernen=true` nimmt sie weg (beides zugleich geht nicht). Ohne beides bleibt sie, wie
        sie ist. {NUR_WENN} {KOSTEN} {RECHT}""")
    async def zeitauftrag_aendern(id: int, cron: Optional[str] = None, zone: Optional[str] = None,
                                  text: Optional[str] = None, aktiv: Optional[bool] = None,
                                  nur_wenn: Optional[Dict[str, Any]] = None,
                                  nur_wenn_entfernen: bool = False) -> Any:
        # #7893: Ein Werkzeugaufruf kann ein weggelassenes Feld nicht von einem ausdrücklichen null unterscheiden
        # (FastMCP setzt die Vorgabe ein). Das Wegnehmen ist darum ein eigener Schalter; nur er schickt `null`.
        if nur_wenn is not None and nur_wenn_entfernen:
            return _fehler("nur_wenn_widerspruch", "nur_wenn und nur_wenn_entfernen=true schließen sich aus.", 422)
        rumpf: Dict[str, Any] = {k: v for k, v in (("cron", cron), ("zone", zone), ("text", text), ("aktiv", aktiv),
                                                   ("nur_wenn", nur_wenn)) if v is not None}
        if nur_wenn_entfernen:
            rumpf["nur_wenn"] = None
        if not rumpf:
            return _fehler("nichts_zu_aendern",
                           "Gib mindestens eines von cron, zone, text, aktiv, nur_wenn oder nur_wenn_entfernen an.", 422)
        return await klient.rufen("PATCH", f"/{int(id)}", json_body=rumpf)

    @mcp.tool(name="zeitauftrag_abschalten", description=f"""Einen Zeitauftrag abschalten (aktiv=false). Der Eintrag
        bleibt fürs Protokoll stehen; wieder einschalten mit `zeitauftrag_aendern(id, aktiv=true)`. Geht auch, wenn die
        Instanz Zeitaufträge ausgeschaltet hat. {RECHT}""")
    async def zeitauftrag_abschalten(id: int) -> Any:
        return await klient.rufen("DELETE", f"/{int(id)}")
