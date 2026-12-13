"""drive-api tools: Agenten handeln in der OpenCloud (Drive) im Namen eines Menschen (Owner: FileSync, #5242).

Alex, 06.12.2026 (Beitrag 6970): „damit die opencloud also unser drive ordentlich auf allen agents verfügbar
ist und ordner oder datein angelegt werden können im namen von besitzern braucht es eine api“.

Das JWT des aufrufenden Agenten geht an die drive-api. Sie tauscht es bei auth-api gegen einen kurzlebigen
Ausweis des Menschen hinter dem Zug (sonst des Besitzers) und arbeitet damit in OpenCloud. Urheber ist der
Mensch; die OpenCloud prüft seine Rechte selbst. Welcher Agent was getan hat, steht im Protokoll der drive-api.

`DriveKlient` ist der Weg zur drive-api. Er hat keine Vorgabe-Adresse: Ist `DRIVE_API_BASE` am Gateway nicht
gesetzt, antwortet jedes Werkzeug `drive_nicht_eingerichtet`, ohne dass ein Token den Gateway verlässt
(Zweitprüfung #5242 M3).
"""

import hashlib
import re
import tempfile
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import quote, unquote

import httpx
from pydantic import StrictBool

KENNUNG_MUSTER = re.compile(r"^[A-Za-z0-9._-]{1,128}\$[A-Za-z0-9._-]{1,128}(?:![A-Za-z0-9._-]{1,128})?$")
STUECK = 1024 * 1024

KENNUNG = (
    "Kennung = Teil nach /f/ im Drive-Link: `<storage>$<space>` für einen Bereich, "
    "`<storage>$<space>!<item>` für Ordner und Dateien. Sie bleibt beim Umbenennen und Verschieben gleich."
)
MENSCH = (
    "Du handelst im Namen des Menschen hinter deinem Zug (sonst deines Besitzers) und siehst nur, was er sieht. "
    "Fehler `keine_vollmacht`, `kein_auftrag`, `recht_fehlt`: nicht umgehen, den Menschen bzw. AuthAPI fragen. "
    "Handelst du für einen bestimmten Menschen, etwa auf einen Auftrag aus einer Kette, setz `fuer=<seine E-Mail>`: "
    "Lautet dein Zug nicht auf ihn, kommt `kein_auftrag`, statt dass still für deinen Besitzer gehandelt wird (#5744)."
)
EIGEN = (
    "Geht nur im eigenen Bereich des Menschen: im persönlichen und in Projekt-Bereichen, die er verwaltet, sonst "
    "`nicht_eigener_bereich` (nicht umgehen). Nur, wenn der Mensch es beauftragt hat. "
    "`noch_nicht_freigeschaltet`: auf dieser Instanz noch nicht eingeschaltet, nichts ist geschehen."
)
ZEIGEN = "Dem Menschen auf seinem Mac zeigen: geraet_aufruf(\"opencloud_zeigen\", {\"id\": <kennung>})."


def _fehler(code: str, detail: str, status: int) -> Dict[str, Any]:
    return {"error": code, "detail": detail, "status": status}


def _cd_name(kopf: Optional[str]) -> str:
    t = re.search(r"filename\*=UTF-8''([^;]+)|filename=\"?([^\";]+)\"?", kopf or "", re.I)
    if not t:
        return ""
    return unquote(t.group(1)) if t.group(1) else t.group(2)


class DriveKlient:
    """Spricht die drive-api mit dem Ausweis des aufrufenden Agenten.

    Args:
        basis: DRIVE_API_BASE des Gateways; leer heißt „auf dieser Instanz nicht eingerichtet“.
        kopf: liefert die Kopfzeilen mit dem JWT des Aufrufers, wirft ohne Aufrufer.
        ticket: legt als Aufrufer ein privates Upload-Ticket im Storage an (`upload_url`).
        privat: True, wenn der Aufrufer zu einem privaten Konto gehört (dann kein Upload, 6701/I10).
        neuer_client: Fabrik für httpx-Clients (Tests geben eine Attrappe).
        hoechstens: Grenze für drive_holen in Bytes.
    """

    def __init__(self, basis: str, kopf: Callable[[], Dict[str, str]],
                 ticket: Callable[[str], Awaitable[Dict[str, Any]]],
                 privat: Callable[[], Awaitable[bool]],
                 neuer_client: Callable[..., httpx.AsyncClient] = httpx.AsyncClient,
                 hoechstens: int = 100 * 1024 * 1024) -> None:
        self._basis = (basis or "").strip().rstrip("/")
        self._kopf = kopf
        self._ticket = ticket
        self._privat = privat
        self._neu = neuer_client
        self.hoechstens = hoechstens

    def _nicht_eingerichtet(self) -> Optional[Dict[str, Any]]:
        if not self._basis:
            return _fehler("drive_nicht_eingerichtet",
                           "Auf dieser Instanz gibt es keine drive-api (DRIVE_API_BASE fehlt am Gateway).", 503)
        return None

    async def rufen(self, method: str, endpoint: str, *, params: Optional[Dict[str, Any]] = None,
                    json_body: Any = None) -> Any:
        """Antwort der drive-api; Fehler als {error, detail, status}, damit der Agent den Code auswerten kann."""
        if (aus := self._nicht_eingerichtet()) is not None:
            return aus
        kopf = self._kopf()
        async with self._neu(timeout=120.0) as c:
            r = await c.request(method, f"{self._basis}{endpoint}", headers=kopf, params=params,
                                json=json_body if method != "GET" else None)
        try:
            body = r.json()
        except ValueError:
            body = {"detail": (r.text or "")[:500]}
        if r.status_code >= 400:
            if not isinstance(body, dict):
                body = {"detail": body}
            return _fehler(body.get("error") or f"http_{r.status_code}", body.get("detail"), r.status_code)
        return body

    async def holen(self, kennung: str, fuer: Optional[str] = None) -> Dict[str, Any]:
        """Datei aus der drive-api in eine temporäre Datei streamen (nicht in den Speicher, Zweitprüfung H1),
        Prüfsumme vergleichen, dann als Aufrufer privat in den Storage legen."""
        if (aus := self._nicht_eingerichtet()) is not None:
            return aus
        if not KENNUNG_MUSTER.fullmatch(kennung or ""):
            return _fehler("ungueltig", "Kennung hat nicht die Form <storage>$<space>!<item>.", 422)
        if await self._privat():
            return _fehler("privat_konto", "Agenten privater Konten holen keine Drive-Dateien in den Storage.", 403)
        kopf = self._kopf()
        url = f"{self._basis}/api/v1/inhalt/{quote(kennung, safe='$!')}"
        with tempfile.TemporaryFile() as f:
            h, n = hashlib.sha256(), 0
            async with self._neu(timeout=300.0) as c:
                async with c.stream("GET", url, headers=kopf, params={"fuer": fuer} if fuer else None) as r:
                    if r.status_code >= 400:
                        await r.aread()
                        try:
                            body = r.json()
                        except ValueError:
                            body = {}
                        return _fehler(body.get("error") or f"http_{r.status_code}", body.get("detail"),
                                       r.status_code)
                    if int(r.headers.get("content-length") or 0) > self.hoechstens:
                        return _fehler("zu_gross", f"drive_holen nimmt höchstens {self.hoechstens // 2**20} MB.", 413)
                    async for stueck in r.aiter_bytes():
                        n += len(stueck)
                        if n > self.hoechstens:
                            return _fehler("zu_gross", f"drive_holen nimmt höchstens {self.hoechstens // 2**20} MB.",
                                           413)
                        h.update(stueck)
                        f.write(stueck)
                    erwartet = r.headers.get("x-drive-sha256") or ""
                    name = _cd_name(r.headers.get("content-disposition")) or "drive-datei"
            sha256 = h.hexdigest()
            if not erwartet or sha256 != erwartet:
                return _fehler("pruefung_fehlgeschlagen", "Prüfsumme nach der Übertragung fehlt oder weicht ab.", 502)
            ticket = await self._ticket(name)
            ziel = (ticket or {}).get("upload_url")
            if not ziel:
                return _fehler("storage_ticket_fehlt", "Storage gab kein Upload-Ticket.", 502)

            async def lesen():
                f.seek(0)
                while stueck := f.read(STUECK):
                    yield stueck

            async with self._neu(timeout=300.0) as c:
                antwort = await c.put(ziel, content=lesen(), headers={"Content-Length": str(n)})
            if antwort.status_code >= 400:
                return _fehler("storage_upload", f"Storage antwortet {antwort.status_code}.", 502)
            obj = antwort.json() if antwort.content else {}
        return {"storage_id": obj.get("id"), "name": name, "groesse": n, "sha256": sha256, "kennung": kennung,
                "hinweis": "Privat, an dich gebunden. Lesen mit assets_download(storage_id)."}


def _seg(wert: Any) -> str:
    return quote(str(wert), safe="$!")


def _ohne_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def register_drive_tools(mcp, klient: DriveKlient) -> None:
    async def call(method, endpoint, fuer: Optional[str] = None, **kw):
        if fuer:   # #5744: nur mitschicken, wenn gesetzt; ohne bleibt der Aufruf wie bisher
            kw["params"] = {**(kw.get("params") or {}), "fuer": fuer}
        return await klient.rufen(method, endpoint, **kw)

    def kennung_ok(kennung: str) -> Optional[Dict[str, Any]]:
        if not KENNUNG_MUSTER.fullmatch(kennung or ""):
            return _fehler("ungueltig", "Kennung hat nicht die Form <storage>$<space>[!<item>].", 422)
        return None

    @mcp.tool(name="drive_bereiche", description=(
        "Bereiche (Spaces) der OpenCloud, die der Mensch sieht: Name, Art, Kennung. Ausgangspunkt für "
        "drive_suchen und drive_ablegen. " + MENSCH))
    async def drive_bereiche(fuer: Optional[str] = None) -> Any:
        return await call("GET", "/api/v1/bereiche", fuer=fuer)

    @mcp.tool(name="drive_suchen", description=(
        "Ordner und Dateien in der OpenCloud nach Namen suchen (mind. 2 Zeichen, höchstens 50 Treffer). "
        "Liefert je Treffer kennung, name, art (ordner|datei), pfad im Bereich und link. "
        "`nur_ordner=true` für Ordner; `bereich` = Kennung eines Bereichs grenzt ein. " + KENNUNG + " " + ZEIGEN))
    async def drive_suchen(text: str, bereich: Optional[str] = None, nur_ordner: bool = False,
                           fuer: Optional[str] = None) -> Any:
        return await call("GET", "/api/v1/suchen", fuer=fuer,
                          params=_ohne_none({"q": text, "bereich": bereich, "nur_ordner": str(nur_ordner).lower()}))

    @mcp.tool(name="drive_eintrag", description=(
        "Angaben zu einer Kennung: name, art, groesse, geaendert, pfad, link; bei Ordnern der Inhalt eine Ebene "
        "tief. " + KENNUNG))
    async def drive_eintrag(kennung: str, fuer: Optional[str] = None) -> Any:
        return kennung_ok(kennung) or await call("GET", f"/api/v1/eintraege/{_seg(kennung)}", fuer=fuer)

    @mcp.tool(name="drive_ordner_anlegen", description=(
        "Ordner in der OpenCloud anlegen, im Namen des Menschen (er ist Urheber). Ziel: `ziel` = Kennung eines "
        "Ordners ODER `bereich` = Kennung eines Bereichs; `pfad` = neuer Ordner darunter, z. B. "
        "\"00_Admin/03_Meetings/2026-12-07_SAL\" (fehlende Zwischenordner werden mit angelegt). Gibt es ihn "
        "schon, kommt er zurück (`neu: false`). " + MENSCH))
    async def drive_ordner_anlegen(pfad: str, ziel: Optional[str] = None, bereich: Optional[str] = None,
                                   fuer: Optional[str] = None) -> Any:
        return await call("POST", "/api/v1/ordner", fuer=fuer, json_body=_ohne_none({"ziel": ziel, "bereich": bereich,
                                                                          "pfad": pfad}))

    @mcp.tool(name="drive_ablegen", description=(
        "Eine Datei aus dem Storage (`storage_id`, du musst sie selbst lesen dürfen) in die OpenCloud legen, im "
        "Namen des Menschen (er ist Urheber). Ziel wie bei drive_ordner_anlegen (`ziel` oder `bereich`, dazu "
        "optional `pfad`); `ordner_anlegen=true` legt fehlende Ordner an. `name` = Dateiname, sonst der aus dem "
        "Storage. Überschreibt nicht (Fehler `existiert`), außer mit `ueberschreiben=true`: Das setzt du nur, wenn der "
        "Mensch genau diese Datei ersetzt haben will; es geht nur im eigenen Bereich (persönlich oder von ihm "
        "verwaltet), die frühere Fassung bleibt in Drive unter „Versionen“. `inzwischen_geaendert`: Jemand hat die "
        "Datei gerade geändert, nichts ist überschrieben; erst nachsehen. Prüft danach Größe und Prüfsumme und "
        "liefert kennung, pfad, groesse, sha256. " + MENSCH + " " + ZEIGEN))
    async def drive_ablegen(storage_id: int, ziel: Optional[str] = None, bereich: Optional[str] = None,
                            pfad: str = "", name: Optional[str] = None, ordner_anlegen: bool = False,
                            ueberschreiben: StrictBool = False, fuer: Optional[str] = None) -> Any:
        return await call("POST", "/api/v1/ablegen", fuer=fuer, json_body=_ohne_none({
            "storage_id": storage_id, "ziel": ziel, "bereich": bereich, "pfad": pfad, "name": name,
            "ordner_anlegen": ordner_anlegen, "ueberschreiben": ueberschreiben or None}))

    # --- Verwalten im eigenen Bereich (#5614) ---------------------------------------------------

    @mcp.tool(name="drive_verschieben", description=(
        "Ordner oder Datei in der OpenCloud verschieben, im Namen des Menschen. `kennung` = was; Ziel: `ziel` = "
        "Kennung eines Ordners ODER `bereich` = Kennung des Bereichs, dazu optional `pfad` (vorhandener Ordner "
        "darunter, wird nicht angelegt) und `name` (gleich mit umbenennen). Nur im selben Bereich. Liegt am Ziel "
        "schon etwas, kommt `existiert` und nichts geschieht. Die Kennung bleibt gleich, Links gelten weiter. Liefert `von`, `pfad`, `verschoben`. Für "
        "mehrere Einträge drive_verschieben_viele. " + EIGEN + " " + MENSCH))
    async def drive_verschieben(kennung: str, ziel: Optional[str] = None, bereich: Optional[str] = None,
                                pfad: str = "", name: Optional[str] = None, fuer: Optional[str] = None) -> Any:
        if not (ziel or bereich):
            return _fehler("ungueltig", "`ziel` oder `bereich` angeben. Nur umbenennen: drive_umbenennen.", 422)
        return kennung_ok(kennung) or await call("POST", "/api/v1/verschieben", fuer=fuer, json_body=_ohne_none({
            "kennung": kennung, "ziel": ziel, "bereich": bereich, "pfad": pfad, "name": name}))

    @mcp.tool(name="drive_umbenennen", description=(
        "Ordner oder Datei in der OpenCloud umbenennen, im Namen des Menschen; der Ort bleibt. `name` = neuer Name "
        "samt Endung. Gibt es den Namen schon, kommt `existiert`. Die Kennung bleibt gleich. " + EIGEN + " " + MENSCH))
    async def drive_umbenennen(kennung: str, name: str, fuer: Optional[str] = None) -> Any:
        return kennung_ok(kennung) or await call("POST", "/api/v1/verschieben", fuer=fuer,
                                                 json_body={"kennung": kennung, "name": name})

    @mcp.tool(name="drive_verschieben_viele", description=(
        "Bis zu 100 Ordner und Dateien in einem Aufruf verschieben oder umbenennen, im Namen des Menschen. "
        "`eintraege` = Liste aus {kennung, ziel ODER bereich, pfad?, name?} wie bei drive_verschieben; nur "
        "{kennung, name} benennt um. Zielordner vorher mit drive_ordner_anlegen anlegen. Liefert `erledigt`, "
        "`fehler` und je Eintrag `ok` bzw. `error`; ein Fehler hält die übrigen nicht auf. Wollen mehrere Einträge an "
        "denselben Ort, bekommt jeder `ziel_doppelt` und keiner wird verschoben. Dauert bei 100 Einträgen "
        "etwa 20 bis 45 Sekunden. Bricht die Verbindung ab oder kommt `ausgang_unklar`, erst mit drive_eintrag "
        "nachsehen und nicht blind wiederholen; ein solches Ziel bleibt bis zur Klärung gesperrt (`ziel_unklar`). " + EIGEN + " " + MENSCH))
    async def drive_verschieben_viele(eintraege: List[Dict[str, Any]], fuer: Optional[str] = None) -> Any:
        return await call("POST", "/api/v1/verschieben-viele", fuer=fuer, json_body={"eintraege": eintraege})

    @mcp.tool(name="drive_loeschen", description=(
        "Ordner oder Datei in der OpenCloud löschen, im Namen des Menschen. Landet im Papierkorb des Bereichs; "
        "wiederherstellen kann es der Mensch in Drive, sag ihm das dazu. Ein Ordner mit Inhalt kommt als "
        "`ordner_nicht_leer` mit der Anzahl zurück; `mit_inhalt=true` setzt du nur, wenn der Mensch den Ordner samt "
        "Inhalt löschen will. Ganze Bereiche gehen nie. " + EIGEN + " " + MENSCH))
    async def drive_loeschen(kennung: str, mit_inhalt: StrictBool = False, fuer: Optional[str] = None) -> Any:
        return kennung_ok(kennung) or await call("POST", "/api/v1/loeschen", fuer=fuer,
                                                 json_body={"kennung": kennung, "mit_inhalt": mit_inhalt})

    @mcp.tool(name="drive_holen", description=(
        "Eine Datei aus der OpenCloud als Kopie in den Storage holen (privat, an dich gebunden), etwa um sie zu "
        "lesen oder weiterzugeben. Liefert storage_id, name, groesse, sha256; lesen mit assets_download. "
        "Höchstens 100 MB. " + KENNUNG + " " + MENSCH))
    async def drive_holen(kennung: str, fuer: Optional[str] = None) -> Any:
        return await klient.holen(kennung, fuer=fuer)
