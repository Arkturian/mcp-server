"""drive-api tools: Agenten handeln in der OpenCloud (Drive) im Namen eines Menschen (Owner: FileSync, #5242).

Alex, 06.12.2026 (Beitrag 6970): „damit die opencloud also unser drive ordentlich auf allen agents verfügbar
ist und ordner oder datein angelegt werden können im namen von besitzern braucht es eine api“.

Das JWT des aufrufenden Agenten geht an die drive-api. Sie tauscht es bei auth-api gegen einen kurzlebigen
Ausweis des Menschen hinter dem Zug (sonst des Besitzers) und arbeitet damit in OpenCloud. Urheber ist der
Mensch; die OpenCloud prüft seine Rechte selbst. Welcher Agent was getan hat, steht im Protokoll der drive-api.
"""

from typing import Any, Awaitable, Callable, Dict, Optional
from urllib.parse import quote

Transport = Callable[..., Awaitable[Any]]
Holen = Callable[[str], Awaitable[Dict[str, Any]]]

KENNUNG = (
    "Kennung = Teil nach /f/ im Drive-Link: `<storage>$<space>` für einen Bereich, "
    "`<storage>$<space>!<item>` für Ordner und Dateien. Sie bleibt beim Umbenennen und Verschieben gleich."
)
MENSCH = (
    "Du handelst im Namen des Menschen hinter deinem Zug (sonst deines Besitzers) und siehst nur, was er sieht. "
    "Fehler `keine_vollmacht`, `kein_auftrag`, `recht_fehlt`: nicht umgehen, den Menschen bzw. AuthAPI fragen."
)
ZEIGEN = "Dem Menschen auf seinem Mac zeigen: geraet_aufruf(\"opencloud_zeigen\", {\"id\": <kennung>})."


def _seg(wert: Any) -> str:
    return quote(str(wert), safe="$!")


def _ohne_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def register_drive_tools(mcp, call: Transport, holen: Holen) -> None:
    """`call(method, endpoint, params=, json_body=)` spricht die drive-api; `holen(kennung)` liest
    eine Datei aus der drive-api und legt sie mit dem Ausweis des Agenten in den Storage."""

    @mcp.tool(name="drive_bereiche", description=(
        "Bereiche (Spaces) der OpenCloud, die der Mensch sieht: Name, Art, Kennung. Ausgangspunkt für "
        "drive_suchen und drive_ablegen. " + MENSCH))
    async def drive_bereiche() -> Any:
        return await call("GET", "/api/v1/bereiche")

    @mcp.tool(name="drive_suchen", description=(
        "Ordner und Dateien in der OpenCloud nach Namen suchen (mind. 2 Zeichen, höchstens 50 Treffer). "
        "Liefert je Treffer kennung, name, art (ordner|datei), pfad im Bereich und link. "
        "`nur_ordner=true` für Ordner; `bereich` = Kennung eines Bereichs grenzt ein. " + KENNUNG + " " + ZEIGEN))
    async def drive_suchen(text: str, bereich: Optional[str] = None, nur_ordner: bool = False) -> Any:
        return await call("GET", "/api/v1/suchen",
                          params=_ohne_none({"q": text, "bereich": bereich, "nur_ordner": str(nur_ordner).lower()}))

    @mcp.tool(name="drive_eintrag", description=(
        "Angaben zu einer Kennung: name, art, groesse, geaendert, pfad, link; bei Ordnern der Inhalt eine Ebene "
        "tief. " + KENNUNG))
    async def drive_eintrag(kennung: str) -> Any:
        return await call("GET", f"/api/v1/eintraege/{_seg(kennung)}")

    @mcp.tool(name="drive_ordner_anlegen", description=(
        "Ordner in der OpenCloud anlegen, im Namen des Menschen (er ist Urheber). Ziel: `ziel` = Kennung eines "
        "Ordners ODER `bereich` = Kennung eines Bereichs; `pfad` = neuer Ordner darunter, z. B. "
        "\"00_Admin/03_Meetings/2026-12-07_SAL\" (fehlende Zwischenordner werden mit angelegt). Gibt es ihn "
        "schon, kommt er zurück (`neu: false`). " + MENSCH))
    async def drive_ordner_anlegen(pfad: str, ziel: Optional[str] = None, bereich: Optional[str] = None) -> Any:
        return await call("POST", "/api/v1/ordner", json_body=_ohne_none({"ziel": ziel, "bereich": bereich,
                                                                          "pfad": pfad}))

    @mcp.tool(name="drive_ablegen", description=(
        "Eine Datei aus dem Storage (`storage_id`, du musst sie selbst lesen dürfen) in die OpenCloud legen, im "
        "Namen des Menschen (er ist Urheber). Ziel wie bei drive_ordner_anlegen (`ziel` oder `bereich`, dazu "
        "optional `pfad`); `ordner_anlegen=true` legt fehlende Ordner an. `name` = Dateiname, sonst der aus dem "
        "Storage. Überschreibt nie (Fehler `existiert`). Prüft danach Größe und Prüfsumme und liefert kennung, "
        "pfad, groesse, sha256. " + MENSCH + " " + ZEIGEN))
    async def drive_ablegen(storage_id: int, ziel: Optional[str] = None, bereich: Optional[str] = None,
                            pfad: str = "", name: Optional[str] = None, ordner_anlegen: bool = False) -> Any:
        return await call("POST", "/api/v1/ablegen", json_body=_ohne_none({
            "storage_id": storage_id, "ziel": ziel, "bereich": bereich, "pfad": pfad, "name": name,
            "ordner_anlegen": ordner_anlegen}))

    @mcp.tool(name="drive_holen", description=(
        "Eine Datei aus der OpenCloud als Kopie in den Storage holen (privat, an dich gebunden), etwa um sie zu "
        "lesen oder weiterzugeben. Liefert storage_id, name, groesse, sha256; lesen mit assets_download. "
        "Höchstens 100 MB. " + KENNUNG + " " + MENSCH))
    async def drive_holen(kennung: str) -> Any:
        return await holen(kennung)
