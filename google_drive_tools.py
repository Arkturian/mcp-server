"""Google Drive eines Menschen lesen ueber comm (#5803).

Die Werkzeuge rufen comm-api `/api/v1/drive/{source}` mit dem JWT des aufrufenden Agenten auf. comm-api prueft
selbst: Schalter `drive_lesen` an der Quelle und Zugriff auf die Quelle wie beim Lesen von Mails (Besitzer bzw.
Agenten eines Besitzers). Ohne Ausweis geht keine Anfrage hinaus, ein API-Schluessel als Ersatz wird nie genommen.

Nur lesend. Nicht zu verwechseln mit dem Server `drive` (AgentOS Drive / OpenCloud).
"""
from typing import Any, Awaitable, Callable, Dict, Optional
from urllib.parse import quote

Transport = Callable[..., Awaitable[Any]]
API = "/api/v1/drive"

FEHLER = ("Fehler kommen als `{code, hinweis}`: 403 `drive_nicht_eingeschaltet` (Schalter an der Quelle aus, Comm "
          "fragen) bzw. kein Zugriff auf die Quelle (nicht umgehen); 409 `drive_nicht_freigegeben`: der Mensch hat "
          "noch nicht zugestimmt, dann einmal `google_drive_freigabe_anfordern`; 409 `ordner_mehrdeutig` mit "
          "`kandidaten`: mit `ordner_id` waehlen; 404 `ordner_nicht_gefunden` nennt `fehlt`; 503 `drive_api_aus`: "
          "Betrieb (Comm) Bescheid geben.")


def _seg(wert: Any) -> str:
    """Ein Wert als EIN Pfadsegment, wie `server._seg` (#2892): leer, `.`, `..`
    und Steuerzeichen werden abgewiesen statt kodiert."""
    s = "" if wert is None else str(wert)
    if s in ("", ".", "..") or any(ord(c) < 32 for c in s):
        raise ValueError(f"ungueltiger Pfadteil: {s!r}")
    return quote(s, safe="")


def register_google_drive_tools(mcp, transport: Transport) -> None:
    """Die Werkzeuge auf ``mcp`` anmelden; ``transport(method, path, params=…)``."""

    @mcp.tool(name="google_drive_liste", description=f"""Inhalt eines Ordners in Google Drive ("Meine Ablage")
        des Menschen, dem die Google-Quelle `source` gehoert (z. B. tsaier). `ordner`: Pfad wie
        "Meine Ablage/Private Projects/Thea" oder "Private Projects/Thea"; ohne Angabe die Wurzel. Alternativ
        `ordner_id` aus einer frueheren Antwort. Antwort: ordner{{id, pfad}}, eintraege[{{id, name, art (ordner,
        datei, google_document, google_spreadsheet, …), mime, groesse, geaendert}}], weiter (fuer `seite`).
        {FEHLER}""")
    async def google_drive_liste(source: str, ordner: Optional[str] = None, ordner_id: Optional[str] = None,
                                 seite: Optional[str] = None, anzahl: int = 100) -> Any:
        params: Dict[str, Any] = {"anzahl": anzahl}
        for k, v in (("ordner", ordner), ("ordner_id", ordner_id), ("seite", seite)):
            if v:
                params[k] = v
        return await transport("GET", f"{API}/{_seg(source)}/liste", params=params)

    @mcp.tool(name="google_drive_datei", description=f"""Eine Datei aus Google Drive lesen (`datei_id` aus
        google_drive_liste). Google-Dokumente kommen als Export: Docs als Markdown, Tabellen als CSV (erstes Blatt),
        Folien als Text; `format` waehlt anders (pdf, text, docx, xlsx, pptx, png). Kurzer Text (bis 256 KB) steht
        direkt in `text`. Alles andere, etwa Audio (.m4a) oder PDF, legt comm privat im Storage ab, nur fuer dich:
        `storage_id`, holen mit storage `assets_download`. Hoechstens 50 MB. {FEHLER}""")
    async def google_drive_datei(source: str, datei_id: str, format: Optional[str] = None) -> Any:
        params = {"format": format} if format else None
        return await transport("GET", f"{API}/{_seg(source)}/dateien/{_seg(datei_id)}", params=params)

    @mcp.tool(name="google_drive_freigabe_anfordern", description="""Nur nach 409 `drive_nicht_freigegeben`:
        comm schickt dem Menschen einen Einmal-Link (24 h) an das Postfach der Quelle selbst. Er stimmt bei Google
        dem Lesen von Drive zu, danach geht es ohne weiteren Schritt. Der Link steht nie in der Antwort. Sag dem
        Menschen, dass die Mail kommt. 409 `link_offen`: es ist schon einer unterwegs, nicht noch einmal.""")
    async def google_drive_freigabe_anfordern(source: str) -> Any:
        return await transport("POST", f"{API}/{_seg(source)}/freigabe")
