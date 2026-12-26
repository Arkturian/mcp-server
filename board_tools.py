"""Ganze Schaubilder aufs Live-Whiteboard, aus einer Datei im Storage (#8643).

Ein Programm erzeugt das Schaubild als JSON, der Agent laedt die Datei hoch und nennt hier nur ihre Nummer. So laufen
200 Objekte nicht durch seinen Kontext, und beim Abschreiben schleicht sich kein Fehler ein.

- Die Datei holt das Gateway mit dem Ausweis des Agenten, auf demselben Weg wie `assets_download`. Die content-api
  bekommt dafuer keinen Zugriff auf private Dateien.
- Was am Board geschieht, entscheidet allein die content-api (`PUT /posts/{id}/board/schaubilder/{name}`): Rechte,
  Pruefung der Objekte und der Abgleich mit dem, was Menschen inzwischen geaendert haben.
- Bilder im Schaubild werden danach an das Board gebunden, mit demselben Aufruf wie `media_bind` und denselben
  Grenzen (nur eigene Uploads). Scheitert das bei einem Bild, bleibt das Schaubild liegen, und der Grund steht in
  der Antwort.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union
from urllib.parse import quote

Transport = Callable[..., Awaitable[Any]]
# (storage_id, hoechstens Bytes) -> Inhalt, oder ein Fehler als dict mit `error`
DateiLesen = Callable[[int, int], Awaitable[Union[bytes, Dict[str, Any]]]]

MAX_BYTES = 1024 * 1024
BINDEN_ZUGLEICH = 5
UNGEBUNDEN_IN_ANTWORT = 50

_CODE = re.compile(r'"(?:error|code)":\s*"([a-z0-9_]{1,64})"')
_STATUS = re.compile(r"^Upstream (\d{3}) ")


def objekte_aus(inhalt: bytes) -> List[Dict[str, Any]]:
    """Objekte einer Schaubild-Datei: eine Liste, `{"objekte": [...]}` oder eine gespeicherte Antwort von board_get."""
    try:
        daten = json.loads(inhalt.decode("utf-8-sig"))
    except ValueError:
        raise ValueError("board_datei_kein_json: Die Datei ist kein JSON in UTF-8.") from None
    if isinstance(daten, dict) and isinstance(daten.get("result"), dict):
        daten = daten["result"]
    if isinstance(daten, dict):
        daten = daten.get("objekte")
    if not isinstance(daten, list) or not daten or not all(isinstance(o, dict) for o in daten):
        raise ValueError('board_datei_ohne_objekte: Erwartet wird eine Liste von Objekten oder {"objekte": [...]}.')
    return daten


def _grund(fehler: Exception) -> str:
    """Kurzer Code aus einem Fehler des Transports, nie dessen ganzer Text."""
    text = str(fehler)
    code, status = _CODE.search(text), _STATUS.match(text)
    return code.group(1) if code else f"http_{status.group(1)}" if status else type(fehler).__name__


async def bilder_binden(transport: Transport, post_id: int, objekte: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Private Bilder aus `objekte` an das Board binden. None, wenn keines dabei ist."""
    nummern = list(dict.fromkeys(o["storage_id"] for o in objekte if o.get("art") == "bild" and o.get("storage_id")))
    if not nummern:
        return None
    platz = asyncio.Semaphore(BINDEN_ZUGLEICH)

    async def einer(nr: Any) -> Optional[str]:
        async with platz:
            try:
                await transport("POST", f"/api/v1/posts/{post_id}/media-grants", json_body={"storage_id": int(nr)})
            except Exception as e:  # noqa: BLE001 - ein Bild haelt die uebrigen nicht auf; der Grund steht in der Antwort
                return _grund(e)
        return None

    gruende = await asyncio.gather(*(einer(nr) for nr in nummern))
    offen = {str(int(nr)): g for nr, g in zip(nummern, gruende) if g}
    ergebnis: Dict[str, Any] = {"gebunden": len(nummern) - len(offen)}
    if offen:
        ergebnis["nicht_gebunden"] = dict(list(offen.items())[:UNGEBUNDEN_IN_ANTWORT])
        ergebnis["hinweis"] = ("Diese Bilder sehen andere am Board nur, wenn sie oeffentlich sind. "
                               "Binden kann nur, wer sie hochgeladen hat.")
    return ergebnis


def register_board_tools(mcp, transport: Transport, datei_lesen: DateiLesen) -> None:
    """Meldet `board_schaubild_setzen` am content-Server an.

    `transport(method, path, json_body=?)` ruft die content-api mit dem Ausweis des Agenten,
    `datei_lesen(storage_id, hoechstens)` holt eine Datei, die er lesen darf."""

    @mcp.tool(
        name="board_schaubild_setzen",
        description="""Put a whole drawing from a JSON file on a live whiteboard, or update it later.

    Use this instead of board_objekte_anlegen for more than a handful of objects: write the
    objects to a file, upload it (assets_upload_ticket, private=True, ai_mode="none") and
    pass only its storage_id. The file is a list of objects or {"objekte": [...]}, each
    object as in board_objekte_anlegen, every one with its own stable "id". At most 1000
    objects and 1 MB. A saved board_get result works too.

    Call it again with the same `name` and a new file to update the drawing. People keep
    what they did in the meantime:
    - moved objects stay where they are (bewegt), edited fields stay edited (bearbeitet),
      deleted objects do not come back (geloescht); everything else follows the file.
    - if someone moved the whole drawing, it moves on as a whole (verschoben) and new
      objects appear next to the old ones.
    - objects missing in the new file are removed (entfernt), unless someone changed them or
      drew an arrow to them (stehen_gelassen).
    Objects already on the board under the same ids, drawn without this tool, are taken over
    unchanged (uebernommen). To take over an existing drawing, first send the file it was
    made from, then the changed one.

    Images in the drawing are bound to the board like media_bind (your own uploads only);
    `bilder` tells which could not be bound and why.

    Args:
        post_id: the board post id
        name: name of the drawing on this board (letters, digits, _ and -, max 64)
        storage_id: the JSON file; you must be allowed to read it (as with assets_download)
        x, y: offset added to all positions; omitted = same as last time (first time 0)
        praefix: put before every id, to place the same file twice under two names
        ueberschreiben: True resets the drawing to the file, including what people moved,
            edited or deleted. Only when a person asked for that.

    Returns: {post_id, schaubild, doc_version, x, y, angelegt, geaendert, unveraendert, ...}
    with counts and at most 50 ids per group. Errors: not_granted (file not readable for you),
    422 with code and index of the object, 409 board_objekt_in_anderem_schaubild (use praefix).
    """,
    )
    async def board_schaubild_setzen(
        post_id: int,
        name: str,
        storage_id: int,
        x: Optional[float] = None,
        y: Optional[float] = None,
        praefix: Optional[str] = None,
        ueberschreiben: bool = False,
    ) -> Any:
        inhalt = await datei_lesen(int(storage_id), MAX_BYTES)
        if isinstance(inhalt, dict):
            return inhalt
        objekte = objekte_aus(inhalt)
        rumpf: Dict[str, Any] = {"objekte": objekte, "ueberschreiben": ueberschreiben}
        rumpf.update({k: v for k, v in (("x", x), ("y", y), ("praefix", praefix)) if v is not None})
        ergebnis = await transport("PUT", f"/api/v1/posts/{post_id}/board/schaubilder/{quote(name, safe='')}",
                                   json_body=rumpf)
        bilder = await bilder_binden(transport, post_id, objekte)
        return {**ergebnis, "bilder": bilder} if bilder else ergebnis
