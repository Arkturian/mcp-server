"""Aufgabenwerkzeuge für Agenten (Projekt 43, Paket 6725/I7, Vertrag Beitrag 6736 Abschnitt 11).

Aufgaben von Menschen (`art = aufgabe`) und Arbeitspakete aus Plänen (`art = paket`) liegen in der Tabelle
`aufgabe` der project-api, unter `/api/v1/aufgaben`. Content-Abschnitte sind nur ein Spiegel, den allein die
project-api schreibt. Diese Werkzeuge schreiben deshalb nie in Content: Das JWT des Agenten geht unverändert an
die project-api, sie prüft Mandant, Zuständigkeit und Zuweisung und antwortet mit ihren eigenen Fehlercodes
(`{"detail": {"code", "text", "feld"?}}`), die das Werkzeug durchreicht.
"""

from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import quote

Transport = Callable[..., Awaitable[Any]]

AUFGABEN = "/api/v1/aufgaben"

# Vertrag 6736 Abschnitt 3: Content-Status im Spiegel -> Status der Aufgabe. Agenten kennen aus `sections_patch`
# die Content-Wörter; das Werkzeug übersetzt sie nach genau dieser Tabelle, alles andere geht unverändert an die
# project-api (die bei einem unbekannten Wert 422 `feld_ungueltig` antwortet).
STATUS_AUS_CONTENT = {
    "open": "offen",
    "in_progress": "in_arbeit",
    "blocked": "wartet",
    "resolved": "erledigt",
    "declined": "verworfen",
}

# Felder, die `aufgabe_aendern` ausdrücklich leeren darf (null im Rumpf).
LEERBAR = ("beschreibung", "faellig", "erinnern_am", "zustaendig", "parent_id", "vorgabe_id")

WIEDERHOLUNG = (
    "Nur für Einzelaufgaben ist `wiederholung` möglich. Setze `monatlich` mit einem Termin in `faellig` oder "
    "lass das Feld leer. Beim Abschluss entsteht die nächste Aufgabe zum Monatsende des Folgemonats."
)

RECHTE = (
    "Die project-api prüft mit deinem eigenen Ausweis: Du änderst nur Aufgaben, für die du zuständig bist oder die "
    "du angelegt hast (sonst 403 `nicht_zustaendig`). Zuweisen geht nur im selben Mandanten, an Menschen nur an "
    "Erreichbare und an Agenten nur, wenn ihr Besitzer dich lässt (sonst 403 `zuweisung_verboten`)."
)


def _seg(value: Any) -> str:
    return quote(str(value), safe="")


def _ohne_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def status_vertrag(status: Optional[str]) -> Optional[str]:
    """Status in den Wörtern des Vertrags; Content-Wörter nach Abschnitt 3 übersetzt."""
    if status is None:
        return None
    wert = str(status).strip()
    return STATUS_AUS_CONTENT.get(wert.lower(), wert)


def http_status(exc: BaseException) -> Optional[int]:
    """HTTP-Status hinter einem Fehler des Transports (`_fetch_json` hängt die httpx-Antwort als Ursache an)."""
    antwort = getattr(getattr(exc, "__cause__", None), "response", None)
    status = getattr(antwort, "status_code", None)
    return status if isinstance(status, int) else None


def register_aufgaben_tools(mcp, transport: Transport) -> None:
    """Meldet die Aufgabenwerkzeuge auf ``mcp`` an; ``transport(method, path, **kw)`` spricht die project-api."""

    async def _patch(aufgabe: Dict[str, Any], rumpf: Dict[str, Any]) -> Any:
        return await transport("PATCH", f"{AUFGABEN}/{_seg(aufgabe['id'])}",
                               json_body={**rumpf, "version": aufgabe["version"]})

    async def _aendern_nach_lesen(lesen: Callable[[], Awaitable[Any]], rumpf: Dict[str, Any]) -> Any:
        """Liest die Aufgabe und ändert sie mit ihrer `version`. Kommt 409 `veraltet`, weil sie sich dazwischen
        geändert hat, lädt es genau einmal nach und schickt die Änderung noch einmal (Vertrag Abschnitt 11); ein
        zweites 409 und jeder andere Fehler gehen unverändert zurück."""
        try:
            return await _patch(await lesen(), rumpf)
        except Exception as exc:  # noqa: BLE001 -- nur 409 wird einmal wiederholt, alles andere geht weiter
            if http_status(exc) != 409:
                raise
        return await _patch(await lesen(), rumpf)

    @mcp.tool(
        name="paket_status",
        description=f"""Stand, Warten und Übergabe deines Pakets oder deiner Aufgabe ändern. Das ist der Weg statt
        `sections_patch` auf einem Aufgaben-Abschnitt (Projekt 43, Vertrag 6736): Die Aufgabe liegt in der
        project-api, der Abschnitt im Projektbeitrag ist nur ihr Spiegel und wird von der project-api nachgezogen.

        - `post_id`, `section_id`: genau die aus dem Weckruf des Pakets.
        - `status`: `offen`, `in_arbeit`, `wartet`, `erledigt` oder `verworfen`. Die Content-Wörter `open`,
          `in_progress`, `blocked`, `resolved` und `declined` gehen auch, sie werden nach Vertrag übersetzt.
        - Bei `wartet` ist `wartet_auf` Pflicht (`user:<sub>` oder `user:<E-Mail>`, `agent:<Name>` oder
          `termin:<UTC>`), dazu `wartet_was` (für den Menschen, höchstens 500 Zeichen) und `wartet_kurz` (2–4
          Wörter, Zeitwort am Ende). Verlässt die Aufgabe `wartet`, leert die project-api die Felder selbst.
        - `wartet_gruppe` (nur bei `wartet` auf einen Menschen): Fragst du denselben Menschen dasselbe wie ein Paket
          in einem anderen Projekt, nimm dessen Schlüssel, am liebsten `issue:<id>`. Der Mensch sieht die Bitten
          dann als eine und antwortet einmal für alle (#4540).
        - `wartet_mit` (nur bei `wartet` auf einen Menschen): mit wem er die Bitte erledigen soll, ein Agent deines
          Mandanten oder sein eingetragener Assistent (#7965). Reine Anzeige. Unbekannte oder ungeprüfte Namen weist
          die project-api mit 422 ab. Antwortet der Mensch darauf, ist das ein Befund mit `antwort_mit`, keine
          Entscheidung.
        - `zustaendig`: Übergabe an `agent:<Name>` oder `user:<sub>`.
        - `notiz`: höchstens 300 Zeichen, nur mit einem Statuswechsel; bei `erledigt` wird sie der Abschlusssatz.

        Ändert sich die Aufgabe gleichzeitig, lädt das Werkzeug einmal nach und versucht es noch einmal. Fehler der
        project-api kommen unverändert zurück, etwa 403 `nicht_zustaendig`, 404 `aufgabe_unbekannt` (der Abschnitt
        gehört zu keiner Aufgabe) oder 422 `wartet_auf_fehlt`. {RECHTE}""",
    )
    async def paket_status(post_id: int, section_id: str, status: Optional[str] = None,
                           wartet_auf: Optional[str] = None, wartet_was: Optional[str] = None,
                           wartet_kurz: Optional[str] = None, zustaendig: Optional[str] = None,
                           notiz: Optional[str] = None, wartet_gruppe: Optional[str] = None,
                           wartet_mit: Optional[str] = None) -> Any:
        rumpf = _ohne_none({"status": status_vertrag(status), "wartet_auf": wartet_auf, "wartet_was": wartet_was,
                            "wartet_kurz": wartet_kurz, "wartet_gruppe": wartet_gruppe, "wartet_mit": wartet_mit,
                            "zustaendig": zustaendig, "notiz": notiz})
        if not rumpf:
            raise ValueError("paket_status: nichts zu ändern, nenne status, wartet_* oder zustaendig")

        async def lesen() -> Any:
            return await transport("GET", f"{AUFGABEN}/abschnitt/{_seg(post_id)}/{_seg(section_id)}")

        return await _aendern_nach_lesen(lesen, rumpf)

    @mcp.tool(
        name="aufgabe_anlegen",
        description=f"""Eine Aufgabe anlegen, für einen Menschen, einen Agenten oder dich selbst (Projekt 43). Sie
        erscheint im Portal unter „Aufgaben“ und beim Zuständigen unter „Meine Aufgaben“.

        - `titel` (1–200): was man tut, Zeitwort am Ende, etwa „Angebot prüfen“.
        - `zustaendig`: `user:<sub>` (die UUID aus der auth-api, nie die E-Mail) oder `agent:<Name>`; leer heißt
          niemand.
        - `faellig`: Kalendertag `YYYY-MM-DD` (Wien); `erinnern_am`: Zeitpunkt der Erinnerung, ISO 8601 UTC.
        - {WIEDERHOLUNG}
        - `prioritaet`: `niedrig`, `normal` (Vorgabe), `hoch` oder `dringend`.
        - `parent_id`: macht sie zur Unteraufgabe (höchstens 3 Ebenen, gleicher Mandant); `vorgabe_id`: Projekt.
        - `mandant`: nur, wenn du mehreren Mandanten angehörst.
        - `status` wie bei `paket_status`, Vorgabe `offen`; bei `wartet` mit `wartet_auf`, `wartet_was`, `wartet_kurz`.

        Pakete (`art = paket`) legt nur die project-api aus einem Plan an. {RECHTE}""",
    )
    async def aufgabe_anlegen(titel: str, beschreibung: Optional[str] = None, zustaendig: Optional[str] = None,
                              faellig: Optional[str] = None, prioritaet: Optional[str] = None,
                              erinnern_am: Optional[str] = None, parent_id: Optional[int] = None,
                              vorgabe_id: Optional[int] = None, mandant: Optional[str] = None,
                              status: Optional[str] = None, wartet_auf: Optional[str] = None,
                              wartet_was: Optional[str] = None, wartet_kurz: Optional[str] = None,
                              wiederholung: Optional[str] = None) -> Any:
        rumpf = _ohne_none({"titel": titel, "beschreibung": beschreibung, "zustaendig": zustaendig,
                            "faellig": faellig, "prioritaet": prioritaet, "erinnern_am": erinnern_am,
                            "parent_id": parent_id, "vorgabe_id": vorgabe_id, "mandant": mandant,
                            "status": status_vertrag(status), "wartet_auf": wartet_auf, "wartet_was": wartet_was,
                            "wartet_kurz": wartet_kurz, "wiederholung": wiederholung})
        return await transport("POST", AUFGABEN, json_body=rumpf)

    @mcp.tool(
        name="aufgabe_aendern",
        description=f"""Eine Aufgabe ändern (Projekt 43): Titel, Beschreibung, Status, Priorität, Fälligkeit,
        Erinnerung, Zuständigkeit, Eltern, Projekt, Warten. Nur genannte Felder ändern sich.

        - `version`: die Version, die du gelesen hast (`aufgabe_lesen`). Hat sich die Aufgabe seitdem geändert,
          kommt 409 `veraltet` mit dem aktuellen Stand. Ohne `version` liest das Werkzeug die aktuelle selbst.
        - `status` wie bei `paket_status`; `notiz` (höchstens 300) nur mit einem Statuswechsel.
        - {WIEDERHOLUNG} Ein leerer Text (`""`) beendet die Reihe. Ohne Angabe bleibt sie unverändert.
        - `leeren`: Felder, die leer werden sollen, aus {", ".join(LEERBAR)}; etwa `["faellig"]` oder
          `["zustaendig"]` (niemand zuständig).

        Für den Stand eines Pakets aus dem Weckruf nimm `paket_status`. {RECHTE}""",
    )
    async def aufgabe_aendern(aufgabe_id: int, version: Optional[int] = None, titel: Optional[str] = None,
                              beschreibung: Optional[str] = None, status: Optional[str] = None,
                              prioritaet: Optional[str] = None, faellig: Optional[str] = None,
                              erinnern_am: Optional[str] = None, zustaendig: Optional[str] = None,
                              parent_id: Optional[int] = None, vorgabe_id: Optional[int] = None,
                              wartet_auf: Optional[str] = None, wartet_was: Optional[str] = None,
                              wartet_kurz: Optional[str] = None, notiz: Optional[str] = None,
                              leeren: Optional[List[str]] = None, wiederholung: Optional[str] = None) -> Any:
        rumpf = _ohne_none({"titel": titel, "beschreibung": beschreibung, "status": status_vertrag(status),
                            "prioritaet": prioritaet, "faellig": faellig, "erinnern_am": erinnern_am,
                            "zustaendig": zustaendig, "parent_id": parent_id, "vorgabe_id": vorgabe_id,
                            "wartet_auf": wartet_auf, "wartet_was": wartet_was, "wartet_kurz": wartet_kurz,
                            "notiz": notiz, "wiederholung": wiederholung})
        for feld in leeren or []:
            if feld not in LEERBAR:
                raise ValueError(f"aufgabe_aendern: `{feld}` lässt sich nicht leeren, nur {', '.join(LEERBAR)}")
            if feld in rumpf:
                raise ValueError(f"aufgabe_aendern: `{feld}` steht zugleich in `leeren` und mit Wert")
            rumpf[feld] = None
        if not rumpf:
            raise ValueError("aufgabe_aendern: nichts zu ändern")

        async def lesen() -> Any:
            return await transport("GET", f"{AUFGABEN}/{_seg(aufgabe_id)}")

        if version is not None:
            return await transport("PATCH", f"{AUFGABEN}/{_seg(aufgabe_id)}", json_body={**rumpf, "version": version})
        return await _aendern_nach_lesen(lesen, rumpf)

    @mcp.tool(
        name="aufgabe_lesen",
        description="""Eine Aufgabe mit allen Feldern, ihren direkten `unteraufgaben` und dem `pfad` nach oben
        (Projekt 43). Kommentare stehen im Spiegel-Abschnitt (`post_id`, `section_id`): lesen mit `sections_get`,
        kommentieren mit `sections_reply`.""",
    )
    async def aufgabe_lesen(aufgabe_id: int) -> Any:
        return await transport("GET", f"{AUFGABEN}/{_seg(aufgabe_id)}")

    @mcp.tool(
        name="aufgaben_meine",
        description="""Deine offenen Aufgaben aus der Aufgabenverwaltung (Projekt 43): zuständig du, Status `offen`,
        `in_arbeit` oder `wartet`, nach Fälligkeit und Priorität sortiert. Pakete mit Phase und letzter Meldung
        liefert weiter `meine_aufgaben`.""",
    )
    async def aufgaben_meine() -> Any:
        return await transport("GET", f"{AUFGABEN}/meine")

    @mcp.tool(
        name="aufgaben_liste",
        description="""Aufgaben und Pakete mit Filtern, wie die Liste und das Kanban im Canvas (#7530). Alle Filter
        sind freiwillig:

        - `zustaendig`, `erstellt_von`: `user:<E-Mail>` oder `agent:<Name>`.
        - `status` (offen, in_arbeit, wartet, erledigt, verworfen; Content-Wörter werden übersetzt), `prioritaet`,
          `art` (aufgabe, paket), `vorgabe_id`, `parent_id`, `q` (Text).
        - `faellig_von`, `faellig_bis` (Datum), `ueberfaellig=true`.
        - `sortierung`, `richtung`, `limit`. Gibt es mehr, steht in der Antwort ein Cursor `weiter`; ihn gibst du
          beim nächsten Aufruf unverändert mit.
        Du siehst nur, was die project-api dir zeigt (eigener Mandant).""",
    )
    async def aufgaben_liste(zustaendig: Optional[str] = None, erstellt_von: Optional[str] = None,
                             status: Optional[str] = None, prioritaet: Optional[str] = None,
                             art: Optional[str] = None, vorgabe_id: Optional[int] = None,
                             parent_id: Optional[str] = None, q: Optional[str] = None,
                             faellig_von: Optional[str] = None, faellig_bis: Optional[str] = None,
                             ueberfaellig: Optional[bool] = None, sortierung: Optional[str] = None,
                             richtung: Optional[str] = None, limit: Optional[int] = None,
                             weiter: Optional[str] = None) -> Any:
        params = _ohne_none({
            "zustaendig": zustaendig, "erstellt_von": erstellt_von, "status": status_vertrag(status),
            "prioritaet": prioritaet, "art": art, "vorgabe_id": vorgabe_id, "parent_id": parent_id, "q": q,
            "faellig_von": faellig_von, "faellig_bis": faellig_bis,
            "ueberfaellig": None if ueberfaellig is None else ("true" if ueberfaellig else "false"),
            "sortierung": sortierung, "richtung": richtung, "limit": limit, "weiter": weiter,
        })
        return await transport("GET", AUFGABEN, params=params)

    @mcp.tool(
        name="aufgabe_anhaenge",
        description=f"""Dateien an einer Aufgabe, wie die Anhänge im Canvas (#7530).

        - Ohne weitere Angabe: die gebundenen Dateien lesen.
        - `binden`: eine eigene Storage-ID an die Aufgabe binden; Leser der Aufgabe sehen sie dann.
        - `loesen`: die Bindung einer Datei wieder lösen.
        {RECHTE}""",
    )
    async def aufgabe_anhaenge(aufgabe_id: int, binden: Optional[int] = None, loesen: Optional[int] = None) -> Any:
        if binden is not None and loesen is not None:
            raise ValueError("aufgabe_anhaenge: entweder `binden` oder `loesen`, nicht beides")
        if binden is not None:
            return await transport("POST", f"{AUFGABEN}/{_seg(aufgabe_id)}/anhaenge",
                                   json_body={"storage_id": int(binden)})
        if loesen is not None:
            return await transport("DELETE", f"{AUFGABEN}/{_seg(aufgabe_id)}/anhaenge/{_seg(loesen)}")
        return await transport("GET", f"{AUFGABEN}/{_seg(aufgabe_id)}/anhaenge")
