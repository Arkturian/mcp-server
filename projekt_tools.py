"""project-api tools: das Projektmanagement von AgentOS für Agenten (Owner: Project Manager).

Alex, 23.11.2026: „Die Systeme, die wir bauen, sind für Menschen und Agenten.“ Was ein Mensch im
Project Canvas (project.arkturian.com) tun kann, kann ein Agent hier genauso: Vorgaben anlegen,
Projekte starten, Pläne absegnen, die Projektleitung steuern und ihr antworten.

Das JWT des aufrufenden Agenten geht an die project-api (`/agenten/api/v1/` auf project.arkturian.com,
ohne Google-Gate). Lesen darf jeder Agent. Handlungen eines Freigebers erlaubt die project-api nur,
wenn ein freigebender Mensch den laufenden Zug des Agenten begonnen hat oder der Zug einen gültigen
Auftragsstempel eines Freigebers aus der eigenen Föderation trägt (sie fragt dafür die cloud-api).
"""

from typing import Any, Awaitable, Callable, Dict, List, Optional, Union
from urllib.parse import quote

from aufgaben_tools import register_aufgaben_tools

Transport = Callable[..., Awaitable[Any]]

API = "/api/v1"

RECHT = (
    "Nur im Auftrag eines freigebenden Menschen: Er hat deinen laufenden Zug selbst begonnen "
    "(etwa „starte das Projekt“) oder dir per gestempeltem Auftrag geschrieben. Sonst antwortet "
    "die project-api mit 403 `nur_freigeber`; dann nicht umgehen, sondern den Menschen fragen."
)


def _seg(value: Any) -> str:
    return quote(str(value), safe="")


def _drop_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def _leitungsart(rahmen: Any, gehirn: Any = None) -> Dict[str, Any]:
    """Art, Anbieter, Modell und Aufwand der Projektleitung aus dem Rahmen der Vorgabe (#4021).

    Ältere Rahmen ohne `art` ergeben sie aus dem Gehirn: eine eigene Sitzung ist ein Agent.
    """
    r = rahmen if isinstance(rahmen, dict) else {}
    art = r.get("art") or ("agent" if (r.get("gehirn") or gehirn) == "sitzung" else "zustandslos")
    return {"art": art, "anbieter": (r.get("anbieter") or "claude") if art == "agent" else None,
            "modell": r.get("modell") or "", "aufwand": r.get("aufwand") or ""}


def _kurz(eintraege: List[dict], anzahl: int) -> List[dict]:
    return list(eintraege or [])[-anzahl:]


def _gekuerzt(text: Any, grenze: int) -> str:
    t = str(text or "")
    return t if len(t) <= grenze else t[:grenze].rstrip() + " …"


def _eintraege(eintraege: Any, anzahl: int, voll: bool) -> List[dict]:
    """Die letzten Einträge von Logbuch oder Austausch; ohne `voll` jeder Text auf 600 Zeichen (Cloud-release 26.11.)."""
    letzte = _kurz(eintraege, anzahl)
    if voll:
        return letzte
    return [{**e, "text": _gekuerzt(e.get("text"), 600)} if isinstance(e, dict) and "text" in e else e for e in letzte]


def _phasen_kurz(phasen: Any) -> Any:
    """Analyse und Befund knapp (26.11.: projekt_stand lieferte bis 150.000 Zeichen, fast alles Analysegespräche).

    Je Gespräch die Zahl der Antworten und die letzte, gekürzt; Texte von Befund und Plan gekürzt. Den vollen
    Wortlaut liefert `voll=true` oder `sections_get(projekt_post_id, section_id)`."""
    if not isinstance(phasen, dict):
        return phasen
    kurz = dict(phasen)
    gespraeche = phasen.get("gespraeche")
    if isinstance(gespraeche, list):
        liste = []
        for g in gespraeche:
            if not isinstance(g, dict):
                continue
            antworten = list(g.get("antworten") or [])
            letzte = antworten[-1] if antworten and isinstance(antworten[-1], dict) else None
            liste.append({**{k: v for k, v in g.items() if k != "antworten"}, "antworten": len(antworten),
                          "letzte": {**letzte, "text": _gekuerzt(letzte.get("text"), 400)} if letzte else None})
        kurz["gespraeche"] = liste
    for teil in ("befund", "plan", "abstimmung"):
        if isinstance(kurz.get(teil), dict) and "text" in kurz[teil]:
            kurz[teil] = {**kurz[teil], "text": _gekuerzt(kurz[teil]["text"], 800)}
    return kurz


def _fertiger_plan(plan: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Ergänzt an einem fertigen Plan, was sich aus ihm selbst ergibt (#4244); alles Übrige prüft die project-api."""
    fertig = dict(plan)
    if not fertig.get("agenten"):
        namen = [str(i.get("agent")) for i in fertig.get("issues") or [] if isinstance(i, dict) and i.get("agent")]
        fertig["agenten"] = [{"name": n, "rolle": "zuständig für Pakete dieses Plans", "neu": False}
                             for n in dict.fromkeys(namen)]
    fertig.setdefault("art_vorschlag", "projekt")
    fertig.setdefault("art_begruendung", "Plan vorgegeben, ohne Planer")
    fertig.setdefault("verstaendnis", (text or "").strip()[:2000] or "Plan vorgegeben")
    return fertig


def register_projekt_tools(mcp, transport: Transport) -> None:
    """Register the project tools on ``mcp``; ``transport(method, path, **kw)``."""

    register_aufgaben_tools(mcp, transport)       # Projekt 43, I7: Aufgaben und Paketstand (Vertrag 6736)

    async def vorgabe_holen(vorgabe_id: int) -> dict:
        return await transport("GET", f"{API}/vorgaben/{_seg(vorgabe_id)}")

    async def paket_schluessel(vorgabe_id: int, paket: str) -> str:
        _, post = await projekt_von(vorgabe_id)
        graph = await transport("GET", f"{API}/projekt/projekte/{_seg(post)}")
        treffer = [a for a in graph.get("aufgaben", []) if str(a.get("plan")) == str(paket)]
        if not treffer:
            raise ValueError(f"Paket {paket} gibt es in diesem Projekt nicht.")
        # Schlüssel ist `<post_id>/<section_id>`: je Teil kodieren, der Schrägstrich trennt die Pfadteile (#7530).
        return "/".join(_seg(teil) for teil in str(treffer[0]["schluessel"]).split("/"))

    async def projekt_von(vorgabe_id: int) -> tuple[dict, int]:
        v = await vorgabe_holen(vorgabe_id)
        post = v.get("projekt_post_id")
        if not post:
            raise ValueError(f"Vorgabe {vorgabe_id} hat noch kein Projekt (Status {v.get('status')}).")
        return v, int(post)

    @mcp.tool(
        name="vorgaben_liste",
        description="""Vorgaben im Projektmanagement, die neuesten zuerst: id, titel, status und bei
        Projekten mit Phasen die Phase (analyse, planung, abstimmung, absegnen, ausfuehrung).
        Nimm das, um die `vorgabe_id` zu finden, wenn ein Mensch ein Projekt beim Namen nennt. Mit `kanal`
        (`kanal_id` aus dem Chat) nur die Aufträge aus diesem Kanal, samt Nachricht und Frist (#7542).""",
    )
    async def vorgaben_liste(status: Optional[str] = None, limit: int = 30, kanal: Optional[str] = None) -> Any:
        liste = await transport("GET", f"{API}/vorgaben",
                                params=_drop_none({"status": status, "limit": limit, "kanal": kanal or None}))
        felder = ("id", "titel", "status", "phase", "aktuelle_version", "erstellt_von", "geaendert_am", "rang")
        if kanal:
            felder += ("nachricht_id", "frist")
        return [{k: v.get(k) for k in felder} for v in liste]

    @mcp.tool(
        name="vorgabe",
        description="""Eine Vorgabe mit aktuellem Plan (Ziele, Pakete, Abnahme, Prüfung), Verlauf,
        Projektbeitrag (`projekt_post_id`), Rahmen der Projektleitung, Analyse und Anhängen.""",
    )
    async def vorgabe(vorgabe_id: int) -> Any:
        return await vorgabe_holen(vorgabe_id)

    @mcp.tool(
        name="vorgabe_anlegen",
        description=f"""Legt eine Vorgabe an: Was soll erreicht werden, in den Worten des Menschen.

        - Ohne `analyse_partner` plant der Planer sofort; der Plan wartet dann auf Freigabe
          (`projekt_starten`).
        - Mit `analyse_partner` (1 bis 6 Agenten aus dem Katalog) klärt die Projektleitung zuerst mit
          ihnen den Stand und schreibt einen Befund; geplant wird danach, abgestimmt mit den
          Beteiligten, und Alex segnet ab. Optional `analyse_fragen` des Menschen.
        - `befund` (nur mit `analyse_partner`): `projektleitung` (Vorgabe) oder `reihum`. Reihum schreibt
          `befund_verantwortlich` (ein Analysepartner; fehlt er, der erste) den Befund, die übrigen Partner
          bessern ihn reihum direkt im Text aus, die Projektleitung lenkt nur (Alex 30.11.2026, #4498).
          Das ist eine Handlung eines Freigebers.
        - Ein Projekt dreht sich um ein Deliverable: was der Mensch am Ende hat. `typ` (frage, funktion,
          fehler, dokument, inhalt, betrieb) und `deliverable` (in seinen Worten, woran er erkennt, dass es
          fertig ist, etwa „Screenshot der neuen Ansicht“) sind freiwillig; sonst erkennt sie der Planer.
        - Mit `skizzieren=true` plant niemand: Der Mensch skizziert die Pakete selbst, danach formuliert der
          Planer sie aus (`plan_skizzieren`).
        - Prüfung (Alex 26.11.2026): `browser_test` (Playwright prüft am Ende im echten Portal) und
          `zweite_pruefung` (ein zweiter Agent prüft gegen). Aus heißt: Der Planer plant dafür kein Paket, den
          Nachweis erbringt der bauende Agent. Weggelassen entscheidet der Planer wie bisher. Wie im Canvas sind
          beide aus, wenn der Mensch nichts anderes sagt.
        - `start` (Zeile „/projekt“ im Portal): `sofort` heißt, das Projekt startet ohne weiteres Ja, sobald der Plan
          die Prüfung besteht (nur ohne Analyse, nur mit Freigeber im Zug). `freigabe` (Vorgabe ohne Analyse):
          der Plan wartet auf `projekt_starten`. Mit Analyse gilt immer Absegnen.
        - `space`: Name oder id eines Space, in dem das Projekt liegt. `anhaenge`: Storage-IDs, die der Planer
          und die Beteiligten sehen.
        - Mit `plan` übernimmt die project-api einen fertigen Plan ohne Planer, etwa einen schon abgestimmten
          Plan aus einem Beitrag (#4244). Nötig sind `ziele` (schluessel, titel, ergebnis), `issues` (schluessel,
          ziel, titel, beschreibung = Auftrag, agent, groesse S/M/L, abhaengig_von, abnahme als Liste, optional
          tor, wofuer, nachweis, leitung) und `deliverable` (was, nachweis). Fehlen `agenten`, `art_vorschlag`,
          `art_begruendung` oder `verstaendnis`, ergänzt das Werkzeug sie aus den Paketen und dem Text. Geprüft
          wird wie beim Planer; Prüffehler stehen in der Fassung, dann geht der Start nicht. Danach wartet der
          Plan auf `projekt_starten`. Nicht zusammen mit Analyse, `skizzieren` oder `start="sofort"`. Der Start
          öffnet keine Tore: Ein Paket mit `tor` wartet, bis ein Freigeber es mit `tor_oeffnen` öffnet.
        - `test=true` legt eine Testvorgabe an (#4455, Entwurf 6722): Menschen sehen sie in keiner Liste und bekommen
          keine Karte, nach 24 h räumt die project-api sie selbst weg. Für Probeläufe von Agenten.
        - `umfang` (`klein`, `normal`, `gross`; leer heißt `normal`) sagt dem Planer, wie groß das Projekt werden darf:
          `klein` plant höchstens drei Pakete ohne eigene Prüfpakete und schaltet die Leitung sparsam, `gross` warnt
          nicht über 25 Pakete.
        - `gruppe` und `abschnitt` (Zeilen „Gruppe:“ und „Abschnitt:“ der Projektzeile aus einer Gruppe im Portal,
          #4865): Die project-api antwortet nach dem Anlegen in diesem Abschnitt des Gruppenbeitrags mit dem
          Canvas-Link, ohne Abschnitt in der jüngsten offenen Frage, und merkt sich die Gruppe als Herkunft. Ob die
          Antwort ankam, steht in `gruppe_rueckmeldung` („ok“ oder „fehler:<code>“); das Projekt gilt in jedem Fall.
        - Auftrag aus einem Kanal (#7542, AgentOS Team): `kanal` und `nachricht` sind `kanal_id` und `nachricht_id` aus
          dem Chat-Hinweis. Team zeigt den Vorschlag dann unter genau dieser Nachricht, und ein Mensch startet ihn
          dort. Du musst den Kanal selbst lesen können. Den Space bestimmt der Kanal, lass `space` weg. Gib einen
          fertigen `plan` und `umfang="klein"` mit (höchstens drei Pakete). Die Freigabe durch den Menschen ist kein
          Paket, sondern die Abnahme des `deliverable`.
          Diesen Vorschlag darfst du auch anlegen, wenn dich ein Mitglied des Kanals ohne Freigaberecht darum bittet. Er
          startet nichts: Starten und Abnehmen bleiben bei den Freigebern und den Verwaltern des Space.
        - `frist`: bis wann der Mensch es braucht, als ISO-Zeit mit Zone (`2026-12-19T16:00:00+01:00`), nur Anzeige.
        - `vorgang_id` (8 bis 80 Zeichen, Buchstaben, Ziffern, `-`, `_`): Rufst du nach einem Abbruch noch einmal mit
          derselben auf, bekommst du die vorhandene Vorgabe statt einer zweiten.
        - Die Projektleitung läuft nach dem Start von selbst. `projektleitung_schalten` ist ein eigener Auftrag: nur, wenn
          der Mensch eine bestimmte Leitung nennt (Zeile „Projektleitung:“), dann im selben Zug.
        Außer bei Probeläufen (`test=true`) legst du nur an, worum dich ein Mensch gebeten hat. Für Analyse,
        `start="sofort"` und das Schalten der Projektleitung gilt: {RECHT}""",
    )
    async def vorgabe_anlegen(
        text: str,
        titel: Optional[str] = None,
        analyse_partner: Optional[List[str]] = None,
        analyse_fragen: Optional[List[str]] = None,
        befund: Optional[str] = None,
        befund_verantwortlich: Optional[str] = None,
        typ: Optional[str] = None,
        deliverable: Optional[str] = None,
        skizzieren: bool = False,
        browser_test: Optional[bool] = None,
        zweite_pruefung: Optional[bool] = None,
        start: Optional[str] = None,
        space: Optional[str] = None,
        anhaenge: Optional[List[int]] = None,
        plan: Optional[Dict[str, Any]] = None,
        test: Optional[bool] = None,
        umfang: Optional[str] = None,
        gruppe: Optional[int] = None,
        abschnitt: Optional[str] = None,
        kanal: Optional[str] = None,
        nachricht: Optional[str] = None,
        frist: Optional[str] = None,
        vorgang_id: Optional[str] = None,
    ) -> Any:
        if bool(kanal) != bool(nachricht):
            return {"fehler": "herkunft_unvollstaendig",
                    "text": "`kanal` und `nachricht` gehören zusammen, beide stehen im Chat-Hinweis."}
        if abschnitt and not gruppe:
            return {"fehler": "abschnitt_ohne_gruppe",
                    "text": "`abschnitt` gilt nur zusammen mit `gruppe` (Beitrag der Gruppe)."}
        if plan is not None and (skizzieren or analyse_partner or start == "sofort"):
            return {"fehler": "plan_nicht_kombinierbar",
                    "text": "Ein fertiger Plan geht nicht zusammen mit Analyse, Skizze oder start=sofort."}
        if (befund or befund_verantwortlich) and not analyse_partner:
            return {"fehler": "befund_ohne_analyse",
                    "text": "`befund` und `befund_verantwortlich` gelten nur zusammen mit `analyse_partner`."}
        rumpf: Dict[str, Any] = _drop_none({"text": text, "titel": titel, "typ": typ, "deliverable": deliverable,
                                            "browser_test": browser_test, "zweite_pruefung": zweite_pruefung,
                                            "start": start, "test": test, "umfang": umfang,
                                            "frist": frist or None, "vorgang_id": vorgang_id or None})
        if kanal:
            rumpf["herkunft"] = {"kanal_id": kanal.strip(), "nachricht_id": str(nachricht).strip()}
        if anhaenge:
            rumpf["anhaenge"] = [int(a) for a in anhaenge]
        if gruppe:
            rumpf["gruppe"] = _drop_none({"post_id": int(gruppe), "abschnitt": (abschnitt or "").strip() or None})
        if space not in (None, ""):
            liste = await transport("GET", f"{API}/spaces")
            if not isinstance(liste, list):
                return liste
            gesucht = " ".join(str(space).split()).casefold()
            treffer = [x for x in liste if isinstance(x, dict) and x.get("id") is not None
                       and (str(x.get("id")) == gesucht or " ".join(str(x.get("name", "")).split()).casefold() == gesucht)]
            if not treffer:
                return {"fehler": "space_unbekannt", "text": f"Einen Space „{space}“ gibt es nicht.",
                        "spaces": [{"id": x.get("id"), "name": x.get("name")} for x in liste if isinstance(x, dict)]}
            rumpf["space_id"] = int(treffer[0]["id"])
        if skizzieren:
            rumpf["planen"] = False
        if analyse_partner:
            rumpf["analyse"] = {"partner": list(analyse_partner), "fragen": list(analyse_fragen or [])}
            rumpf["analyse"].update(_drop_none({"befund": befund, "verantwortlich": befund_verantwortlich}))
        if plan is not None:
            rumpf["plan"] = _fertiger_plan(plan, text)
        return await transport("POST", f"{API}/vorgaben", json_body=rumpf)

    @mcp.tool(
        name="pruefung_setzen",
        description=f"""Browser-Test und zweite Prüfung eines Projekts, wie die Haken im Canvas (Alex 26.11.2026).
        Gilt für die nächste Planung und für neue Schritte der Projektleitung; schon geplante Schritte bleiben.
        Weggelassen bleibt ein Wert, wie er ist. {RECHT}""",
    )
    async def pruefung_setzen(vorgabe_id: int, browser_test: Optional[bool] = None,
                              zweite_pruefung: Optional[bool] = None) -> Any:
        return await transport("PUT", f"{API}/vorgaben/{_seg(vorgabe_id)}/pruefung",
                               json_body=_drop_none({"browser_test": browser_test, "zweite_pruefung": zweite_pruefung}))

    @mcp.tool(
        name="rangfolge_setzen",
        description=f"""Rangfolge der Projekte, wie die Pfeile in „Alle Projekte“ im Canvas (Alex 27.11.2026).

        `reihenfolge` nennt die Vorgaben vom wichtigsten an. Nicht genannte verlieren ihren Rang. Hat ein Agent
        Pakete in mehreren Projekten mit Rang, weckt ihn die project-api zuerst für das höhere, das andere
        wartet (im `projekt_stand` steht dann `vorrang`). Projekte ohne Rang laufen wie bisher. Den heutigen
        Rang zeigt `vorgaben_liste` im Feld `rang`. {RECHT}""",
    )
    async def rangfolge_setzen(reihenfolge: list[int]) -> Any:
        return await transport("PUT", f"{API}/vorgaben/rangfolge", json_body={"reihenfolge": [int(v) for v in reihenfolge]})

    @mcp.tool(
        name="projekt_starten",
        description=f"""Startet das Projekt einer Vorgabe, so wie „Projekt starten“ im Canvas.

        - Plan zur Prüfung (ohne Phasen): gibt die aktuelle Fassung frei und legt das Projekt an; die
          ersten Pakete werden geweckt.
        - Projekt in der Phase `absegnen` (alle Beteiligten haben zugestimmt): segnet den Plan ab, die
          Ausführung beginnt.
        - Sonst sagt die Antwort, woran es hängt (etwa: Analyse oder Abstimmung läuft noch).
        {RECHT}""",
    )
    async def projekt_starten(vorgabe_id: int) -> Any:
        v = await vorgabe_holen(vorgabe_id)
        post, phase = v.get("projekt_post_id"), v.get("phase")
        if post and phase == "absegnen":
            return await transport("POST", f"{API}/projekt/projekte/{_seg(post)}/plan/absegnen", json_body={})
        if post:
            return {"gestartet": False, "projekt_post_id": post, "phase": phase or "ausfuehrung",
                    "hinweis": "Das Projekt läuft schon. In der Analyse oder Abstimmung startet es nach "
                               "der Freigabe der Beteiligten; dann erneut aufrufen."}
        version = v.get("aktuelle_version")
        if not version or v.get("status") not in ("zur_pruefung", "freigegeben"):
            return {"gestartet": False, "status": v.get("status"),
                    "hinweis": "Es gibt noch keinen Plan zur Freigabe."}
        return await transport("POST", f"{API}/projekt/vorgaben/{_seg(vorgabe_id)}/umsetzen",
                               json_body={"version": version})

    @mcp.tool(
        name="plan_ueberarbeiten",
        description=f"""Der Planer erstellt aus der Anmerkung eine neue Fassung der aktuellen Planung
        (solange der Plan zur Prüfung steht). {RECHT}

        Ausnahme: Ist die Planung fehlgeschlagen und gibt es noch keine Fassung (Status `fehler`), plant er die
        Vorgabe neu. Das darf jeder Agent, wie das Anlegen mit Planung. Die Anmerkung geht dabei nicht ein; die
        Antwort sagt es (`neu_geplant`, `hinweis`).""",
    )
    async def plan_ueberarbeiten(vorgabe_id: int, anmerkung: str) -> Any:
        v = await vorgabe_holen(vorgabe_id)
        if not v.get("aktuelle_version") and v.get("status") == "fehler":
            # Planung fehlgeschlagen, noch keine Fassung: neu planen statt 422 (CloudV2 für Alex, 26.11.).
            # „neu“ bleibt außen vor: dort wartet eine Vorgabe mit skizzieren=true auf ihre Skizze.
            antwort = await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/planen", json_body={})
            return {"neu_geplant": True, "vorgabe": antwort,
                    "hinweis": "Die Planung war fehlgeschlagen, es gab keine Fassung: Der Planer plant die Vorgabe "
                               "neu. Deine Anmerkung ist dabei nicht eingegangen; ruf plan_ueberarbeiten nach der "
                               "ersten Fassung erneut auf."}
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/ueberarbeiten",
                               json_body={"version": v.get("aktuelle_version"), "anmerkung": anmerkung})

    @mcp.tool(
        name="plan_zeichnen",
        description=f"""Speichert einen umgezeichneten Plan als neue Fassung, wie „Als Fassung speichern“ im Canvas
        (Alex, 24.11.2026: Projektmanager als Designtool). Geht, solange der Plan zur Prüfung steht, mit Phasen in
        Abstimmung oder Absegnen (dann stimmen die Beteiligten neu ab).

        `pakete`: die vollständige Liste, jedes mit schluessel, ziel, titel, beschreibung, agent, groesse (S, M, L),
        abhaengig_von, abnahme, optional tor, wofuer, lieferung, folgearbeit, nachweis und `leitung` (leer =
        Projektleitung, "eigen" = eigene zustandslose Leitung, sonst ein Agent aus dem Katalog). Alles Übrige
        (Deliverable, Verständnis, Risiken) bleibt aus der Fassung davor. `ziele` nur, wenn sie sich ändern.
        Prüffehler (Kreise, unbekannte Bezüge oder Agenten) kommen als 422 und werden nicht gespeichert. {RECHT}""",
    )
    async def plan_zeichnen(vorgabe_id: int, pakete: List[dict], ziele: Optional[List[dict]] = None,
                            anmerkung: str = "") -> Any:
        v = await vorgabe_holen(vorgabe_id)
        rumpf: Dict[str, Any] = {"version": v.get("aktuelle_version"), "issues": list(pakete), "anmerkung": anmerkung}
        if ziele:
            rumpf["ziele"] = list(ziele)
        return await transport("PUT", f"{API}/vorgaben/{_seg(vorgabe_id)}/plan", json_body=rumpf)

    @mcp.tool(
        name="plan_skizzieren",
        description=f"""Der Mensch skizziert die Pakete, der Planer formuliert sie aus (24.11.2026). Geht ohne Plan
        (Vorgabe mit `skizzieren=true` angelegt oder nach einem Planungsfehler), auf einem Plan zur Prüfung und mit
        Phasen in der Abstimmung.

        `schritte`: je Paket schluessel (I1, I2 …), titel, abhaengig_von (Schlüssel), optional agent, ziel und
        leitung. Schlüssel, Titel, Pfeile und angegebene Zuständige bleiben; der Planer ergänzt Auftrag, Abnahme,
        Wofür, Größe, fehlende Zuständige, Ziele und Deliverable. `ziele` (schluessel, titel) optional. {RECHT}""",
    )
    async def plan_skizzieren(vorgabe_id: int, schritte: List[dict], ziele: Optional[List[dict]] = None,
                              anmerkung: str = "") -> Any:
        v = await vorgabe_holen(vorgabe_id)
        rumpf: Dict[str, Any] = {"schritte": list(schritte), "ziele": list(ziele or []), "anmerkung": anmerkung}
        if v.get("plan"):
            rumpf["version"] = v.get("aktuelle_version")
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/skizze", json_body=rumpf)

    @mcp.tool(
        name="projekt_aendern",
        description=f"""Ändert ein laufendes Projekt, wie „Änderungen übernehmen“ im Canvas (24.11.2026).

        `aenderungen`: je Paket ein Objekt mit `schluessel` (Planschlüssel) und nur den Feldern, die sich ändern:
        - neues Paket: neu=true, titel, agent, optional abhaengig_von, ziel, leitung, beschreibung
        - streichen=true: nur, solange es nicht begonnen hat
        - agent, abhaengig_von: nur, solange es nicht begonnen hat
        - titel, leitung ("" = Projektleitung, "eigen" oder ein Agent): solange es nicht fertig ist
        Geprüft wird alles vorher; geht etwas nicht, kommt 422 mit allen Gründen und nichts ist geändert. Danach
        weckt die project-api, wer dran ist, und die Projektleitung erfährt die Änderung. {RECHT}""",
    )
    async def projekt_aendern(vorgabe_id: int, aenderungen: List[dict], anmerkung: str = "") -> Any:
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/aenderungen",
                               json_body={"aenderungen": list(aenderungen), "anmerkung": anmerkung})

    @mcp.tool(
        name="vorgabe_ablehnen",
        description=f"""Lehnt eine Vorgabe samt aktuellem Plan ab, mit Grund. {RECHT}""",
    )
    async def vorgabe_ablehnen(vorgabe_id: int, grund: str) -> Any:
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/ablehnen", json_body={"grund": grund})

    @mcp.tool(
        name="vorgabe_loeschen",
        description=f"""Löscht eine Vorgabe samt Projekt, wie „Löschen“ im Canvas: Die Projektleitung
        geht aus, niemand wird mehr geweckt, und wer schon an einem Paket arbeitet, bekommt Bescheid.

        - Ohne `endgueltig` („Aus der Liste nehmen“) bleiben Daten und Beiträge in Content stehen.
        - Mit `endgueltig=true` („Endgültig löschen“) entfernt die project-api auch den Projekt- und den
          Leitungsbeitrag in Content, eine eigene Projektleitungs-Sitzung und alle Daten der Vorgabe.
          Das lässt sich nicht rückgängig machen: nur, wenn der Mensch ausdrücklich „endgültig“ oder
          „alles löschen“ gesagt hat. Hochgeladene Dateien bleiben privat im Storage.
        {RECHT}""",
    )
    async def vorgabe_loeschen(vorgabe_id: int, endgueltig: bool = False) -> Any:
        if endgueltig:
            return await transport("DELETE", f"{API}/vorgaben/{_seg(vorgabe_id)}", params={"endgueltig": "true"})
        return await transport("DELETE", f"{API}/vorgaben/{_seg(vorgabe_id)}")

    @mcp.tool(
        name="projekt_stand",
        description="""Stand eines Projekts auf einen Blick: Phase, Pakete mit Zuständigen und Phase
        (wartet, bereit, aktiv, blockiert, tor, fertig), bei aktivem Zeitplan Soll-Beginn und Soll-Ende,
        Verzug und Puffer in Stunden, kritischer Pfad, Analyse (Antworten je Gesprächspartner),
        Befund, Abstimmung über den Plan, die letzten Fragen der Projektleitung an Alex und die
        letzten Einträge ihres Logbuchs. Unter `projektleitung` stehen auch `art` (zustandslos oder agent),
        `anbieter`, `modell` und `aufwand` (leer: Vorgabe).

        Analyse und Befund kommen knapp: je Gespräch die Zahl der Antworten und die letzte, gekürzt. Den vollen
        Wortlaut liefert `voll=true` (kann über 100.000 Zeichen haben) oder gezielt
        `sections_get(projekt_post_id, section_id)`.""",
    )
    async def projekt_stand(vorgabe_id: int, voll: bool = False) -> Any:
        v, post = await projekt_von(vorgabe_id)
        graph = await transport("GET", f"{API}/projekt/projekte/{_seg(post)}")
        leitung = await transport("GET", f"{API}/projekt/projekte/{_seg(post)}/leitung")
        return {
            "vorgabe_id": vorgabe_id, "titel": v.get("titel"), "projekt_post_id": post,
            "phase": leitung.get("phase") or v.get("phase"),
            "deliverable": graph.get("deliverable"),
            **{k: graph[k] for k in ("soll_beginn", "soll_ende", "verzug_h", "zeitplan_fassung",
                                     "zeitplan_grund", "vorheriges_ende") if graph.get(k) is not None},
            "pakete": [{
                **{k: a.get(k) for k in ("plan", "titel", "agent", "phase", "status", "tor", "schluessel",
                                         "angenommen", "wartet_auf", "wartet_was", "wofuer", "lieferung",
                                         "folgearbeit", "nachweis", "vorrang")},
                **{k: a[k] for k in ("soll_beginn", "soll_ende", "verzug_h", "kritisch", "puffer_h")
                   if a.get(k) is not None},
            } for a in graph.get("aufgaben", [])],
            "phasen": leitung.get("phasen") if voll else _phasen_kurz(leitung.get("phasen")),
            "projektleitung": {"modus": leitung.get("modus"), "gehirn": leitung.get("gehirn"),
                               **_leitungsart(v.get("leitung"), leitung.get("gehirn")),
                               "austausch": _eintraege(leitung.get("austausch"), 5, voll),
                               "logbuch": _eintraege(leitung.get("logbuch"), 5, voll)},
        }

    @mcp.tool(
        name="plan_absegnen",
        description=f"""Segnet den abgestimmten Plan ab, wie „Freigeben“ auf der Karte „Plan absegnen“.
        Geht nur in der Phase `absegnen`, also wenn alle Beteiligten zugestimmt haben. {RECHT}""",
    )
    async def plan_absegnen(vorgabe_id: int) -> Any:
        _, post = await projekt_von(vorgabe_id)
        return await transport("POST", f"{API}/projekt/projekte/{_seg(post)}/plan/absegnen", json_body={})

    @mcp.tool(
        name="projektleitung_schalten",
        description=f"""Schalter je Projekt wie im Canvas: `modus` an (handelt selbst), trocken (schreibt
        nur ins Logbuch, was sie täte) oder aus.

        - `art` (#4021): `zustandslos` (jede Runde ein einzelner Aufruf ohne Gedächtnis, für kleine Projekte)
          oder `agent` (eine dauerhafte Projektleitung, die ihr Gespräch über alle Runden behält).
          Weglassen lässt die Art, wie sie ist.
        - Bei `agent`: `anbieter` (claude; codex und agy erst nach Freigabe, sonst 422
          `anbieter_nicht_freigegeben`), `modell` (nur Abo-Modelle aus dem Katalog dieses Anbieters, etwa
          opus oder sonnet; sonst 422 `modell_unbekannt`) und `aufwand` (low, medium, high, xhigh, max,
          soweit das Modell sie kann). Leer ("") heißt Vorgabe, weglassen lässt den Wert.
        - `intelligenz` (alte Stufe, ohne `art`): sparsam, normal oder gruendlich; leer lässt sie.
        - `quelle_agent`: ein eigener Agent des Besitzers, aus dem die Projektleitung mit Verlauf und
          Gedächtnis geklont wird; leer ("") nimmt die Quelle weg, weglassen lässt sie.

        Welche Anbieter, Modelle und Denkstufen es gibt, zeigt `projekt_stand` nicht; frag im Zweifel
        den Menschen oder nimm die Vorgabe. {RECHT}""",
    )
    async def projektleitung_schalten(vorgabe_id: int, modus: str, intelligenz: Optional[str] = None,
                                      quelle_agent: Optional[str] = None, art: Optional[str] = None,
                                      anbieter: Optional[str] = None, modell: Optional[str] = None,
                                      aufwand: Optional[str] = None) -> Any:
        rumpf: Dict[str, Any] = {"modus": modus}
        if art:
            # Die Art bestimmt Gehirn und Stufe auf dem Server; eine alte Intelligenz schicken wir nicht mit.
            rumpf["art"] = art
            for feld, wert in (("anbieter", anbieter), ("modell", modell), ("aufwand", aufwand)):
                if wert is not None:
                    rumpf[feld] = wert
            if quelle_agent is not None:
                rumpf["quelle_agent"] = quelle_agent
            return await transport("PUT", f"{API}/vorgaben/{_seg(vorgabe_id)}/leitung", json_body=rumpf)
        for feld, wert in (("anbieter", anbieter), ("modell", modell), ("aufwand", aufwand)):
            if wert is not None:
                rumpf[feld] = wert
        if not intelligenz:
            # Der Schalter setzt Gehirn und Intelligenz immer mit; ohne Angabe bleibt die bisherige.
            detail = await transport("GET", f"{API}/vorgaben/{_seg(vorgabe_id)}")
            intelligenz = ((detail or {}).get("leitung") or {}).get("intelligenz") if isinstance(detail, dict) else None
        if intelligenz:
            rumpf["intelligenz"] = intelligenz
        if quelle_agent is not None:
            rumpf["quelle_agent"] = quelle_agent
        return await transport("PUT", f"{API}/vorgaben/{_seg(vorgabe_id)}/leitung", json_body=rumpf)

    @mcp.tool(
        name="projektleitung_antworten",
        description=f"""Antwort oder Hinweis an die Projektleitung eines Projekts, wie im Austausch des
        Canvas. Ein „Freigeben“ in der Phase `absegnen` segnet den Plan ab. {RECHT}""",
    )
    async def projektleitung_antworten(vorgabe_id: int, text: str) -> Any:
        _, post = await projekt_von(vorgabe_id)
        return await transport("POST", f"{API}/projekt/projekte/{_seg(post)}/leitung/antwort",
                               json_body={"text": text})

    @mcp.tool(
        name="tor_oeffnen",
        description=f"""Öffnet das Tor vor einem Paket (Geld, Rechte, Außenwirkung, Löschen,
        Kundendaten); das Paket startet sofort. `paket` ist der Planschlüssel, etwa I2. {RECHT}""",
    )
    async def tor_oeffnen(vorgabe_id: int, paket: str) -> Any:
        schluessel = await paket_schluessel(vorgabe_id, paket)
        return await transport("POST", f"{API}/projekt/aufgaben/{schluessel}/tor", json_body={})

    @mcp.tool(
        name="paket_fragen",
        description=f"""Frage an den Zuständigen eines Pakets, wie „Frage an <Agent>“ im Canvas. Die Frage
        steht im Abschnitt der Aufgabe und weckt nur ihn; die Antwort liest du mit `paket_verlauf`.
        `paket` ist der Planschlüssel, etwa I2. {RECHT}""",
    )
    async def paket_fragen(vorgabe_id: int, paket: str, text: str) -> Any:
        schluessel = await paket_schluessel(vorgabe_id, paket)
        return await transport("POST", f"{API}/projekt/aufgaben/{schluessel}/frage", json_body={"text": text})

    @mcp.tool(
        name="paket_verlauf",
        description="""Meldungen, Fragen und Antworten zu einem Paket, ohne den Weckruf. `paket` ist der
        Planschlüssel, etwa I2. Mit `zeitleiste=true` stattdessen der Verlauf je Paket wie im Canvas: Weckruf,
        Statuswechsel, Wartezeiten, Eingriffe, Zusagen und gemessenes Ist.""",
    )
    async def paket_verlauf(vorgabe_id: int, paket: str, zeitleiste: bool = False) -> Any:
        schluessel = await paket_schluessel(vorgabe_id, paket)
        if zeitleiste:
            return await transport("GET", f"{API}/projekt/aufgaben/{schluessel}/zeitleiste")
        return await transport("GET", f"{API}/projekt/aufgaben/{schluessel}/verlauf")

    @mcp.tool(
        name="meine_aufgaben",
        description="""Deine Pakete in allen Projekten, mit Phase und letzter Meldung.""",
    )
    async def meine_aufgaben() -> Any:
        return await transport("GET", f"{API}/projekt/meine-aufgaben")

    @mcp.tool(
        name="wartet_auf_mich",
        description="""Was in den Projekten auf deinen Menschen wartet, wie „Wartet auf dich“ im Canvas (#7532). Für
        Fragen wie „Was wartet auf mich?“. Du bekommst nur die Liste des Menschen, der deinen laufenden Zug selbst
        begonnen hat, und nur Bitten aus Projekten; Aufgaben und Karten im Portal fehlen, sag das dazu.
        `abnahmen=true` nimmt fertige Pakete und Lieferstufen dazu, die er abnehmen kann.
        403 `nur_menschen`: Hinter deinem Zug steht nicht genau ein Mensch. Nicht umgehen.""",
    )
    async def wartet_auf_mich(abnahmen: bool = False) -> Any:
        return await transport("GET", f"{API}/projekt/wartet-auf-mich", params={"mit": "abnahme"} if abnahmen else {})

    @mcp.tool(
        name="deliverable",
        description="""Was der Mensch am Ende eines Projekts hat: Deliverable mit Nachweis, je Lieferstufe der
        Zustand (offen, in_arbeit, geliefert, nachbesserung, abgenommen), die Pakete dazu und die Abnahmen;
        Folgearbeit zählt nicht mit.""",
    )
    async def deliverable(vorgabe_id: int) -> Any:
        return await transport("GET", f"{API}/vorgaben/{_seg(vorgabe_id)}/deliverable")

    @mcp.tool(
        name="deliverable_nachtragen",
        description=f"""Trägt für ein laufendes Projekt ohne Deliverable eines nach. Der Planer legt es aus
        der Vorgabe fest, ordnet jedes Paket einer Lieferstufe oder der Folgearbeit zu und schreibt, wofür es
        gut ist. `hinweis`: was der Mensch dazu gesagt hat, im Wortlaut. {RECHT}""",
    )
    async def deliverable_nachtragen(vorgabe_id: int, hinweis: str = "") -> Any:
        return await transport("PUT", f"{API}/vorgaben/{_seg(vorgabe_id)}/deliverable",
                               json_body={"zuordnen": True, "hinweis": hinweis})

    @mcp.tool(
        name="deliverable_abnehmen",
        description=f"""Der Mensch nimmt eine Lieferstufe ab (`ergebnis="abgenommen"`) oder sagt, was noch
        fehlt (`ergebnis="fehlt"`, `text` Pflicht; daraus macht die Projektleitung Nacharbeit). Ohne `stufe`
        gilt die erste noch offene. Nur, wenn der Mensch das selbst gesagt hat. {RECHT}""",
    )
    async def deliverable_abnehmen(vorgabe_id: int, ergebnis: str, text: str = "", stufe: Optional[str] = None) -> Any:
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/abnahme",
                               json_body=_drop_none({"ergebnis": ergebnis, "text": text, "stufe": stufe}))

    @mcp.tool(
        name="abnahme_zuruecknehmen",
        description=f"""Nimmt die Freigabe einer Lieferstufe zurück (#7542), `text` sagt warum. Sie bleibt im Verlauf,
        die Stufe ist danach wieder geliefert und wartet auf eine neue Antwort. Was auf die Freigabe schon weitergelaufen
        ist, hält das nicht an. Nach dem Abschluss des Projekts geht es nicht mehr. Nur, wenn der Mensch das selbst
        gesagt hat. {RECHT}""",
    )
    async def abnahme_zuruecknehmen(vorgabe_id: int, stufe: str, text: str = "") -> Any:
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/abnahme/zuruecknehmen",
                               json_body={"stufe": stufe, "text": text})

    @mcp.tool(
        name="projekt_entscheidung",
        description="""Trägt eine Entscheidung oder neue Regel von Alex zu einem laufenden Projekt ein, im
        Wortlaut. Sie hat Vorrang vor Plan und Paketen: Die Projektleitung prüft die offenen Pakete dagegen und
        schreibt betroffene Abnahmen um. Du überbringst nur, du entscheidest nicht.

        `quelle_art` und `quelle_ref` müssen nachlesbar sein:
        - `auftrag`: Alex hat deinen laufenden Zug selbst begonnen (ref leer). Dann gilt sie sofort.
        - `karte`: message_id der Karte, auf die Alex so geantwortet hat.
        - `austausch`: Nummer des Ereignisses im Austausch des Projekts.
        - `portal`: Alex hat es dir im Portal geschrieben. `quelle_ref` ist `<dein Name>@<ISO-Zeit>` seiner
          Nachricht, etwa `Cloud@2026-11-23T15:34:00Z`, und `text` steht wörtlich darin. Die cloud-api bestätigt
          das (zug-pruefen); dann gilt sie sofort. Passt es nicht, bekommt Alex eine Karte und bestätigt sie.

        `bezug` (optional, #4464): Worauf sich die Entscheidung bezieht. `befund:<section_id>` heißt, Alex hat den
        Befund mit seinen Empfehlungen angenommen, alle Fragen dieser Fassung sind entschieden.
        `befund:<section_id>#<nr>` betrifft eine einzelne Frage. Die Kurzfassung zum Absegnen liest danach, welche
        Fragen noch offen sind.""",
    )
    async def projekt_entscheidung(vorgabe_id: int, text: str, quelle_art: str, quelle_ref: str = "",
                                   bezug: str = "") -> Any:
        body: dict = {"text": text, "quelle": {"art": quelle_art, "ref": quelle_ref}}
        if bezug.strip():
            body["bezug"] = bezug.strip()
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/entscheidungen", json_body=body)

    @mcp.tool(
        name="projekt_entscheidungen",
        description="""Die Entscheidungen von Alex zu einem Projekt, mit Quelle, Prüfung und Stand
        (gilt, abgelehnt).""",
    )
    async def projekt_entscheidungen(vorgabe_id: int) -> Any:
        return await transport("GET", f"{API}/vorgaben/{_seg(vorgabe_id)}/entscheidungen")

    @mcp.tool(
        name="projektleitung_absichten",
        description="""Nur für den Projektleiter eines Projekts (Kennung `Projektleitung-v<id>`): reicht seine
        Absichten ein, im selben JSON wie eine Runde der zustandslosen Leitung. Die project-api prüft jede
        Absicht wie in einer Runde (Phase, Katalog, Tore, geprüfte Entscheidung, Höchstzahl neuer Aufgaben) und
        führt sie aus; Verworfenes steht in der Antwort und im Logbuch.

        Absichten (Liste von Objekten mit `art`): aufgabe_vergeben, erinnern, antworten, annehmen, zurueckgeben,
        abnahme_aendern, plan_aendern, frage_stellen, alex_fragen, logbuch. `lage` (ein, zwei Sätze) und `notiz`
        (Arbeitsnotiz, höchstens 2000 Zeichen) sind freiwillig. Andere Agenten bekommen 403.""",
    )
    async def projektleitung_absichten(vorgabe_id: int, absichten: List[dict], lage: str = "", notiz: str = "") -> Any:
        _, post = await projekt_von(vorgabe_id)
        return await transport("POST", f"{API}/projekt/projekte/{_seg(post)}/absichten",
                               json_body={"absichten": list(absichten), "lage": lage, "notiz": notiz})

    # Project Spaces (#3954, Alex 24.11.2026) --------------------------------------------------------------

    @mcp.tool(
        name="board_freigabe",
        description="""Einen Agenten am Board eines Project Space lesen oder zeichnen lassen, auch dich selbst, oder das
        zurücknehmen (#4012, #8605). Jede Freigabe und jeder Entzug stehen im Rechtebericht.

        - **Auf das Wort deines Menschen** (ohne `paket`): Er hat deinen laufenden Zug selbst begonnen und es dir gesagt,
          etwa „zeichne das auf das Board“, und er ist Freigeber oder verwaltet diesen Space. Der Agent muss ihm gehören.
          Ruf es als Erstes in diesem Zug auf, danach zeichnest du mit `board_objekte_anlegen` und
          `board_objekt_aendern`. Es gilt bis auf Widerruf, auch in späteren Zügen. 403 heißt: nicht umgehen, sondern
          deinen Menschen bitten, es dir selbst zu schreiben.
          `beleg` ist dabei Pflicht: wo und wann er es beauftragt hat und wenige Worte daraus, 10 bis 300 Zeichen, etwa
          `26.12. im Portal, „zeichne das auf das Board“` oder `Beitrag 7776, 25.12.`. Steht der Auftrag in einem
          früheren Zug, nenn diesen. Der Text steht im Rechtebericht, also keine ganzen Nachrichten und nichts Privates.
        - **Als Schritt eines Projekts:** `paket` als `<Beitrag>/<Planschlüssel>`, etwa `6465/I7`. Es ist in der
          Ausführung, sein Tor ist offen, und du bist der Zuständige oder ein Freigeber hat deinen Zug begonnen.
        - `recht`: `read` oder `write`. `space`: Name oder id.
        - `entziehen=true` nimmt dem Agenten das Recht an diesem Board ganz. Dein eigenes gibst du jederzeit selbst
          zurück, das eines anderen nimmt nur der Mensch oder ein Agent in seinem Auftrag.
        - Wer gerade darf: `board_agenten`.""",
    )
    async def board_freigabe(space: Union[int, str], agent: str, paket: Optional[str] = None, recht: str = "write",
                             entziehen: bool = False, beleg: Optional[str] = None) -> Any:
        sid = await space_id_von(str(space))
        if not isinstance(sid, int):
            return sid
        if entziehen:
            return await transport("DELETE", f"{API}/spaces/{_seg(sid)}/board/agenten/{_seg(agent)}",
                                   params=_drop_none({"paket": paket}))
        return await transport("POST", f"{API}/spaces/{_seg(sid)}/board/agenten",
                               json_body=_drop_none({"agent": agent, "recht": recht, "paket": paket, "beleg": beleg}))

    @mcp.tool(
        name="board_agenten",
        description="""Welche Agenten am Board eines Project Space gerade lesen oder zeichnen dürfen (#8605).
        `space`: Name oder id. `aendern` sagt, ob du die Liste ändern darfst.""",
    )
    async def board_agenten(space: Union[int, str]) -> Any:
        sid = await space_id_von(str(space))
        if not isinstance(sid, int):
            return sid
        return await transport("GET", f"{API}/spaces/{_seg(sid)}/board/agenten")

    @mcp.tool(
        name="spaces_liste",
        description="""Die Project Spaces im Projektmanagement: Whiteboards je Thema mit Statements und Projekten.
        id, name und Zahl der Karten; „Allgemein“ (id 0) für Karten ohne Space.""",
    )
    async def spaces_liste() -> Any:
        return await transport("GET", f"{API}/spaces")

    @mcp.tool(
        name="space_posten",
        description="""Legt eine Karte in einen Project Space, so wie sie ist: ein Statement, an dem nichts läuft
        (kein Planer, keine Analyse, keine Projektleitung). Daraus wird erst ein Projekt, wenn der Mensch im
        Canvas „Daraus ein Projekt machen“ wählt. Nenn es dem Menschen gegenüber „Statement“, nicht „Idee“.

        - Nur, wenn dein Mensch es dir ausdrücklich sagt, etwa „hau das in den Project Space“. Nie von dir aus.
        - `text`: genau das, was er meint, wörtlich übernommen, ohne Umformulieren oder Ergänzen. `titel` nur,
          wenn er einen nennt.
        - `space`: Name oder id des Space; ohne Angabe „Allgemein“. Siehst du „Allgemein“ nicht (du bist nur
          Mitglied einzelner Spaces), nimmt es deinen einzigen Space; hast du mehrere, kommt die Liste zurück.
          Gibt es den Namen nicht, kommt ebenso die Liste der Spaces zurück, und du fragst nach.
        - `quelle`: woher es kommt, etwa `gespraech:<dein Name>`.""",
    )
    async def space_posten(text: str, space: Optional[str] = None, titel: Optional[str] = None,
                           quelle: Optional[str] = None) -> Any:
        liste = await transport("GET", f"{API}/spaces")
        if not isinstance(liste, list):
            return liste                      # Fehler der project-api unverändert, etwa fehlendes Recht
        sichtbar = [s for s in liste if isinstance(s, dict) and s.get("id") is not None]
        uebersicht = [{"id": s.get("id"), "name": s.get("name")} for s in sichtbar]
        gesucht = "" if space is None else " ".join(str(space).split()).casefold()
        if gesucht in ("", "0") and any(str(s.get("id")) == "0" for s in sichtbar):
            space_id = 0
        elif gesucht in ("", "0"):
            # Mitglieder sehen „Allgemein“ nicht (6516); mit genau einem Space ist die Wahl eindeutig.
            if len(sichtbar) != 1:
                return {"fehler": "space_noetig", "spaces": uebersicht,
                        "text": "Ohne Angabe ginge es nach „Allgemein“, das du nicht siehst. Frag, in welchen Space."}
            space_id = int(sichtbar[0]["id"])
        else:
            treffer = [s for s in sichtbar if str(s.get("id")) == gesucht
                       or " ".join(str(s.get("name", "")).split()).casefold() == gesucht]
            if not treffer:
                return {"fehler": "space_unbekannt", "text": f"Einen Space „{space}“ gibt es nicht.",
                        "spaces": uebersicht}
            space_id = int(treffer[0]["id"])
        karte = await transport("POST", f"{API}/spaces/{_seg(space_id)}/ideen",
                                json_body=_drop_none({"text": text, "titel": titel, "quelle": quelle}))
        if not isinstance(karte, dict):
            return karte
        return {k: karte.get(k) for k in ("id", "titel", "status", "space_id", "quelle")}

    # Canvas-Handlungen ohne Werkzeug nachgezogen (#7530, Alex 18.12.2026) -----------------------------------

    async def space_id_von(space: Any, archivierte: bool = False) -> Any:
        """id eines Space aus Name oder id, wie bei `space_posten`; sonst ein Fehler mit der Liste."""
        liste = await transport("GET", f"{API}/spaces", **({"params": {"archivierte": "true"}} if archivierte else {}))
        if not isinstance(liste, list):
            return liste
        gesucht = " ".join(str(space).split()).casefold()
        treffer = [x for x in liste if isinstance(x, dict) and x.get("id") is not None
                   and (str(x.get("id")) == gesucht or " ".join(str(x.get("name", "")).split()).casefold() == gesucht)]
        if not treffer:
            return {"fehler": "space_unbekannt", "text": f"Einen Space „{space}“ gibt es nicht.",
                    "spaces": [{"id": x.get("id"), "name": x.get("name")} for x in liste if isinstance(x, dict)]}
        return int(treffer[0]["id"])

    @mcp.tool(
        name="idee_starten",
        description=f"""Macht aus einem Statement im Space ein Projekt, wie „Daraus ein Projekt machen“ im Canvas.

        - Ohne `analyse_partner` plant der Planer sofort; der Plan wartet dann auf `projekt_starten`.
        - Mit `analyse_partner` (1 bis 6 Agenten aus dem Katalog) klärt die Projektleitung zuerst mit ihnen den Stand.
          `analyse_fragen`, `befund` (`projektleitung` oder `reihum`) und `befund_verantwortlich` wie bei
          `vorgabe_anlegen`. Mit Analyse ist das eine Handlung eines Freigebers.
        - `skizzieren=true`: niemand plant, der Mensch skizziert die Pakete (`plan_skizzieren`).
        - `umfang`: `klein`, `normal` oder `gross`. `anhaenge`: eigene Storage-IDs, die mitgehen.
        - Die Projektleitung stellst du danach mit `projektleitung_schalten` ein.
        Geht nur, solange die Karte ein Statement ist. {RECHT}""",
    )
    async def idee_starten(vorgabe_id: int, analyse_partner: Optional[List[str]] = None,
                           analyse_fragen: Optional[List[str]] = None, befund: Optional[str] = None,
                           befund_verantwortlich: Optional[str] = None, skizzieren: bool = False,
                           umfang: Optional[str] = None, anhaenge: Optional[List[int]] = None) -> Any:
        if (befund or befund_verantwortlich) and not analyse_partner:
            return {"fehler": "befund_ohne_analyse",
                    "text": "`befund` und `befund_verantwortlich` gelten nur zusammen mit `analyse_partner`."}
        rumpf: Dict[str, Any] = _drop_none({"umfang": umfang})
        if skizzieren:
            rumpf["planen"] = False
        if anhaenge:
            rumpf["anhaenge"] = [int(a) for a in anhaenge]
        if analyse_partner:
            rumpf["analyse"] = {"partner": list(analyse_partner), "fragen": list(analyse_fragen or [])}
            rumpf["analyse"].update(_drop_none({"befund": befund, "verantwortlich": befund_verantwortlich}))
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/starten", json_body=rumpf)

    @mcp.tool(
        name="idee_aendern",
        description="""Ändert ein Statement im Space, wie das Bearbeiten der Karte im Canvas. Bei einem Projekt geht es
        nicht mehr, dort ist der Text die Grundlage des Plans.

        - `text`, `titel`, `ziel`, `deliverable`: nur, was sich ändert; weggelassen bleibt es.
        - `verbessern=true` ist der Knopf „Verbessern“: Ein Sprachmodell schärft Titel, Beschreibung, Ziel und
          Deliverable und ersetzt sie. Die Antwort enthält unter `vorher` den alten Stand. Geht nur allein, ohne die
          übrigen Felder. Nur, wenn der Mensch es will, und mit seinem Text, nicht mit deinem.""",
    )
    async def idee_aendern(vorgabe_id: int, text: Optional[str] = None, titel: Optional[str] = None,
                           ziel: Optional[str] = None, deliverable: Optional[str] = None,
                           verbessern: bool = False) -> Any:
        felder = _drop_none({"text": text, "titel": titel, "ziel": ziel, "deliverable": deliverable})
        if verbessern:
            if felder:
                return {"fehler": "verbessern_allein",
                        "text": "`verbessern` ersetzt alle Felder; ruf es ohne `text`, `titel`, `ziel` und `deliverable` auf."}
            return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/schaerfen", json_body={})
        if not felder:
            return {"fehler": "nichts_zu_aendern", "text": "Nenn mindestens eines von `text`, `titel`, `ziel`, `deliverable`."}
        return await transport("PUT", f"{API}/vorgaben/{_seg(vorgabe_id)}/text", json_body=felder)

    @mcp.tool(
        name="karte_verschieben",
        description="""Legt eine Karte (Statement oder Projekt) in einen anderen Project Space, wie das Verschieben
        zwischen Spaces im Canvas. `space`: Name oder id; „Allgemein“ ist 0. Gibt es den Namen nicht, kommt die Liste
        der Spaces zurück.""",
    )
    async def karte_verschieben(vorgabe_id: int, space: str) -> Any:
        ziel = await space_id_von(space)
        if not isinstance(ziel, int):
            return ziel
        return await transport("PUT", f"{API}/vorgaben/{_seg(vorgabe_id)}/space", json_body={"space_id": ziel})

    @mcp.tool(
        name="space_anlegen",
        description="""Legt einen neuen Project Space an, wie „Neuer Space“ im Canvas. `name`: das Thema als Hauptwort,
        ein bis drei Wörter, in den Worten des Menschen. Nur, wenn dein Mensch es will. Ein Mensch ohne Freigeberrecht
        (oder sein Agent) verwaltet danach, was er angelegt hat.""",
    )
    async def space_anlegen(name: str) -> Any:
        return await transport("POST", f"{API}/spaces", json_body={"name": name})

    @mcp.tool(
        name="space_aendern",
        description=f"""Einen Project Space umbenennen oder archivieren, wie im Canvas (#7533). `space`: Name oder id.
        `archiviert=true` nimmt ihn aus den Listen, `false` holt ihn zurück; gelöscht wird nichts. Das darf auch der
        Verwalter des Space und sein Agent. {RECHT}""",
    )
    async def space_aendern(space: str, name: Optional[str] = None, archiviert: Optional[bool] = None) -> Any:
        if name is None and archiviert is None:
            return {"fehler": "nichts_zu_aendern", "text": "Gib `name` oder `archiviert` an."}
        # Zurückholen lässt sich nur, was die Liste ohne diesen Zusatz verschweigt.
        sid = await space_id_von(space, archivierte=archiviert is False)
        if not isinstance(sid, int):
            return sid
        return await transport("PATCH", f"{API}/spaces/{_seg(sid)}",
                               json_body=_drop_none({"name": name, "archiviert": archiviert}))

    @mcp.tool(
        name="space_mitglieder",
        description=f"""Wer einen Project Space außer dem Freigeber sehen darf, wie „Mitglieder“ im Canvas.

        - Ohne `emails`: die heutige Liste lesen.
        - Mit `emails`: die Liste **ersetzen** (nicht ergänzen); wer fehlt, verliert den Zugang und das Schreibrecht am
          Board. Lies vorher und gib die vollständige neue Liste an. `[]` leert sie.
        `space`: Name oder id. Setzen darf der Freigeber, ein Agent in seinem Auftrag oder der Zuständige eines
        Pakets mit offenem Tor. Als Zuständiger gib `paket` an, `<Beitrag>/<Planschlüssel>` aus dem Weckruf, etwa
        `7787/I11`: Dann gilt das Ja zu diesem Plan, und es braucht keinen Menschen im Zug. Ohne `paket`: {RECHT}""",
    )
    async def space_mitglieder(space: str, emails: Optional[List[str]] = None, paket: Optional[str] = None) -> Any:
        sid = await space_id_von(space)
        if not isinstance(sid, int):
            return sid
        if emails is None:
            return await transport("GET", f"{API}/spaces/{_seg(sid)}/mitglieder")
        return await transport("PUT", f"{API}/spaces/{_seg(sid)}/mitglieder",
                               json_body=_drop_none({"emails": [str(e).strip() for e in emails], "paket": paket}))

    @mcp.tool(
        name="problem_melden",
        description=f"""Meldet ein Problem in einem laufenden Projekt, wie „Problem melden“ im Canvas. Es steht im
        Austausch, und die Projektleitung macht daraus einen Schritt. `text` in den Worten des Menschen,
        `anhaenge`: eigene Storage-IDs. Während der Analyse nimm `analyse_hinweis`. {RECHT}""",
    )
    async def problem_melden(vorgabe_id: int, text: str, anhaenge: Optional[List[int]] = None) -> Any:
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/problem",
                               json_body={"text": text, "anhaenge": [int(a) for a in anhaenge or []]})

    @mcp.tool(
        name="analyse_hinweis",
        description=f"""Hinweis an alle Analysepartner eines Projekts, solange die Analyse läuft, wie der Kommentar
        mit Bild in der Analyse im Canvas. Jeder Partner bekommt ihn in seinem Gespräch, die Dateien werden ihm
        freigegeben, und die Projektleitung erfährt es. Sonst 409 `keine_analyse`. {RECHT}""",
    )
    async def analyse_hinweis(vorgabe_id: int, text: str, anhaenge: Optional[List[int]] = None) -> Any:
        return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/analyse/hinweis",
                               json_body={"text": text, "anhaenge": [int(a) for a in anhaenge or []]})

    @mcp.tool(
        name="plan_anmerken",
        description="""Anmerkungen am Plan, wie der Rechtsklick auf Schritt, Ziel oder Plan im Canvas. Sie sammeln sich,
        bis jemand `plan_ueberarbeiten` aufruft; dann gehen alle offenen als ein Auftrag an den Planer.

        - Mit `text`: Anmerkung an der aktuellen Fassung anlegen. `bezug`: `schritt:<Schlüssel>` (etwa `schritt:I3`),
          `ziel:<Schlüssel>` oder `allgemein` (Vorgabe).
        - Mit `zuruecknehmen` (id): eine offene Anmerkung zurücknehmen, die eigene oder als Freigeber jede.
        - Ohne beides: die Anmerkungen der aktuellen Fassung lesen.""",
    )
    async def plan_anmerken(vorgabe_id: int, text: Optional[str] = None, bezug: str = "allgemein",
                            zuruecknehmen: Optional[int] = None) -> Any:
        if text and zuruecknehmen is not None:
            return {"fehler": "eines_von_beiden", "text": "Entweder `text` (anlegen) oder `zuruecknehmen`, nicht beides."}
        if zuruecknehmen is not None:
            return await transport("DELETE", f"{API}/vorgaben/{_seg(vorgabe_id)}/anmerkungen/{_seg(zuruecknehmen)}")
        v = await vorgabe_holen(vorgabe_id)
        version = v.get("aktuelle_version") if isinstance(v, dict) else None
        if not version:
            return {"fehler": "kein_plan", "text": "Diese Vorgabe hat noch keine Planfassung."}
        if text:
            return await transport("POST", f"{API}/vorgaben/{_seg(vorgabe_id)}/anmerkungen",
                                   json_body={"version": version, "bezug": bezug, "text": text})
        return await transport("GET", f"{API}/vorgaben/{_seg(vorgabe_id)}/anmerkungen", params={"version": version})

    @mcp.tool(
        name="plan_fassungen",
        description="""Die Planfassungen einer Vorgabe zum Vergleichen, wie „Fassungen“ im Canvas. Ohne `version` alle,
        mit `version` genau diese.""",
    )
    async def plan_fassungen(vorgabe_id: int, version: Optional[int] = None) -> Any:
        if version is not None:
            return await transport("GET", f"{API}/vorgaben/{_seg(vorgabe_id)}/plaene/{_seg(version)}")
        return await transport("GET", f"{API}/vorgaben/{_seg(vorgabe_id)}/plaene")

    @mcp.tool(
        name="projekt_bericht",
        description="""Projektbericht wie im Canvas: Zwischenstand oder, nach dem Abschluss, der festgeschriebene
        Abschlussbericht. Die Kurzfassung zum Absegnen liest nur der freigebende Mensch selbst im Canvas (#4464).""",
    )
    async def projekt_bericht(vorgabe_id: int) -> Any:
        _, post = await projekt_von(vorgabe_id)
        return await transport("GET", f"{API}/projekt/projekte/{_seg(post)}/bericht")

    @mcp.tool(
        name="agent_fragen",
        description="""Stellt einem Agenten eine gezielte Frage über das Projektmanagement, wie „Frage stellen“ in der
        Werkbank des Canvas. Die Frage bekommt einen eigenen Abschnitt; die Antwort liest du mit `agent_fragen_lesen`.

        - `agent`: Name aus dem Katalog. `text`: die Frage. `anforderungen`: bis zu 10 Punkte, die die Antwort
          enthalten soll.
        - Mit `vorgabe_id` wird ein Statement aus dem Board zur Frage; nur dann gehen `anhaenge` (eigene
          Storage-IDs) mit.
        Für eine Frage zu einem Paket nimm `paket_fragen`, unter Agenten sonst IACP.""",
    )
    async def agent_fragen(agent: str, text: str, anforderungen: Optional[List[str]] = None,
                           vorgabe_id: Optional[int] = None, anhaenge: Optional[List[int]] = None) -> Any:
        if anhaenge and vorgabe_id is None:
            return {"fehler": "anhang_ohne_karte", "text": "Dateien gehen nur mit einer Karte aus dem Board (`vorgabe_id`)."}
        rumpf: Dict[str, Any] = {"agent": agent, "text": text, "anforderungen": list(anforderungen or [])}
        if vorgabe_id is not None:
            rumpf["vorgabe_id"] = int(vorgabe_id)
        if anhaenge:
            rumpf["anhaenge"] = [int(a) for a in anhaenge]
        return await transport("POST", f"{API}/projekt/fragen", json_body=rumpf)

    @mcp.tool(
        name="agent_fragen_lesen",
        description="""Deine gezielten Fragen (`agent_fragen`), die neuesten zuerst. Mit `post_id` und `section_id` einer
        Frage stattdessen ihr Status und die Antworten.""",
    )
    async def agent_fragen_lesen(post_id: Optional[int] = None, section_id: Optional[str] = None,
                                 limit: int = 30) -> Any:
        if post_id is not None and section_id:
            return await transport("GET", f"{API}/projekt/fragen/{_seg(post_id)}/{_seg(section_id)}")
        if post_id is not None or section_id:
            return {"fehler": "frage_unvollstaendig", "text": "Für eine einzelne Frage brauchst du `post_id` und `section_id`."}
        return await transport("GET", f"{API}/projekt/fragen", params={"limit": limit})

    @mcp.tool(
        name="board_freigaben",
        description=f"""Board-Freigaben an Agenten, die für Pakete eines Projekts vergeben wurden und noch gelten, wie
        die Aufräumliste im Canvas (#4012). Mit `entziehen=true` nimmt die project-api alle zurück, je mit Vermerk im
        Rechtebericht; das ist eine Handlung eines Freigebers. Einzelne Freigaben: `board_freigabe`. {RECHT}""",
    )
    async def board_freigaben(vorgabe_id: int, entziehen: bool = False) -> Any:
        _, post = await projekt_von(vorgabe_id)
        if entziehen:
            return await transport("POST", f"{API}/projekt/projekte/{_seg(post)}/board-freigaben/entziehen",
                                   json_body={})
        return await transport("GET", f"{API}/projekt/projekte/{_seg(post)}/board-freigaben")

    @mcp.tool(
        name="projekt_wecken",
        description="""Weckt alle, die in einem Projekt jetzt dran sind, wie „Abgleichen“ im Canvas, etwa nach Änderungen
        direkt im Projektbeitrag. Nicht, um einen einzelnen Agenten anzustoßen: dafür `paket_fragen`.""",
    )
    async def projekt_wecken(vorgabe_id: int) -> Any:
        _, post = await projekt_von(vorgabe_id)
        return await transport("POST", f"{API}/projekt/projekte/{_seg(post)}/abgleich", json_body={})

    @mcp.tool(
        name="projekt_kennzahlen",
        description="""Kennzahlen des Projektmanagements, wie die Auswertungen im Canvas. `art`:

        - `eigenstaendigkeit`: Laufen die Projekte von selbst? Je Projekt und gesamt, ohne Testvorgaben; `tage` (1 bis
          90) begrenzt den Zeitraum. Nur für Freigeber und Agenten in ihrem Auftrag.
        - `arbeitsfenster`: Wer wann an welchem Paket gearbeitet hat; `von` (Pflicht) und `bis` als UTC-Zeitpunkt
          mit `Z`, optional `agent`.
        - `befund`: Vergleich der Analyse-Projekte, Befund durch die Projektleitung gegen reihum; `mit_tests` nimmt
          Testvorgaben dazu. Nur für Freigeber und Agenten in ihrem Auftrag.""",
    )
    async def projekt_kennzahlen(art: str, tage: Optional[int] = None, von: Optional[str] = None,
                                 bis: Optional[str] = None, agent: Optional[str] = None,
                                 mit_tests: bool = False) -> Any:
        if art == "eigenstaendigkeit":
            return await transport("GET", f"{API}/projekt/eigenstaendigkeit", params=_drop_none({"tage": tage}))
        if art == "arbeitsfenster":
            if not von:
                return {"fehler": "von_fehlt", "text": "`arbeitsfenster` braucht `von` (UTC, etwa 2026-12-18T00:00:00Z)."}
            return await transport("GET", f"{API}/projekt/arbeitsfenster",
                                   params=_drop_none({"von": von, "bis": bis, "agent": agent}))
        if art == "befund":
            return await transport("GET", f"{API}/auswertung/befund", params={"mit_tests": "true" if mit_tests else "false"})
        return {"fehler": "art_unbekannt", "text": "`art` ist eigenstaendigkeit, arbeitsfenster oder befund."}
