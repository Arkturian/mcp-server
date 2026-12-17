"""Postfaecher einrichten fuer Agenten (#4573, Projekt 38).

Die Werkzeuge rufen den bestehenden Schreibweg von comm-api (`/api/v1/postfaecher`, Projekt 38 I3/I4/I9) mit dem
JWT des aufrufenden Agenten auf. comm-api prueft selbst: Recht `comm:quellen:einrichten` woertlich im JWT, nur im
eigenen Mandanten. Ohne Ausweis geht keine Anfrage hinaus (der Transport wirft vorher), ein API-Schluessel als
Ersatz wird nie genommen.

Ein Kennwort nimmt keines dieser Werkzeuge an. Der Mensch tippt es auf einer Karte ein:
`geheimnis_anfordern(art="generisch", ziel="comm:imap:<kennung>", fuer=<Mensch>)` (cloud-MCP). Trennen bleibt dem
Menschen im Portal; dafuer gibt es hier kein Werkzeug.
"""
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import quote

Transport = Callable[..., Awaitable[Any]]
API = "/api/v1/postfaecher"

KENNWORT = ("Ein Kennwort gibst du nie selbst weiter. Fuer IMAP fordert es der Mensch auf einer Karte ein: "
            "cloud `geheimnis_anfordern(art=\"generisch\", ziel=\"comm:imap:<kennung>\", fuer=<Mail des Menschen>)`. "
            "comm prueft es beim Mailserver und speichert es; danach `postfach_pruefen` ohne Kennwort.")
RECHT = ("Recht: `comm:quellen:einrichten` (bei AuthAPI beantragen), nur im eigenen Mandanten. Fehler kommen als "
         "`{code, …}`: 403 `kein_einrichter`, 404 `postfach_unbekannt`, 409 `kennung_vergeben`/`version_veraltet`, "
         "422 nennt das Feld.")
INTERN = ("`intern`: true, wenn der Mailserver im eigenen Netz der Instanz steht und nur intern auflöst (private "
          "Adresse); braucht zusätzlich das Recht `comm:quellen:intern`, sonst 403 `kein_intern_recht`. Ohne `intern` "
          "verbindet comm nur mit öffentlichen Adressen (Schritt-Code `ziel_gesperrt`).")
FREIGABE = ("Exchange im eigenen Haus mit gemeinsamem Dienstkonto: einmal `anbieterweg=\"dienstkonto\"` (Server wie imap, "
            "Kennwort ueber die Karte), je Mitarbeiter `anbieterweg=\"freigabe\"` mit `dienstkonto`, `email`, `besitzer`=[dieselbe "
            "Adresse] (sonst 422 `besitzer_ist_postfach`), optional `alias` (Vorgabe Teil vor dem @, abweichend nur ein Mensch) "
            "und `senden` (`als` Vorgabe, oder `im_auftrag`). Eine Freigabe oeffnet nur der Besitzer und seine eigenen Agenten. "
            "Kennzeichnet der Mailserver den Ordner Gesendet nicht (SPECIAL-USE), setzt `gesendet_ordner` am "
            "Dienstkonto bzw. imap-Postfach seinen Namen (sonst Pruefcode `gesendet_unklar`).")
ZUGRIFF = ("`zugriff`: \"besitzer_agenten\" (nur an einem privaten Postfach) heisst, alle eigenen Agenten der "
           "Besitzer lesen und senden direkt. Du setzt es nicht selbst: comm schickt dem Besitzer eine Karte "
           "(`zugriff_antrag: an_besitzer`, bei offenem Antrag `offen`), erst sein Ja setzt es. \"\" nimmt es zurueck "
           "(darfst du direkt). 502 `karte_nicht_gesendet`: spaeter erneut.")
GRENZEN = ("Server (`imap_host`, `smtp_host`) nur, wenn sie zur Adresse gehören (Domäne, SRV, MX), sonst 403 "
           "`server_passt_nicht`: dann trägt ein Mensch den Server ein. An einem verbundenen Postfach änderst du nur "
           "`anzeigename` (403 `verbundenes_postfach_nur_mensch`). Das Kennwort tippt ein Besitzer ein.")


def _seg(value: Any) -> str:
    s = str(value or "").strip()
    if not s:
        raise ValueError("leere Kennung")
    return quote(s, safe="")


def _ohne_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def register_postfach_tools(mcp, transport: Transport) -> None:
    """Die Postfach-Werkzeuge auf ``mcp`` anmelden; ``transport(method, path, params=…, json_body=…)``."""

    @mcp.tool(name="postfach_liste", description=f"""Postfächer der Mandanten, in denen du einrichten darfst:
        kennung, mandant, anbieterweg, email, version, Stand des Zugangs. `mandanten` nennt, wo du anlegen darfst.
        {RECHT}""")
    async def postfach_liste() -> Dict[str, Any]:
        return await transport("GET", API)

    @mcp.tool(name="postfach_erkennen", description=f"""Anbieter zu einer Mailadresse erkennen: `google`,
        `microsoft` oder `imap` mit Vorschlag für Server und Ports. Nimm das Ergebnis für postfach_anlegen. {RECHT}""")
    async def postfach_erkennen(email: str) -> Dict[str, Any]:
        return await transport("POST", f"{API}/erkennen", json_body={"email": email})

    @mcp.tool(name="postfach_anlegen", description=f"""Ein Postfach anlegen, sofort wirksam ohne Neustart.
        `kennung`: a-z, 0-9, _ (bis 40). `anbieterweg`: imap | google | microsoft. Bei imap `imap_host` (Port 993),
        optional `smtp_host` (465, 587, 2525). `besitzer`: Mails der Menschen, denen das Postfach gehört; `private`:
        nur Besitzer und gelistete Agenten. {INTERN} {FREIGABE} {ZUGRIFF} Danach: imap → Kennwort über die Karte, google/microsoft →
        postfach_verbinden. {GRENZEN} {KENNWORT} {RECHT}""")
    async def postfach_anlegen(kennung: str, mandant: str, anbieterweg: str, email: str,
                               anzeigename: Optional[str] = None, besitzer: Optional[List[str]] = None,
                               private: Optional[bool] = None, oauth_app: Optional[str] = None,
                               imap_host: Optional[str] = None, imap_port: Optional[int] = None,
                               smtp_host: Optional[str] = None, smtp_port: Optional[int] = None,
                               intern: Optional[bool] = None, dienstkonto: Optional[str] = None,
                               alias: Optional[str] = None, senden: Optional[str] = None,
                               gesendet_ordner: Optional[str] = None,
                               zugriff: Optional[str] = None) -> Dict[str, Any]:
        return await transport("POST", API, json_body=_ohne_none({
            "kennung": kennung, "mandant": mandant, "anbieterweg": anbieterweg, "email": email,
            "anzeigename": anzeigename, "besitzer": besitzer, "private": private, "oauth_app": oauth_app,
            "imap_host": imap_host, "imap_port": imap_port, "smtp_host": smtp_host, "smtp_port": smtp_port,
            "intern": intern, "dienstkonto": dienstkonto, "alias": alias, "senden": senden,
            "gesendet_ordner": gesendet_ordner, "zugriff": zugriff}))

    @mcp.tool(name="postfach_aendern", description=f"""Ein Postfach ändern; `version` aus postfach_liste
        (409 `version_veraltet` nennt die aktuelle). Nur gesetzte Felder ändern sich. Ändern sich Server, Adresse oder
        Anbieterweg, fällt der gespeicherte Zugang weg (`zugang_neu_noetig`). {INTERN} {FREIGABE} {ZUGRIFF} {GRENZEN} {KENNWORT} {RECHT}""")
    async def postfach_aendern(kennung: str, version: int, anzeigename: Optional[str] = None,
                               email: Optional[str] = None, anbieterweg: Optional[str] = None,
                               besitzer: Optional[List[str]] = None, private: Optional[bool] = None,
                               oauth_app: Optional[str] = None, imap_host: Optional[str] = None,
                               imap_port: Optional[int] = None, smtp_host: Optional[str] = None,
                               smtp_port: Optional[int] = None, intern: Optional[bool] = None,
                               alias: Optional[str] = None, senden: Optional[str] = None,
                               gesendet_ordner: Optional[str] = None,
                               zugriff: Optional[str] = None) -> Dict[str, Any]:
        return await transport("PATCH", f"{API}/{_seg(kennung)}", json_body=_ohne_none({
            "version": version, "anzeigename": anzeigename, "email": email, "anbieterweg": anbieterweg,
            "besitzer": besitzer, "private": private, "oauth_app": oauth_app, "imap_host": imap_host,
            "imap_port": imap_port, "smtp_host": smtp_host, "smtp_port": smtp_port, "intern": intern,
            "alias": alias, "senden": senden, "gesendet_ordner": gesendet_ordner, "zugriff": zugriff}))

    @mcp.tool(name="postfach_pruefen", description=f"""Den gespeicherten Zugang prüfen: erreichbar, Zertifikat,
        Anmeldung, Lesen (nur lesend) und eine Prüfmail an das Postfach selbst. Antwort `anzeige` („Lesen ok, Senden
        ok“), `fehler` mit Code und Satz. 409 `zugang_fehlt`: noch kein Kennwort gespeichert. {KENNWORT} {RECHT}""")
    async def postfach_pruefen(kennung: str, benutzer: Optional[str] = None) -> Dict[str, Any]:
        return await transport("POST", f"{API}/{_seg(kennung)}/pruefen",
                               json_body=_ohne_none({"benutzer": benutzer}) or None)

    @mcp.tool(name="postfach_verbinden", description=f"""Google oder Microsoft: Einmal-Link (`weiter`, 24 h) für die
        Zustimmung beim Anbieter. Den Link gibst du dem Menschen (send_to_human); er stimmt in seinem eigenen
        Browser zu. Danach postfach_pruefen. Bei imap 409 `verbinden_nur_oauth`. {RECHT}""")
    async def postfach_verbinden(kennung: str) -> Dict[str, Any]:
        return await transport("POST", f"{API}/{_seg(kennung)}/verbinden")

    @mcp.tool(name="postfach_verlauf", description=f"""Verlauf eines Postfachs: wer wann was geändert hat (nur
        Feldnamen, nie Werte). {RECHT}""")
    async def postfach_verlauf(kennung: str) -> Dict[str, Any]:
        return await transport("GET", f"{API}/{_seg(kennung)}/verlauf")

    @mcp.tool(name="postfach_signatur", description="""Signatur eines Postfachs lesen, setzen oder entfernen (#5770).
        Ohne `text`/`html`: lesen (404 `keine_signatur`). Mit `text` (Pflicht) und optional `html`: setzen. Mit
        `entfernen=true`: entfernen. comm hängt sie an jede Mail dieses Postfachs (Entwurfskarte und send_email): im
        Text nach „-- “, im HTML vor `</body>`. Setzen und entfernen darf nur der Besitzer bzw. sein Agent in einem
        Zug, den der Besitzer selbst begonnen hat (sonst 403 `signatur_nur_besitzer` bzw. `initiator_*`): Die
        Signatur spricht in seinem Namen. HTML: Tabellen-HTML mit Inline-Stilen, Links https/mailto/tel, Bilder nur
        per https (eigene Domain, mit alt/width/height), keine `<style>`, `<link>`, Skripte, Kommentare oder `url()`;
        `<` und `&` im Text als `&lt;`/`&amp;`. Sonst 422 `signatur_ungueltig` mit `fund`. Die Entwurfskarte zeigt
        die Signatur noch nicht; eine Probe an die eigene Adresse lohnt.""")
    async def postfach_signatur(kennung: str, text: Optional[str] = None, html: Optional[str] = None,
                                entfernen: bool = False) -> Dict[str, Any]:
        pfad = f"{API}/{_seg(kennung)}/signatur"
        if entfernen:
            return await transport("DELETE", pfad)
        if text is None and html is None:
            return await transport("GET", pfad)
        return await transport("PUT", pfad, json_body={"text": text or "", "html": html or ""})

    @mcp.tool(name="postfach_leser", description="""Leseliste eines Postfachs (#7080): Ein Agent darf ein Postfach
        lesen, ohne dass sein Besitzer im Gespräch ist, wenn der Besitzer genau ihn per Karte bestätigt hat. Nur
        Lesen, nie Senden, Verschieben oder Markieren.
        `aktion="beantragen"`: Antrag für dich selbst (Name, Mandant und Kennung kommen aus deinem Ausweis); comm
        schickt deinem Besitzer eine Karte, erst sein Ja öffnet. Antwort `stand` `offen` oder `frei`. Dein Besitzer
        muss Besitzer des Postfachs sein (403 `nicht_besitzer`); trägt dein Ausweis noch keine Kennung, 409
        `agent_id_fehlt` (einmal neu starten). 502 `karte_nicht_gesendet`: später erneut.
        `aktion="austragen"`: nimmt den Eintrag von `agent` sofort zurück (Pflicht, auch für dich selbst: dein Name);
        darf der Agent selbst, der Besitzer und der Betreiber.
        `aktion="liste"`: wer das Postfach so liest (nur Besitzer und Betreiber, sonst 403).""")
    async def postfach_leser(kennung: str, aktion: str = "beantragen",
                             agent: Optional[str] = None) -> Dict[str, Any]:
        pfad = f"{API}/{_seg(kennung)}/leser"
        if aktion == "beantragen":
            # Ohne Rumpf: comm-api lehnt auch {} ab (422 rumpf_nicht_erlaubt, 35561 M1).
            return await transport("POST", pfad, content="")
        if aktion == "liste":
            return await transport("GET", pfad)
        if aktion == "austragen":
            if not agent:
                raise ValueError("agent angeben (dein eigener Name, wenn du dich austragen willst)")
            return await transport("DELETE", f"{pfad}/{_seg(agent)}")
        raise ValueError("aktion: beantragen, austragen oder liste")
