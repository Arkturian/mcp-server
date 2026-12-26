# mcp-server (Gateway) auf einer Instanz

Anleitung für Betrieb und `Cloud-release`: woher der Gateway seine Werte nimmt, wie man prüft und zurückrollt.
Muster: `docs/INSTANZ.md` der project-api und der Config-API.

**Stand:** Bisher beschreibt das Dokument nur die Mandanten-Schranke (#4378). Die übrigen Teile des Gateways (Rechte,
Durchreichen, Werkzeuge der einzelnen Server) kommen nach und nach dazu.

## Server `assistent` für persönliche Assistenten (#7512)

**Zweck:** Ein persönlicher Assistent außerhalb der Föderation (Dot in ChatGPT) liest Nachrichten der Agenten seines
Menschen und schreibt ihnen. Der Server unter `/assistent/` hat genau drei Werkzeuge: `nachrichten_lesen`,
`nachricht_senden` und `agenten_auflisten`. Keines nimmt einen Absendernamen an.

**Abhängigkeiten:** cloud-api `/api/assistent/*`. Die Werkzeuge rufen sie mit dem Ausweis des Aufrufers. Als welcher
Assistent er spricht, entscheidet die cloud-api allein an `sub` und `aud` des Ausweises (Liste der Assistenten,
`DATA_DIR/assistenten.db` dort).

**Recht:** nur das ausdrückliche `mcp:assistent`, bei OAuth als Scope `mcp:assistent`. Der Server steht in
`EXPLICIT_ONLY_SERVERS`, Platzhalter (`*`, `mcp:*`, Superadmin ohne Scope) öffnen ihn nicht.

**Trennung der Clients (Konfiguration `MCP_ASSISTENT_AUD`, in der `.env` des Gateways):** die genauen client_ids der
Assistenten, die ChatGPT bei der Anmeldung über die dynamische Registrierung bekommt (AuthAPI liest sie aus und nennt
sie). Ein Token mit einem dieser Clients gilt nur an `/assistent/`, an jedem anderen Server kommt 403
`client_nur_assistent`. Umgekehrt nimmt `/assistent/` nur diese Clients an, alle anderen Tokens bekommen 403
`nur_assistent_client`, auch Agenten, Logins und der ChatGPT-Connector von `/cloud/`. Ein Client in beiden Listen
(`MCP_ERLAUBTE_AUD` und `MCP_ASSISTENT_AUD`) gilt in keiner von beiden. Leer: `/assistent/` nimmt niemanden an. Nach einer Änderung
neu starten, die Liste wird beim Start gelesen.

**Nicht im Katalog der Agenten (#7567):** `GET /` nennt `assistent` nicht, obwohl er eingehängt ist. Aus dieser Liste baut
jeder Knoten den Katalog seiner Agenten. Agenten mit Platzhalterrecht bekamen den Server sonst in ihre Liste, und jeder
Start gab 403 `nur_assistent_client`. ChatGPT braucht die Liste nicht, dort steht die Adresse selbst. Bestehende Agenten
verlieren den Eintrag beim nächsten Start, sobald der Knoten die Liste neu geholt hat (höchstens 15 min).

**Ereignisse (Stufe 2, MCP-Events von OpenAI):** Ein Vorbau (`assistent_ereignisse.py`) vor der App beantwortet
`events/list`, `events/subscribe` und `events/unsubscribe` selbst und ergänzt in der Antwort auf `initialize`
`capabilities.events`. Der Server antwortet dafür mit JSON statt SSE. Abos, Probe und Zustellung liegen in der cloud-api
(`/api/assistent/abos`). Eine gescheiterte Probe der Adresse kommt als JSON-RPC `-32015` mit `data.reason`.

**Prüfen:** `tests/test_assistent_7512.py`, `tests/test_assistent_ereignisse_7512.py`. Am Gateway gibt
`POST /assistent/` mit `tools/call` ohne Recht 403.

**Rückweg:** Revert des Commits, der Server ist dann nicht mehr gemountet. Nachrichten bleiben im Postfach der cloud-api.

**Grenzen:** Keine Zustellung von sich aus (Stufe 2, `events`, folgt). Der Server läuft `stateless_http` wie alle
anderen. Was der Assistent liest und schreibt, geht an OpenAI.

## Server `codepilot` entfernt (#7303)

Seit dem 17.12.2026 gibt es den Server `codepilot` am Gateway nicht mehr (Entscheidung Cloud, #7303).
- **Gründe:**
  - `create_change_request`, `list_projects` und `ask_supervisor` riefen `CODEPILOT_API_BASE=http://localhost:8201`
    am Hub auf. Dort lauscht seit dem Umzug der codepilot-api an den Kern (09.06.) nichts.
  - Das Token dazu (`CODEPILOT_API_TOKEN`, ADMIN) war seit 07.01.2026 abgelaufen.
  - `notify_human` und `ask_human` gibt es gleich am Server `comm`.
- **Konfiguration:** `CODEPILOT_API_BASE` und `CODEPILOT_API_TOKEN` liest kein Code mehr. Auf Instanzen nicht anlegen,
  am Hub sind sie aus der `.env` entfernt.
- **Prüfen:** `tests/test_ohne_codepilot_7303.py`. Am Hub führen `GET /` und `/.well-known/mcp.json` keinen Server
  `codepilot`, und `/codepilot/` antwortet nicht mehr als MCP-Server.
- **Rückweg:** Revert des Commits, dazu die beiden Einträge aus der Sicherung der `.env`. Ein reparierter Weg bräuchte
  ein gültiges Token, deshalb ist der Rückweg nur der Code. Nicht eigens geprobt, ein Deploy bei Rot geht selbst zurück
  (#5177).

## Claude-Laufart einstellen (#5883)

Das Werkzeug `session_config` des Cloud-Gateways reicht das optionale Feld `claude_laufart` über
`PATCH /api/sessions/{name}/config` an die cloud-api weiter. Der Wert je Agent liegt in der Registry.
`knoten` übernimmt die Vorgabe aus der Config-API, `tmux` und `stream-json` wählen den Weg ausdrücklich.
Das Gateway braucht keine neue Einstellung. Voraussetzung ist die cloud-api mit dem Feld aus #5883.

Ebenso `priority` und `pin` (#8548): Sie schützen einen Agenten davor, bei knappem Speicher schlafen gelegt zu werden. Recht und
Wert prüft die cloud-api. Rückweg: Revert, keine Daten. Test: `tests/test_session_config_parent.py`.

Der Aufruf meldet `claude_laufart.alt`, `claude_laufart.neu` und `laufart_wirkt`. Die cloud-api prüft
Berechtigung und Ziel. Bei 403 oder 422 den zurückgegebenen Grund beachten. Fehlen die Antwortfelder,
vor einem Neustart die Fassung der cloud-api prüfen. `neu_starten=true` ist weiterhin Codex vorbehalten.
Bei Claude wirkt das Feld erst beim nächsten Start. Im Pilot nach einer Zugpause gesondert mit
`session_restart` starten und die tatsächliche Laufart in `/api/sessions/all` sowie Health prüfen.

**Prüfen.** `studio-test -- tests/test_session_config_claude_5883.py tests/test_session_config_laufart_4421.py`
prüft Werkzeug, Antwort und Fehler ohne Konto. Nach dem Deploy muss das Schema von `session_config` am
Gateway das optionale Feld enthalten. Offene Verbindungen können noch das alte Schema zeigen.

**Rückweg.** Vor einem Revert des Gateway-Commits je Pilot `tmux` setzen, getrennt neu starten und
Laufart sowie Health prüfen. Die Registry bleibt erhalten. Zuletzt am Gateway geprobt am 15.12.2026.
[Zurück auf 80b67e5](https://github.com/Arkturian/mcp-server/actions/runs/49507773510) mit grüner Health um 09:28:11Z,
[wieder vor auf c6a3960](https://github.com/Arkturian/mcp-server/actions/runs/49508016492) mit grüner Health um 09:29:19Z.
Anschließend lieferte eine neue Verbindung 76 Werkzeuge für `cloud` und das optionale Feld `claude_laufart`.
Der Wechsel der Laufart und der Rückweg je Pilot sind gesondert in der cloud-api zu belegen.

## Personen im Auftrag anlegen (#6820)

**Zweck:** Ein Agent des Betreibers legt im Auftrag seines Menschen eine Person an, ohne dass der Mensch ins Portal muss (Alex, 15.12.2026). Werkzeuge `person_rollen` und `person_anlegen` am Server `cloud`, Modul `auftrag_person_tools.py`.

**Abhängigkeiten:** cloud-api `GET /api/personen/{mandant}/rollen` und `POST /api/personen/{mandant}` (PR #652), dahinter auth-api #6814. Fehlt einer der beiden, kommt 404 bzw. 501 `auth_api_person_unavailable` unverändert zurück.

**Wer darf:** Sichtbar sind die Werkzeuge nur mit dem wörtlichen Recht `nutzer:anlegen:auftrag`. Die Entscheidung trifft die cloud-api: nur ein Agent des Betreibers, nur im laufenden Zug seines Besitzers. Was dieser Mensch vergeben darf, prüft die auth-api.

**Konfiguration:** keine eigene, es gilt `CLOUD_API_BASE`.

**Prüfen:** `tests/test_auftrag_person_6820.py`. Im Betrieb: `person_rollen` mit einem Testmandanten im Zug des Menschen.

**Grenzen:** Kommt beim Anlegen keine Antwort, heißt das `ausgang_unklar` und wird nie von selbst wiederholt. `link_senden` verschickt eine Mail, Vorgabe ist nein.

**Rückweg:** Revert, keine Daten. Nicht eigens geprobt, ein Deploy bei Rot geht selbst zurück (#5177).

## Eigene Karten schließen (#8418)

**Zweck:** Hat ein Mensch eine Frage schon anders beantwortet, schließt der Agent seine Karte selbst. Werkzeug `karte_erledigt(id, grund)` am Server `cloud`, in `server.py` neben `send_to_human`.

**Abhängigkeiten:** cloud-api `POST /api/user-messages/{id}/erledigt` (#3997). Das Werkzeug reicht nur den Ausweis des Aufrufers durch. Ob die Karte ihm gehört und ob ihre Art sich schließen lässt, prüft die cloud-api. Kein Schalter, keine Konfiguration.

**Prüfen:** `tools/list` am Server `cloud` nennt `karte_erledigt`. Eine erfundene Kennung ergibt 404, eine eigene Karte `erledigt`, dieselbe noch einmal `wiederholung: true`.

**Rückweg:** ein Commit zurück. Geschlossene Karten bleiben geschlossen.

**Bekannte Grenze:** Macht die cloud-api aus der Schlussfrage eines Agenten selbst eine Karte (`agent_question`), erfährt er deren Kennung nicht. Seine nächste Rückfrage löst sie ab.

## Zeitaufträge am Server cloud (#7078)

**Zweck:** Agenten legen Zeitaufträge der eigenen swfme-api an, ändern und schalten sie ab (ein Agent wird zu festen Zeiten mit einem festen Text geweckt). Werkzeuge `zeitauftraege`, `zeitauftrag_anlegen`, `zeitauftrag_aendern`, `zeitauftrag_abschalten` am Server `cloud`, Modul `zeitauftrag_tools.py`. Owner der Engine: SWFME.

**Abhängigkeiten:** swfme-api `/api/zeitauftraege` (ab 6daeb5d, Recht `swfme:zeitauftrag:eigene` ab dem Folgestand), Schalter `swfme.zeitauftraege` der Instanz aus der Config-API.

**Wer darf:** Die Werkzeuge reichen nur den Ausweis des Aufrufers durch. Recht, Mandant, Schalter und Grenzen prüft die Engine: `swfme:zeitauftrag:eigene` nur für sich selbst (mindestens 15 Minuten Abstand), `swfme:zeitauftrag:verwalten` für Agenten des eigenen Mandanten (mindestens 5 Minuten), höchstens 3 aktive Aufträge je Agent.

**Konfiguration:** `SWFME_API_BASE` (Gateway-Umgebung), **ohne Vorgabe**. Fehlt sie, antwortet jedes Werkzeug 503 `swfme_nicht_eingerichtet`, und kein Agenten-JWT verlässt den Gateway. Am Hub `https://swfme-api.arkserver.arkturian.com` (setzt Cloud-Operator), auf Kundeninstanzen `http://127.0.0.1:8091` (setzt der Kundenlauf).

**Vorbedingung `nur_wenn` (#7893, Engine #7684):** `zeitauftrag_anlegen` und `zeitauftrag_aendern` reichen `nur_wenn` (`{"neue_post": "<Kennung>"}`) unverändert durch; die Form prüft die Engine (422 `zeitauftrag_ungueltig` mit `grund`). Ein Werkzeugaufruf kann ein weggelassenes Feld nicht von einem ausdrücklichen `null` unterscheiden, darum nimmt beim Ändern nur `nur_wenn_entfernen=true` die Vorbedingung weg (schickt `"nur_wenn": null`). Ohne beides fehlt das Feld im PATCH, und die Vorbedingung bleibt. Beides zugleich: 422 `nur_wenn_widerspruch`, ohne Aufruf.

**Prüfen:** `tests/test_zeitauftrag_tools_7078.py`, `tests/test_zeitauftrag_nur_wenn_7893.py`. Im Betrieb: `zeitauftraege` liefert eine Liste (oder 403 ohne Recht), nicht `swfme_nicht_eingerichtet`.

**Grenzen:** Fehler der Engine kommen mit Status und `detail` unverändert zurück. Kommt beim Anlegen oder Ändern keine Antwort, heißt das `ausgang_unklar`, und es wird nicht von selbst wiederholt.

**Rückweg:** Revert oder `SWFME_API_BASE` leeren. Die Zeitaufträge bleiben in der Engine und laufen weiter; abschalten geht dann über deren REST. Nicht eigens geprobt, ein Deploy bei Rot geht selbst zurück (#5177).

## Paketfassungen festgelegt (#5140)

### Zweck

`constraints.txt` nennt die Fassungen, die am Kern laufen (Python 3.11.9, `pip freeze` vom 05.12.2026; `requirements.lock` ist ein Verweis auf dieselbe Datei, unter diesem Namen liest sie der Deploy, #5382). Dev-CI (`dev.yml`), Build-Probe und Deploy (`deploy.yml`) installieren mit `-r requirements.txt -c constraints.txt`. Die CI prüft damit genau den Stand, der ausgerollt wird. Vorher zog jeder CI-Lauf die neuesten Fassungen; seit `opentelemetry-api` 1.46.0 warf fastapi 0.165.1 beim Anfragen `TypeError`, und die CI war rot, unabhängig vom Code.

### Konfiguration

Keine Werte. Die Datei liegt im Repo.

### Einrichten und Anheben

- Am Kern baut jedes Release ein eigenes venv mit genau diesen Fassungen (#5382). Kundeninstanzen installieren weiter mit `constraints.txt`.
- Anheben: neue Fassungen am Kern ausrollen (mit Probe-Paar), dann `constraints.txt` aus `pip freeze` des Kerns neu schreiben (`/opt/mcp-server/aktuell/venv`), im selben Commit. Nie die Datei allein anheben.
- mcp: 1.27.1 auf Kern und Kundeninstanzen (#5165). Am Kern braucht 1.27.1 `MCP_ALLOWED_HOSTS` (#5168, Abschnitt unten). Die übrigen Fassungen erfüllen alle Untergrenzen von mcp 1.27.1 schon. Der Bootstrap (cloud-api `agentos-tenant-bootstrap.sh`) installiert das Gateway mit dieser Datei; der Kundenlauf zieht weiter `mcp==1.27.1` nach, passend dazu.

### Prüfen

Dev-CI grün mit den Fassungen aus `constraints.txt`; im Lauf stehen fastapi 0.121.0 und kein `opentelemetry-api`.

### Rückweg

Revert, danach wieder freie Fassungen in CI und Deploy.

## Host-Prüfung am öffentlichen Namen (#5168)

### Zweck

Ab mcp 1.24 schaltet FastMCP den Schutz gegen DNS-Rebinding selbst ein, sobald der Server auf 127.0.0.1 lauscht, und lässt dann nur localhost als `Host` zu. Am Hub reicht nginx `Host $host` durch (`mcp.arkturian.com`). Ohne Freigabe bekommt dort jeder MCP-Aufruf 421 „Invalid Host header“, während Health (localhost) 200 meldet. So geschehen am 05.12.2026, 17:05:52Z–17:13:57Z mit Unterbrechung, beim ersten Ausrollen von mcp 1.27.1.

`MCP_ALLOWED_HOSTS` gibt die öffentlichen Namen frei, der Schutz bleibt an (`server.py` `_transport_security`). Der Deploy prüft danach den öffentlichen Namen (`scripts/oeffentlich_pruefen.sh`).

### Konfiguration

| Wert | Quelle | Ohne Wert |
|---|---|---|
| `MCP_ALLOWED_HOSTS` | Umgebung des Prozesses. Am Hub `/etc/mcp-server/mcp-server.env` (systemd, pflegt Cloud), Wert `mcp.arkturian.com`, gesetzt am 05.12.2026 um 17:17:19Z. Kundeninstanzen setzen ihn nicht: Ihr nginx gibt keinen `Host $host` weiter (cloud-api Bootstrap, CW2 N1). | Schutz nur für localhost (ab mcp 1.24); das Journal warnt beim Start „MCP_ALLOWED_HOSTS ist nicht gesetzt“ |

Mit gesetztem Wert gilt der Schutz schon unter mcp 1.21.0 (das Gateway übergibt `transport_security` selbst).

### Einrichten

- Neuer öffentlicher Name für das Gateway: zuerst in `MCP_ALLOWED_HOSTS` (Komma-Liste), Dienst neu starten, dann den vhost umstellen.
- Der Deploy schickt nach der lokalen Prüfung selbst einen anonymen JSON-RPC-`ping` an `https://mcp.arkturian.com/cloud/` (`MCP_PROBE`, Abschnitt „Ausliefern am Hub ohne Docker“). Nur 2xx gilt, sonst stellt er zurück und der Lauf wird rot. `scripts/oeffentlich_pruefen.sh` macht dieselbe Prüfung von Hand und nennt bei 421 den Grund.

### Prüfen

- `bash scripts/oeffentlich_pruefen.sh https://mcp.arkturian.com/cloud/` → `200`, Exit 0.
- Journal seit dem Neustart ohne `Invalid Host header`, `Invalid Origin header` und ohne die Warnung zu `MCP_ALLOWED_HOSTS`.

### Rückweg

- Wert: Zeile aus der Env-Datei entfernen (Backup `mcp-server.env.vor-5168-20261205T171719Z`), Dienst neu starten.
- Release: voriges Release umschalten, Abschnitt „Ausliefern am Hub ohne Docker“. Bis #5382 ging das mit einem Deploy-Auftrag auf einen Zweig. **Zuletzt so gefahren: 09.12.2026, Paar für das Release `d684b85` (#5605 `posts_export_themes`, PR #151):** vor 08:51:03Z (Lauf 48264640322, push nach PR #155), zurück auf `b8a7e36` 09:04:33Z (Lauf 48266836337, Zweig `rueckweg/mcp-5605`, danach gelöscht), wieder vor 09:05:58Z (Lauf 48267070093). Je Schritt Health 200 und öffentliche Probe `…/cloud/` 200. Am Hub `posts_export_themes` in `server.py` 4/0/4. `mcp-werkzeuge-zaehlen` am Kern nach vor und wieder vor: 140 geprüft, 0 ohne Werkzeuge. Davor: **08.12.2026, Paar für das Release `b8a7e36` (#5620 `agentos_jwt` 1.1.1, #5602 `neu_zustellen`):** vor 22:10:52Z (Lauf 48172735303, push nach PR #153), zurück auf `9c2f779` 22:15:12Z (Lauf 48174102765, Zweig `rueckweg/mcp-5620`, danach gelöscht), wieder vor 22:17:49Z (Lauf 48174610358). Je Schritt Health 200 und öffentliche Probe `…/cloud/` 200. Am Hub `neu_zustellen` in `server.py` 4/0/4 und `agentos_jwt.__version__` 1.1.1/1.0.1/1.1.1. `mcp-werkzeuge-zaehlen` am Kern nach vor und wieder vor: 140 geprüft, 0 ohne Werkzeuge. `revocation.json` im `state_dir` `/var/lib/mcp-server/agentos_jwt` trägt danach `sids`. Davor: **07.12.2026, Paar für das Release `6554075` (#5428, `kanal_anhang`):** vor 22:55:20Z (Lauf 47938582327, push), zurück auf `9ea4ab3` 22:57:09Z (Lauf 47939274709, Zweig `rueckweg/mcp-5428`, danach gelöscht), wieder vor 22:58:40Z (Lauf 47939487228). Je Schritt Health 200 und öffentliche Probe `…/cloud/` 200; `kanal_anhang` im Code des Hubs vorhanden bzw. beim Zurück weg. Release über den PR #141 (`cw/mcp-rel-5428`), weil main die Merge-Commits der Release-PRs trägt und `./devops release` nicht vorspulen kann. Davor: 05.12.2026, Paar für das Release `dce1636`: vor 22:32:45Z (Lauf 47577403018), zurück auf `a77430c` 22:34:24Z (Lauf 47577573649, mcp 1.21.0), wieder vor 22:36:03Z (Lauf 47577701085, mcp 1.27.1). Je Schritt Health ok, öffentlicher POST 200 und `mcp-werkzeuge-zaehlen` ohne Sitzung ohne Werkzeuge (mac 5, arkserver 137). Davor: 17:13:57Z (eccf0df → a77430c, Lauf 47546530437).

### Bekannte Grenzen

- Mit dem Schutz bekommen Anfragen mit einem `Origin`-Kopf, der nicht in der Liste steht, 403 „Invalid Origin header“, also Aufrufe direkt aus einem Browser. Erlaubt sind `https://<name>` und localhost.
- Seit #5177 geht ein roter Deploy selbst zurück (Abschnitt „Ausliefern am Hub ohne Docker“). Von Hand bleibt der Rückweg nur nötig, wenn auch der vorige Stand rot ist.

## Ausliefern am Hub ohne Docker (#5382, #5177)

### Zweck

Am Kern (Hub arkturian) rollt der Push auf main aus, ohne Docker-Action, ohne SSH-Schlüssel und ohne Secrets in GitHub. Der Workflow ruft nur `sudo agentos-deploy-hub mcp-server <commit>`. Der Hub holt die Spitze von main selbst und baut daneben ein eigenes Release. Ein gescheiterter Bau trifft den laufenden Dienst deshalb nicht mehr. Kundeninstanzen bekommen das Gateway unverändert über den Kundenlauf.

### Ablauf

1. **Bauen** in `/opt/mcp-server/releases/<commit>`: Code root-eigen, venv mit Python 3.11 aus `requirements.txt` und `requirements.lock`.
2. **Umschalten:** `/opt/mcp-server/aktuell` zeigt auf das Release, `mcp-server.service` startet neu. Der Socket bleibt stehen, neue Verbindungen warten darin.
3. **Lokal prüfen:** `GET http://127.0.0.1:8004/` muss im Feld `commit` genau diesen Commit nennen (`laufstand.py`, einmal beim Start gelesen). `/health` ist dafür nicht geeignet: Es fragt acht andere Dienste ab und wird 207, sobald einer klemmt.
4. **Öffentlich prüfen:** ein anonymer `ping` an `https://mcp.arkturian.com/cloud/`, nur 2xx gilt.
5. **Rot** bei 3 oder 4: Das vorige Release wird wieder umgeschaltet und genauso geprüft, der Lauf bleibt rot (#5177). Anlass war der 05.12.2026: Der Hub lief zweimal minutenlang auf einem Stand, der für jeden Agenten 421 antwortete, während Health grün war.

Ohne `.deployed-commit` (Entwicklung, ältere Kundeninstanz) steht `commit: null` in der Antwort, der Dienst läuft normal.

### Konfiguration

| Wert | Quelle |
|---|---|
| Unit, Socket, Benutzer, sudoers, `mcp-server.conf` mit `MCP_PROBE` | `agentos-betrieb`, `arkturian/README.md` |
| Umgebung | `/etc/mcp-server/mcp-server.env` (root 0600, nur Namen im Protokoll) |
| Daten | `/var/lib/mcp-server`, vom Release unabhängig |

### Prüfen

- `curl -s http://127.0.0.1:8004/` am Hub: `commit` ist der Commit auf main.
- `bash scripts/oeffentlich_pruefen.sh https://mcp.arkturian.com/cloud/` endet mit 0.
- Am Kern `/usr/local/sbin/mcp-werkzeuge-zaehlen`: keine Sitzung neu ohne Werkzeuge.
- `tests/test_laufstand_5382.py` hält Commit-Angabe, Workflow und Fassungen fest. Bau, Umschalten, beide Prüfungen und den Rückweg testet `agentos-betrieb`, `tests/test_python_release_5382.py`.

### Rückweg

Als root am Hub, das vorige gesunde Release liegt fertig dort:

```bash
ln -s releases/<commit> /opt/mcp-server/.n && mv -T /opt/mcp-server/.n /opt/mcp-server/aktuell && systemctl restart mcp-server
```

Dauerhaft zurück: den Commit auf dev zurücknehmen und nach main bringen. Einen anderen Zweig oder einen alten Commit rollt der Deploy nicht aus, er nimmt nur die Spitze von main. Deshalb gibt es `release.sh --target` nicht mehr.

Zuletzt geprobt am 24.12.2026 beim Umzug (#5382): Release `9ba4df4d` aktiv 09:37:00Z, zurück auf alte Unit und alten Ordner 09:43:00Z, gesund 09:43:05Z, wieder vor 09:49:01Z, gesund 09:49:05Z. Der Wechsel zwischen zwei Releases mit dem Befehl oben ist am selben Tag geprobt: Release `9ff13bde` aktiv 10:11:28Z (Lauf 51562687874), zurück auf `9ba4df4d` 10:17:02Z, wieder vor 10:22:28Z. Je Schritt nannte `GET /` nach höchstens 6 s den richtigen Commit, Health und öffentlicher `ping` 200, danach am Kern 118 geprüft, 0 ohne Werkzeuge. Über den alten Workflow zuletzt: 06.12.2026, Release `c40b217`: vor 08:20:02Z, zurück auf `dce1636` 08:22:06Z, wieder vor 08:23:39Z.

### Bekannte Grenzen

- Der Rückweg stellt keine Umgebungsdatei und keine Unit wieder her: Hat jemand zwischen zwei Releases `mcp-server.env` geändert, bleibt das.
- Reine Doku-Änderungen lösen keinen Deploy aus. `commit` nennt dann einen älteren Stand als die Spitze von main.
- Zwischen zwei Neustarts mindestens fünf Minuten lassen (#4646).

## Abweisungen ohne Token protokollieren (#5871)

### Zweck

Ohne Token antwortet das Gateway auf alles außer dem Handshake mit 403 `{"error":"Authorization required"}` (34 Byte), auf GET mit 405. Ausnahme seit #7464: Eine einzelne Anfrage `server/discover` mit `id` (Text oder ganze Zahl) an genau einen eingehängten Endpunkt (`/<pfad>/`, wie `mount_mcp` ihn einträgt) beantwortet das Gateway selbst mit 200 und JSON-RPC `-32601 Method not found`, ohne Weiterleitung und ohne Angabe. Claude Code ab 2.1.352 schickt sie beim Start vor dem headersHelper; vorher löste sie bei großen Neustarts den Alarm `mcp_verbinden_403` aus. Auf dem öffentlichen Weg (`X-AgentOS-Weg`), für Stapel, andere Pfade und jede andere Methode bleibt es bei 403, und diese Abweisungen zählt der Alarm weiter. Bis #5871 schrieb es dazu keine Zeile. Am 09.12.2026 standen am Hub Wellen solcher 403 von Satelliten (oneal 52, tommy 48 in zehn Minuten); ob ein Recht fehlte (`RBAC denied`, mit Zeile) oder das Token ganz, ließ sich nur an der Länge der Antwort erraten. Ursache war ein Agent, dessen Helper beim Start kein Token bekam (cloud-api #5871).

Jetzt schreibt das Gateway je Abweisung ohne Token (nur die 403, nicht die 405 auf GET):

```text
WARNING mcp-auth ohne Token abgewiesen: server=cloud methode=tools/list von=62.225.187.68 ua=claude-code/2.1.200 weitere=0
```

- `server` nennt nur Server, die das Gateway einhängt (`server.mount_mcp` trägt sie in `auth.GATEWAY_SERVER` ein). Jeder andere Pfad heißt `?` und teilt sich einen Schlüssel, damit ein Aufrufer ohne Anmeldung weder Steuerzeichen noch lange Texte ins Journal schreibt (Zweitprüfung Cloud-worker2, M1).
- `von` ist die **letzte** Adresse aus `X-Forwarded-For` (die setzt unser nginx; die erste gibt der Aufrufer selbst an), sonst die des Aufrufers. `ua` ist der User-Agent. Beide sind gekürzt und ohne Steuerzeichen. Kein Rumpf, keine Abfrage, kein Kopf außer diesen beiden.
- Je Server, Absender und Programm höchstens eine Zeile alle `MCP_OHNE_TOKEN_LOG_S` Sekunden. Die dazwischen abgewiesenen zählt `weitere` in der nächsten Zeile desselben Schlüssels.
- Über alle Schlüssel höchstens `MCP_OHNE_TOKEN_GRENZE` Zeilen (Vorgabe 100) je Abstand. Was darüber liegt, nennt die erste Zeile des nächsten Abstands als `ueber_grenze=<n>`.

### Konfiguration

| Wert | Quelle | Vorgabe |
|---|---|---|
| `MCP_OHNE_TOKEN_LOG_S` | Umgebung des Dienstes (dienstlokal) | `60` |
| `MCP_OHNE_TOKEN_GRENZE` | Umgebung des Dienstes (dienstlokal) | `100` |

### Prüfen

```bash
journalctl -u mcp-server --since "-1h" | grep -c "ohne Token abgewiesen:"
```

Eine Zeile mit `von=<Adresse eines Satelliten>` heißt: Ein Agent dort verbindet ohne Token. Dann zeigt die cloud-api des Knotens den Agenten als `werkzeuge_fehlen` mit dem Grund „kein Agent-Token beim Start“.

### Rückweg

Code zurück (Rückweg des Deploys, siehe oben). Die Zeile ist rein lesend; ohne sie antwortet das Gateway wie zuvor.

### Bekannte Grenzen

- Der Speicher der Drossel hält höchstens 512 Schlüssel; darüber beginnt er neu. Dann kann je Schlüssel einmal eine Zeile früher kommen.
- `von` ist keine Identität: Hinter einer Adresse laufen viele Agenten. Welcher Agent es war, steht nur in der cloud-api seines Knotens.

## Absage nach Werkzeugrecht nennt den erlaubten Weg (#4171, #8146)

- **Wann:** Das Token ist gültig, aber die Rolle darf das Werkzeug nicht. Die Antwort ist ein Werkzeugergebnis mit `isError: true` und beginnt mit `rolle_gesperrt:`, kein 403.
- **Seit #8146** nennt der Text dahinter, was der Aufrufer auf demselben Server darf, das ähnlichste zuerst und höchstens acht Werkzeuge. Anlass: Der Assistent eines Kunden griff zu `gmail_search_all`, las nur „gesperrt, nicht wiederholen“ und sagte ab, obwohl er die Mail mit `gmail_list_messages` hätte lesen dürfen.
- **Genannt wird nur,** was die Rechte des Aufrufers wörtlich enthalten. Bei Servern mit Live-Abgleich (`MCP_LIVE_RECHTE_SERVER`) zählt der aktuelle Stand der auth-api. Platzhalter und Rechte-Stufen nennen kein Werkzeug, dann fehlt der Zusatz.
- **An den Rechten ändert sich nichts.** Werkzeuge mit ausdrücklichem Recht (`MCP_NUR_AUSDRUECKLICH`) behalten ihren eigenen Text mit dem Hinweis auf den Neustart.
- **Prüfen:** `tests/test_rolle_gesperrt_4171.py`. **Rückweg:** Commit zurücknehmen, keine Daten.

## Mandanten-Schranke (#4378)

### Zweck

An manchen Servern zählt neben dem Recht im Token auch der Mandant (Cloud-Security AP 2.2). Ein Agent mit `tenant`
bekommt dort 403, wenn sein Mandant für den Server nicht zugelassen ist. Menschen-Tokens prüft der Gateway über
`roles[].tid`, Agenten-Tokens ohne `tenant` lässt er durch (`auth.mandant_gesperrt`).

Seit #4378 ist die Liste ein gemeinsamer Parameter der Config-API. Dieselbe Ableitung liefert der cloud-api
`cloud.mcp_mandanten_schranke`, und die cloud-api streicht damit die gesperrten Server aus der Serverliste der Agenten.
Ohne diesen Abgleich versuchten 31 Agenten in 8 Mandanten bei jedem Start Verbindungen, die hier scheitern.

### Abhängigkeiten

- Config-API: liefert den Schnappschuss (PR #37 und #38 im Repo `config-api`, Kontolauf). Fällt sie aus, bleibt der
  zuletzt gelieferte Schnappschuss liegen und gilt weiter.
- Sonst keine. Der Gateway fragt keinen Dienst nach der Schranke.

### Konfiguration

| Wert | Quelle | Vorgabe |
|---|---|---|
| `mcp.mandanten_schranke` | Config-API, Schnappschuss `schnappschuss-mcp-gateway.json`; Soll in `soll/instanzen/<instanz>.yaml`, Block `mcp_schranke`; Eigner Config | ohne Schnappschuss der Rückfall |
| `MCP_MANDANTEN_SCHRANKE` | Umgebung des Prozesses (am Kern `/etc/mcp-server/mcp-server.env` über systemd), nur als Rückfall | leer: keine Schranke |
| `MCP_CONFIG_FAKTEN_DIR` | Umgebung, dienstlokal | `/var/lib/mcp-server/config-fakten` |

- **Form im Schnappschuss:** `{"format": 1, "dienst": "mcp-gateway", "werte": {"mcp.mandanten_schranke": {"artrack":
  {"mandanten": "arkturian"}, "oneal-storage": {"mandanten": "arkturian,oneal,oneal-europe"}}}}`. Ein Server ohne Zeile
  ist offen.
- **Form der Variable:** `srv1,srv2:mand1,mand2;srv3:mand3`.
- **Vorrang:** Ein gültiger Wert im Schnappschuss gilt allein. Fehlt die Datei, fehlt der Wert, gehört die Datei einem
  anderen Dienst, ist eine Zeile nicht lesbar oder die Tabelle leer, gilt die Variable. Dazu kommt eine Warnung
  `mcp-auth` je Zustand der Datei. Eine leere Tabelle schaltet die Schranke also nie still ab (Cloud-Security 15229,
  A1). „Alles offen“ heißt im Soll: kein Block `mcp_schranke`.
- **Neu gelesen** wird nur, wenn sich `stat` der Datei ändert. Eine neue Lieferung wirkt ohne Neustart.
- Geheimnisse gibt es hier keine.

### Einrichten

Nichts von Hand. Die Config-API legt die Datei mit dem Kontolauf ab, Besitzer wie `/var/lib/mcp-server`. Solange ihr
Ziel für `mcp-gateway` fehlt (`kein_ziel`, Klärung Config mit Cloud-release), gilt die Variable wie bisher. Eine
Kundeninstanz ohne Lieferung braucht nichts, dort gilt ihre eigene Variable bzw. keine Schranke.

### Prüfen

- Log nach dem Start: Ohne Datei steht einmal „Kein Schnappschuss der Config-API unter …, es gelten die Variablen“, ohne
  Wert „Schnappschuss ohne mcp.mandanten_schranke …“. Mit gültigem Wert steht nichts.
- Abweisung: `journalctl -u mcp-server | grep "Mandanten-Schranke: agent="` zeigt die abgewiesenen Aufrufe. Nach #4378
  sollen dort nur noch echte Fehlversuche stehen, weil die cloud-api die gesperrten Server nicht mehr einträgt.
- Tests: `tests/test_mandanten_schranke_config_4378.py` (Schnappschuss, Rückfall, Wechsel ohne Neustart) und
  `tests/test_mandanten_schranke_ap22.py` (Regel selbst).

### Rückweg

- Code: `git revert` des Commits, dann `./devops release`. Der alte Stand liest nur die Variable. Sie bleibt deshalb in
  `/etc/mcp-server/mcp-server.env` stehen, solange der Schnappschuss neu ist.
- Wert: Ein falscher Wert wird im Soll der Config-API zurückgenommen. Die Datei zu löschen führt zurück auf die
  Variable.
- **Zuletzt geprobt am:** 30.11.2026, Rückweg des Werts mit Config (`rueckweg --ohne-sperre` am Kern): zurück 12:13:22Z (Kopie ohne Wert 12:13:23Z). Das laufende Gateway meldete um 12:13:28Z einmal „Schnappschuss ohne mcp.mandanten_schranke, es gilt MCP_MANDANTEN_SCHRANKE“ und sperrte gleich wie vorher aus der Variablen. Wieder vor 12:42:23Z, 10 Zeilen, keine Warnung. Health je Schritt 200 (#4378, Kommentar 15554). Der Rückweg des Codes (`git revert`) ist nicht gefahren.

### Bekannte Grenzen

- Die Schranke gilt je Gateway. Knoten mit eigenem Gateway brauchen eine eigene Lieferung (#4379).
- Agenten-Tokens ohne `tenant` werden nicht geprüft. Das betrifft ältere Tokens eigener Agenten.
- Weichen Schnappschuss und Variable voneinander ab, warnt der Gateway nicht. Es gilt der Schnappschuss.
- journald verwirft beim Start des Gateways viele Zeilen (29.11.: 38 773 um 19:30:41Z). Die einmalige Warnung zum Schnappschuss kann darunter fehlen, und `grep -c "Mandanten-Schranke: agent="` über einen Zeitraum ist nur eine Untergrenze.

## Offene Server aus der Config-API (7281/I2a)

### Zweck

Offene Server darf jeder angemeldete Agent der Instanz ohne eigenes Recht `mcp:<server>:*` nutzen (#2679), am Kern
heute `drive`, `llmtime` und `projekt`. Seit 7281/I2a (#6315) liest der Gateway die Liste aus der Config-API statt nur
aus `MCP_OFFENE_SERVER` (`auth.offene_server()`, wie `mandanten_schranke()`). So erhalten Kundenagenten `drive` ohne
Handarbeit an der `.env` des Hubs, und eine Änderung im Soll wirkt ohne Neustart.

### Abhängigkeiten

- Config-API: liefert `mcp.offene_server` im selben Schnappschuss wie die Mandanten-Schranke (Marke 09cc1c0,
  12.12.2026). Die cloud-api bekommt dieselbe Liste als `cloud.mcp_offene_server` (7281/I3).
- Sonst keine.

### Konfiguration

| Wert | Quelle | Vorgabe |
|---|---|---|
| `mcp.offene_server` | Config-API, Schnappschuss `schnappschuss-mcp-gateway.json`; Eigner Config | ohne Schlüssel der Rückfall |
| `MCP_OFFENE_SERVER` | Umgebung des Prozesses (`/etc/mcp-server/mcp-server.env`), nur als Rückfall, kommagetrennt | leer: nichts offen |

- **Form im Schnappschuss:** `{"werte": {"mcp.offene_server": ["drive", "llmtime", "projekt"]}}`, eine Liste von
  Servernamen.
- **Vorrang (SWFME 1ee42cfd):** Eine gültige Liste gilt allein, auch `[]`, das heißt dann: nichts offen. Die Variable
  gilt nur, wenn die Datei fehlt oder nicht lesbar ist, der Schlüssel fehlt oder die Liste nicht lesbar ist (keine
  Liste, ein Name ungültig oder doppelt). Dazu kommt eine Warnung `mcp-auth` je Zustand der Datei.
- `EXPLICIT_ONLY_SERVERS` geht vor der Liste, und für die Rolle `projektleitung` gelten offene Server nie
  (`ROLLEN_OHNE_OFFENE_SERVER`).
- **Neu gelesen** wird nur, wenn sich `stat` der Datei ändert.

### Einrichten

Nichts von Hand. Die Config-API legt die Datei mit dem Kontolauf ab. Kundeninstanzen bekommen ihre Liste mit dem
nächsten Kundenlauf, bis dahin gilt dort die Variable bzw. nichts.

### Prüfen

- Log: Ohne Schlüssel steht einmal „Schnappschuss ohne mcp.offene_server, es gilt MCP_OFFENE_SERVER“, bei einem
  unlesbaren Wert „Schnappschuss: mcp.offene_server nicht lesbar …“. Mit gültigem Wert steht nichts.
- Live: Ein Agent ohne Recht `mcp:drive:*` erreicht `/drive/` mit 200, solange `drive` in der Liste steht.
- Tests: `tests/test_offene_server_config_7281.py` (Liste, `[]`, Rückfall, Wechsel ohne Neustart, `EXPLICIT_ONLY`) und
  `tests/test_offene_server.py` (Regel selbst).

### Rückweg

- Code: `git revert` des Commits, dann Release. Der alte Stand liest nur `MCP_OFFENE_SERVER`. Sie bleibt deshalb in der
  `.env` des Hubs stehen, am Kern mit demselben Inhalt wie die Liste.
- Wert: Ein falscher Wert wird im Soll der Config-API zurückgenommen. Fehlt der Schlüssel, gilt sofort wieder die
  Variable.
- **Zuletzt geprobt am:** noch nicht.

### Bekannte Grenzen

- Die Variable und die Liste können auseinanderlaufen. Am Hub stehen heute beide auf `drive,llmtime,projekt`. Ändert
  Config die Liste, bleibt die Variable alt und gilt nur noch im Rückfall.

## Buchhaltung je Mandant (#5046)

### Zweck

business-api bindet den Mandanten an den API-Schlüssel. Bis #5046 nahm der Gateway für jeden Aufrufer denselben
Schlüssel `BUSINESS_API_KEY`, also landete jeder Aufrufer mit `mcp:business` in derselben Buchhaltung. Jetzt wählt
`call_business_api` den Schlüssel nach dem Heimat-Mandanten des geprüften Aufrufers (`tenant`-Claim,
`auth.current_caller_home_tenant`, #3811). Ohne Heimat-Mandant oder ohne Eintrag geht keine Anfrage hinaus, das
Werkzeug meldet `business_mandant_nicht_eingerichtet`. Einen Rückfall auf einen anderen Mandanten gibt es nicht.

### Abhängigkeiten

- business-api: je Mandant ein Eintrag in `tenants` und ein aktiver Schlüssel in `tenant_api_keys`.
- Mandanten-Schranke (oben): Sie lässt den Server `business` heute nur für `arkturian` zu. Ein weiterer Mandant braucht
  dort zusätzlich eine Freigabe im Soll der Config-API, sonst endet sein Aufruf schon mit 403 vor diesem Schritt.
- Das Recht `mcp:business` des Aufrufers vergibt AuthAPI.

### Konfiguration

| Wert | Quelle | Vorgabe |
|---|---|---|
| `BUSINESS_API_KEYS` | Umgebung des Prozesses, am Kern `/etc/mcp-server/mcp-server.env` (systemd); Geheimnis | leer: business ist nicht eingerichtet |
| `BUSINESS_API_BASE` | Umgebung, dienstlokal | `https://business-api.arkturian.com` |

- **Form:** JSON-Objekt `{"<AgentOS-Mandant>": "<business-Schlüssel>"}`. Mandanten wie `[a-z0-9_-]{1,64}`, Schlüssel
  nicht leer. Ungültiges wird beim Start verworfen und als Fehler `BUSINESS_API_KEYS …` gemeldet, der Schlüssel steht
  nie im Log. Gültige Einträge gelten weiter.
- Die Paare sind Geheimnisse. Deshalb liegen sie beim Dienst und nicht in der Config-API.
- `BUSINESS_API_KEY` liest der Gateway seit #5046 nicht mehr. Die Variable bleibt nur für den Rückweg stehen.
- `/health` von business-api ist öffentlich. Probe und Werkzeug `service_health` rufen es ohne Schlüssel auf.

### Einrichten

- **Am Kern, einmalig vor dem Release von #5046:** `BUSINESS_API_KEYS` mit dem bisherigen Schlüssel für `arkturian`
  in beide Dateien schreiben. Das geht per Skript, das den Wert aus `BUSINESS_API_KEY` übernimmt, ohne ihn auszugeben.
  Der alte Stand liest die neue Variable nicht, der Schritt ist also schon vor dem Release ohne Wirkung sicher.
- **Neuer Mandant mit eigener Buchhaltung:** in business-api einen Mandanten mit Schlüssel anlegen, den Eintrag in
  `BUSINESS_API_KEYS` ergänzen, den Gateway neu starten, die Mandanten-Schranke für `business` im Soll der Config-API
  erweitern und das Recht bei AuthAPI beantragen.
- Kundeninstanzen ohne eigene business-api brauchen nichts. Ohne Variable sind die business-Werkzeuge dort nicht
  eingerichtet.

### Prüfen

- `journalctl -u mcp-server | grep BUSINESS_API_KEYS` ist nach dem Start leer. Steht dort etwas, ist ein Eintrag verworfen.
- Ein business-Werkzeug als Agent von `arkturian` (etwa `business.clients_list`) liefert die bisherigen Daten.
- Tests: `tests/test_business_mandant_5046.py` (Schlüssel je Mandant, keine Anfrage ohne Eintrag, Kopfzeilen,
  Health, Lesen der Variable).

### Rückweg

- Code: `git revert` des Commits, dann `./devops release`. Der alte Stand liest `BUSINESS_API_KEY`. Die Variable bleibt
  deshalb neben `BUSINESS_API_KEYS` stehen, bis der Rückweg geprobt ist.
- Daten sind nicht betroffen.
- **Zuletzt geprobt am:** 04.12.2026, Probe-Paar mcp-server durch Cloud-worker (PR #111 zurück, PR #112 vor,
  Health beide Male grün).

### Bekannte Grenzen

- Agenten-Tokens ohne `tenant` und Menschen-Tokens ohne `tenant`-Claim haben keinen Heimat-Mandanten. Sie bekommen
  `business_mandant_nicht_eingerichtet`.
- Zwei Mandanten mit demselben Schlüssel teilen sich eine Buchhaltung. Der Gateway warnt davor nicht.
- Eine Änderung an `BUSINESS_API_KEYS` wirkt erst nach einem Neustart.

### PDF holen und Buchungen korrigieren (#8154)

- **Zweck:** Agenten einer Instanz erreichen die business-api nur über das Gateway. Damit können sie den Weg
  „Entwurf prüfen“ mit PDF gehen und falsch eingeordnete Buchungen selbst berichtigen.
- **Werkzeuge:**
  - `business.documents_pdf` holt `GET /documents/{id}/pdf` mit dem Schlüssel des Mandanten und legt die Datei privat
    im Storage ab. Zurück kommen Nummer, Dateiname, Größe, Prüfsumme, ein Hinweis und `gebunden_an`, nie der Inhalt.
    `gebunden_an` nennt, was der Storage bestätigt: den Agenten immer (sonst Fehler `storage_bindung_fehlt`), den
    Besitzer nur, wenn die auth-api ihn nennt. Jeder Aufruf legt eine neue Datei an. Nur für Agenten.
  - Fehler von `documents_pdf` nennen nur Status oder Fehlerklasse, im Werkzeug wie im Protokoll. Adresse und
    Antworttext können Daten des Belegs tragen.
  - `business.transactions_update`, `business.transactions_set_scope`, `business.documents_update_draft` (nur die
    Notiz), `business.categories_create`, `business.categories_seed`. `business.transactions_list` kennt jetzt
    `month`, `is_business` und `offset`.
  - `transactions_set_scope` hebt keine alten Werte auf, das `audit_log` nennt nur Filter, neuen Wert und Zahl. Bei
    einer gemischten Auswahl vorher `id` und `is_business` aus `transactions_list` festhalten und einzeln
    zurückstellen. Der Kategoriefilter der Liste sucht Teiltext, die Sammeländerung vergleicht genau.
- **Bewusst nicht dabei:** Betrag einer Buchung und Bankverbindung eines einzelnen Belegs. Die Bankverbindung bestimmt,
  wohin der Kunde zahlt, dafür gilt `tenant_update` mit seinem ausdrücklichen Recht.
- **Konfiguration:** nichts Neues. Die Marken nennt der Text nicht mehr, sie stehen in der Markendatei der business-api.
- **Reihenfolge:** Der Schutz für Zahlungen zu Belegen (409 `buchung_mit_beleg`, Feld `behalten`) und die Auswertungen
  ohne Privates kommen aus der business-api mit #8154. Mit einer älteren business-api laufen die Werkzeuge auch, aber
  ohne diesen Schutz.
- **Prüfen:** `tests/test_business_werkzeuge_8154.py`. Am Kern: `documents_pdf` für einen eigenen Beleg, danach
  `assets_download`, die Prüfsumme ist gleich.
- **Rückweg:** `git revert` des Commits, dann `./devops release`. Abgelegte Dateien bleiben im Storage.

### Firmendaten des Mandanten (#5095)

- **Zweck:** Eine Instanz mit eigener business-api pflegt ihre Firmendaten selbst: Firmenwortlaut, Anschrift,
  UID, Firmenbuch, Bank, Steuersatz, Präfixe und Startnummern der Belege. Felder und Regeln stehen in
  `business-api/docs/INSTANZ.md`, Abschnitt 7.
- **Werkzeuge:**
  - `business.tenant_get` ruft `GET /api/v1/tenants/me`.
  - `business.tenant_update` ruft `PATCH /api/v1/tenants/me` und schickt nur die genannten Felder. Ohne Feld geht
    keine Anfrage hinaus.
  - Beide nehmen den Schlüssel des eigenen Mandanten aus `BUSINESS_API_KEYS`.
- **Recht:** `tenant_update` ändert auch die Bankverbindung auf allen Rechnungen. Deshalb steht
  `business:tenant_update` in der Vorgabe von `MCP_NUR_AUSDRUECKLICH`: Nur das wörtliche Recht
  `mcp:business:tenant_update` öffnet es, `mcp:business:*`, `mcp:*` und `*` nicht. Wer `MCP_NUR_AUSDRUECKLICH`
  setzt, ersetzt die Vorgabe und muss den Eintrag mitnehmen. `tenant_get` öffnet wie jedes Werkzeug auch der
  Platzhalter.
- **Prüfen:** Tests in `tests/test_business_firmendaten_5095.py` (Pfad und Schlüssel, nur genannte Felder, Gateway
  mit Platzhalter gesperrt, mit ausdrücklichem Recht offen). Am Kern: `business.tenant_get` als Business liefert
  den Mandanten `arkturian`.
- **Rückweg:** `git revert` des Commits, dann `./devops release`. Daten sind nicht betroffen. Zuletzt geprobt am:
  noch nicht.

## Schaubilder aufs Board (#8643)

### Zweck
`board_schaubild_setzen` (Server `content`, `board_tools.py`) legt ein ganzes Schaubild aus einer JSON-Datei im Storage aufs Live-Whiteboard und aktualisiert es später. Der Agent nennt nur die Nummer der Datei. Was Menschen inzwischen verschoben, geändert oder gelöscht haben, bleibt; das entscheidet die content-api (`content/services/board_schaubild.py`). Private Bilder bindet das Gateway ans Board, mit demselben Aufruf wie `media_bind`: bei `board_objekte_anlegen` die im Aufruf genannten, bei `board_schaubild_setzen` nur die in `bilder_binden` genannten, und davon nur, was die content-api danach als am Board liegend bestätigt (`bilder`). Aus einer Datei allein wird nichts sichtbar. `board_get(detail="knapp")` lässt Texte weg.

### Abhängigkeiten
- content-api ab dem Merge von #8643 (`PUT /api/v1/posts/{id}/board/schaubilder/{name}`, `GET /board?detail=`). Davor kommt 404 bzw. bleibt `detail` ohne Wirkung.
- cloud-api der Instanz (`POST /api/agents/self/media-urls`) und storage-api unter `STORAGE_API_BASE`: Die Datei holt das Gateway wie `assets_download` nur mit dem, was der Agent lesen darf, beim eigenen Storage und ohne Dienstschlüssel. Höchstens 1 MB, nichts Verschlüsseltes.

### Konfiguration und Einrichten
Keine eigene Konfiguration, nichts von Hand.

### Prüfen
Tests in `tests/test_board_schaubild_8643.py`. Am Board: eine Datei zweimal setzen, die zweite Antwort nennt nur `unveraendert`. Mit einer fremden privaten Datei kommt `not_granted`, und das Board bleibt, wie es ist.

### Rückweg
Revert über das Release des mcp-server, keine Daten. Schon gelegte Schaubilder bleiben gewöhnliche Objekte. Schon gesetzte Bindungen bleiben ebenfalls, gelöst werden sie je Bild mit `media_unbind`. Zuletzt geprobt am: noch nicht.

### Bekannte Grenzen
Eine Datei des Menschen liest der Agent nur, wenn dieser das Gespräch begonnen hat (wie bei `assets_download`). Schreiben zwei Agenten dasselbe Schaubild im selben Augenblick, gilt je Feld der letzte.

## Kanalwerkzeuge (6689/I5c, Chat-Vertrag 6737 §12)

### Zweck
Agenten lesen und schreiben in den Kanälen, in denen sie Mitglied sind. Die Werkzeuge liegen auf dem Server `content` (`kanal_tools.py`):

- `kanal_liste`, `kanal_lesen`, `faden_lesen`
- `kanal_posten`, `thread_antworten`; `kanal_posten` nimmt `antwort_auf` (#7243): Antwort auf eine Nachricht ohne Faden, braucht content-api ab dem Merge von #7243 (sonst ignoriert sie das Feld)
- `nachricht_loeschen` (#5368): eine eigene Nachricht löschen, nur der Autor (sonst 403 `nur_autor` bzw. 404 der content-api)
- `reaktion_setzen`
- `kanal_suchen`, `erwaehnungen`
- `kanal_stufe`
- `kanal_kontext`, `akte_abschnitt_anlegen` (Projekt 51 Kanal-Akte, Spezifikation 6956 §6, Paket 6957/P3): Stand eines Kanals in einem Aufruf und Abschnitte in seiner Akte anlegen
- `kanal_text_anlegen`, `kanal_texte` (#7265): einen gemeinsamen Text im Kanal anlegen, mit Anfangstext und `antwort_auf`, und die Texte eines Kanals auflisten. Der Anfangstext geht in einem zweiten Aufruf mit demselben Ausweis über `POST /api/v1/posts/{id}/crdt/apply` (append); bestätigt ist er nur mit `applied: true`. Jeder Fehler in diesem Schritt, auch eine verlorene Antwort nach dem Speichern, ergibt `text_stand: unbestaetigt` mit `text_fehler` und dem Hinweis, erst mit `doc_get_structured` nachzusehen und nur bei sicher fehlendem Text mit `expected_version` nachzutragen. `antwort_auf` braucht content-api ab dem Merge von #7265 (sonst ignoriert sie das Feld)
- `kanal_benennen` (#7272): einem Gespräch mit dem Agenten einen Titel geben (`PUT /api/v1/kanaele/{id}/name`), nur der Agent aus dem Kennzeichen und nur, solange kein Mensch den Namen gesetzt hat; braucht content-api ab dem Merge von #7272 (sonst 404 bzw. 405)
- `besprechung_stand` und `hinweis_id` an `kanal_posten` (#8278): Ein Agent, der in einer Besprechung zuhört, liest den Zwischenstand (`GET /api/v1/chat/hinweise/{id}`) und schreibt dazu höchstens eine Nachricht. Braucht content-api ab dem Merge von #8278 und den Schalter `content.mithoeren` (sonst 404)
- `kanal_anhang` (#5428): einen Anhang des Kanals ansehen (Bild wie `media_view`) oder mit `als="link"` einen signierten Link zum Herunterladen holen. Den Link (900 s, Scope `chat:<kanal_id>`) gibt die content-api nur Mitgliedern heraus; `media_view` und `assets_download` gehen für Kanal-Anhänge nicht, weil die Datei an den Kanal gebunden ist

Agenten legen in Stufe A keine Kanäle an und laden niemanden ein, dafür gibt es kein Werkzeug.

### Abhängigkeiten
- content-api der Instanz mit den Chat-Routen unter `/api/v1` (I3a/I3b) und eingeschaltetem `funktion.menschen_chat`. Sonst kommt 404 `menschen_chat_aus`, das reicht das Werkzeug so durch.
- Das JWT des aufrufenden Agenten (`JWTAuthMiddleware`).
- Für `kanal_kontext` und `akte_abschnitt_anlegen`: content-api mit Projekt 51 P1 und P2 (`GET /api/v1/kanaele/{id}/kontext`, `POST /api/v1/kanal-akte/{id}/abschnitte`). Ohne sie antworten beide Werkzeuge mit 404.
- Für `kanal_anhang`: content-api mit `POST /api/v1/kanaele/{id}/anhaenge/links` (I5a) und die storage-api der Instanz unter `STORAGE_API_BASE`. Das Bild holt das Gateway nur beim eigenen Storage und nur über die Signatur, ohne Dienstschlüssel und ohne Metadaten: Kanal-Anhänge sind an den Kanal gebunden, `/storage/objects/{id}` antwortet dem Agenten 404 (#5428, CloudV2 21512). Es fragt ein JPEG mit begrenzter Höhe an (Storage verkleinert nur, nie vergrößert, #5429) und liest die Maße aus dem JPEG-Kopf; ist danach eine Kante größer als `max_px`, folgt ein zweiter Abruf mit proportional begrenzter Breite (Videobilder begrenzt Storage nur über `width`). Bleibt es zu groß, kommt `too_large`, sind die Maße nicht bestimmbar, `image_size_unknown`, jeweils statt eines Bildes. Ob es ein Bild ist, entscheidet der gelieferte Inhaltstyp.

### Konfiguration
`CONTENT_API_BASE` wie für die übrigen Content-Werkzeuge. `CONTENT_API_KEY` wird für die Kanalwerkzeuge **nie** verwendet.

### Einrichten
Nichts von Hand. Die Werkzeuge kommen mit dem Release des mcp-server. Agenten sehen sie nach ihrem nächsten Neuverbinden.

### Prüfen
- `kanal_liste` mit dem Ausweis eines Agenten gibt dessen Kanäle zurück (bzw. 404 `menschen_chat_aus`, wenn Chat auf der Instanz aus ist).
- Ohne Agenten-Ausweis bricht das Werkzeug mit `kanal_requires_caller` ab, und es geht keine Anfrage hinaus.
- `kanal_kontext` mit dem Ausweis eines Mitglieds liefert `kanal`, `nachrichten`, `faeden` und `offen`; als Nichtmitglied kommt 404 `kanal_unbekannt` unverändert zurück.
- `kanal_anhang(kanal_id, storage_id)` mit dem Ausweis eines Mitglieds liefert das Bild; als Nichtmitglied 404 `kanal_unbekannt`, für eine Datei, die in keiner Nachricht des Kanals steht, `anhang_unbekannt`.
- Am Hub listet der Server `content` über den MCP-Weg (`tools/list` mit dem Ausweis eines Agenten) nach dem Release von P3 zwei Werkzeuge mehr als davor (06.12.2026: 83 auf c40b217, 85 auf 1224ac4). `mcp-werkzeuge-zaehlen` zählt dagegen Sitzungen ohne Werkzeuge, nicht Werkzeuge.

### Rückweg
Revert über Cloud-release (Release dev → main), keine Daten. Zuletzt geprobt am 01.12.2026 über Cloud-release (Release #60, main 75989ed9): zurück auf main 15e26aaf (vor #52, #55, #57 und #59), Deploy 08:06:34–08:07:47Z, Gateway neu 08:07:33Z, Health 200 08:08:13Z, `kanal_tools.py` und `aufgaben_tools.py` fehlten; wieder vor auf 75989ed9, Deploy 08:08:56–08:10:33Z, Gateway neu 08:09:50Z, Health 200 08:10:44Z, beide Dateien da, je 0 Fehlerzeilen.

`kanal_kontext` und `akte_abschnitt_anlegen` (6957/P3): Release `1224ac4` mit Probe-Paar am 06.12.2026, von Cloud-worker selbst gefahren:
- vor 12:25:56Z (Lauf 47648866700, Push auf main);
- zurück auf `c40b217` 12:28:11Z (Lauf 47649345884, `workflow_dispatch`): 83 Werkzeuge am Server `content`, beide neuen fehlten;
- wieder vor 12:29:22Z (Lauf 47649450598): 85 Werkzeuge, beide da, als Nichtmitglied je 404 `kanal_unbekannt`.

Je Schritt Health beim ersten Versuch und öffentliche Probe 200.

### Bekannte Grenzen
- Mitgliedschaft und Mandanten-Tor prüft allein die content-api am Ausweis des Agenten: `tenant` im JWT muss gleich `kanal.mandant` sein, sonst 404.
- `kanal_anhang` zeigt keine verschlüsselten Anhänge (sie gehören privaten Konten, #5340) und für Audio, Archive und Dokumente kein Bild (`unsupported_type`); dafür `als="link"`.
- Das Werkzeug prüft vorher nur die festen Werte (`stufe`, `limit`, ein Anker), den Rest die content-api.
- Kennungen werden als ein Pfadsegment kodiert. Punkt-Segmente weist `_fetch_json` vor dem Senden ab.
- `akte_abschnitt_anlegen` nimmt den Pfad aus dem Code der content-api (`/kanal-akte/{id}/abschnitte`), nicht den aus dem Spezifikationstext (`/kanaele/{id}/akte/abschnitte`). Es gilt der Chat-Vertrag 6737 §16: Abschnitte schreibt nur der Hauptprozess der content-api. Ändert die content-api den Pfad, muss das Werkzeug mit.
- `als_gelesen` von `kanal_kontext` ist am Dienst Vorgabe true: Der Lesestand rückt vor. Wer nur schauen will, setzt false.
- Woher die Kennungen für `beteiligte` kommen, steht in der Beschreibung (Feld `autor` einer Nachricht). Ein eigenes Werkzeug für die Mitgliederliste gibt es nicht.

## Aufgabenwerkzeuge und Stufe B (Projekt 43, I7, Vertrag 6736 §11)

### Zweck
Agenten ändern Stand, Warten und Übergabe ihrer Pakete und Aufgaben in der Aufgabenverwaltung der project-api (Tabelle `aufgabe`). Den Content-Abschnitt ändern sie dafür nicht mehr selbst, er ist nur der Spiegel, den die project-api schreibt. Die Werkzeuge liegen auf dem Server `projekt` (`aufgaben_tools.py`, angemeldet aus `projekt_tools.py`):

- `paket_status(post_id, section_id, status?, wartet_auf?, wartet_was?, wartet_kurz?, wartet_gruppe?, zustaendig?, notiz?)`. Es liest die Aufgabe zum Abschnitt aus dem Weckruf mit `GET /api/v1/aufgaben/abschnitt/{post}/{section}` und ändert sie mit `PATCH /api/v1/aufgaben/{id}` samt `version`.
  - `wartet_gruppe` (#4609, Vertrag §11, project-api #4540): gleiche Bitte an denselben Menschen in mehreren Projekten, etwa `issue:<id>`. Das Werkzeug reicht den Wert unverändert durch. Format und Zustand (`status = wartet`, `wartet_auf = user:…`) prüft nur die project-api, ihr 422 `feld_ungueltig` kommt unverändert zurück.
- `aufgabe_anlegen`, `aufgabe_aendern` (mit `leeren` für Felder, die leer werden sollen), `aufgabe_lesen`, `aufgaben_meine` (`GET /api/v1/aufgaben/meine`). `meine_aufgaben` bleibt die Paketliste aus `/projekt/meine-aufgaben`.
- `wiederholung` bei `aufgabe_anlegen` und `aufgabe_aendern` (#6427) gilt für Einzelaufgaben mit `faellig`.
  Mit `monatlich` entsteht beim Abschluss die nächste Aufgabe zum Monatsende des Folgemonats.
  Ein leerer Text (`""`) beendet die Reihe beim Ändern. Ohne Angabe bleibt der Rumpf wie bisher.
  Zuerst die project-api mit #6426 ausrollen. Ältere Stände lehnen das neue Feld mit 422 ab.

`status` steht in den Wörtern des Vertrags (`offen`, `in_arbeit`, `wartet`, `erledigt`, `verworfen`). Die Content-Wörter (`open`, `in_progress`, `blocked`, `resolved`, `declined`) übersetzt das Werkzeug nach Vertrag §3.

**Stufe B** (`aufgaben_uebergang.py`): `sections_patch` arbeitet unverändert. Betrifft der Aufruf `status`, `wartet_*` oder `assignee` eines `task`-Abschnitts der project-api, trägt die Antwort `hinweis` (bitte `paket_status`), und es entsteht eine Warnzeile:

```text
stufe_b_sections_patch agent=<Name> post=<post_id> section=<section_id> felder=status,assignee
```

Als Abschnitt der project-api zählt ein Abschnitt mit dem Attribut `aufgabe_id` (Menschenaufgabe) oder `planschluessel` (Paket). Andere `task`-Abschnitte bleiben still.

### Abhängigkeiten
- project-api der Instanz mit den Routen unter `/api/v1/aufgaben` (I4b/I4d). Fehlen sie, kommt deren 404 unverändert zurück.
- Das JWT des aufrufenden Agenten. Ohne Ausweis bricht der Aufruf mit `projekt_requires_caller` ab, ohne Anfrage.

### Konfiguration
`PROJEKT_API_BASE` wie für die übrigen Projektwerkzeuge (am Kern `https://project.arkturian.com/agenten`). Kein neuer Wert.

### Einrichten
Nichts von Hand. Die Werkzeuge kommen mit dem Release des mcp-server, Agenten sehen sie nach ihrem nächsten Neuverbinden.

### Prüfen
- `tests/test_aufgaben_tools_i7.py`:
  - Wege und Rümpfe;
  - monatliche Wiederholung setzen, weglassen und mit leerem Text über das Gateway beenden (#6427);
  - die Übersetzung der Statuswörter;
  - bei 409 `veraltet` einmal nachladen, ein zweites 409 geht durch;
  - 403 und 404 gehen ohne Wiederholung durch;
  - der echte Weg im Gateway `projekt_mcp` → `call_projekt_api` → `_fetch_json`: Das JWT geht unverändert durch, Content bekommt keinen Aufruf;
  - `wartet_gruppe` im PATCH-Rumpf, auch am echten Weg im Gateway, und ein 422 der project-api ohne Wiederholung (#4609).
- `tests/test_sections_patch_stufe_b_i7.py`: Hinweis und Warnzeile nur bei Aufgaben-Abschnitten und Feldern der project-api.
- Am Kern: `journalctl -u mcp-server | grep stufe_b_sections_patch` zählt die Aufrufe über den alten Weg (Messwert für I12/I12a).

### Rückweg
Revert über Cloud-release (Release dev → main). Keine Daten, keine Wanderung. Danach fehlen die fünf Werkzeuge, und `sections_patch` gibt keinen Hinweis mehr. Zuletzt geprobt am 01.12.2026 über Cloud-release (Release #60, main 75989ed9): zurück auf main 15e26aaf (vor #52, #55, #57 und #59), Deploy 08:06:34–08:07:47Z, Gateway neu 08:07:33Z, Health 200 08:08:13Z, `kanal_tools.py` und `aufgaben_tools.py` fehlten; wieder vor auf 75989ed9, Deploy 08:08:56–08:10:33Z, Gateway neu 08:09:50Z, Health 200 08:10:44Z, beide Dateien da, je 0 Fehlerzeilen. Live-Probe danach (08:17Z): `paket_status` an 6725/I7 mit eigenem Agentenausweis ergab Version 4, der Spiegel in Content war sofort nachgezogen; an einem fremden Paket kam 403 `nicht_zustaendig` unverändert durch.

### Bekannte Grenzen
- Rechte prüft allein die project-api am Ausweis des Agenten (`nicht_zustaendig`, `zuweisung_verboten`, `falscher_mandant`, `privater_mandant`). Das Werkzeug reicht ihre Fehler durch.
- Löschen gibt es für Agenten nicht (403 `nur_menschen`), deshalb gibt es auch kein Werkzeug dafür.
- journald verwirft beim Start des Gateways viele Zeilen (siehe Mandanten-Schranke). Ein `grep -c` auf die Marke über einen Zeitraum ist nur eine Untergrenze.
- Die Warnzeile erkennt Aufgaben-Abschnitte an ihren Attributen in der Antwort der content-api. Ein Abschnitt, dem die project-api diese Attribute nicht gesetzt hat, wird nicht gezählt.

## Öffentlicher Weg einer Instanz: keine anonymen Ausnahmen (#5096)

### Zweck
Entfernte Knoten einer Instanz (etwa ein Laptop im LAN der Kundin) erreichen das Gateway über das Portal unter `/svc/mcp/` (cloud-api #5096, nginx). Am Ort lässt das Gateway einiges ohne Anmeldung zu (#2893): `PUBLIC_PATHS` (`/`, `/health`, `/.well-known/mcp.json`), GET auf `/.well-known/*` und den Handshake (`initialize`, `notifications/initialized`, `ping`). Von außen verriet das die Namen der Server, `serverInfo` und die Instructions der Instanz (Befund Cloud-Operator und P3-Cloud, 04.12.2026). nginx sperrt dort Anfragen ohne Bearer sowie `/` und `/health`. Ein erfundenes `Bearer x` kam aber am Handshake vorbei.

### Regel
- nginx setzt auf dem öffentlichen Weg fest `X-AgentOS-Weg: oeffentlich`. Ein Wert des Clients wird überschrieben.
- Mit diesem Kopf (jeder Wert) gelten weder `PUBLIC_PATHS` noch das GET-Präfix `/.well-known/` noch `OHNE_ANMELDUNG`. Jede Anfrage außer `OPTIONS` braucht ein gültiges JWT mit Recht am Server: ohne Token 403 (GET 405), mit ungültigem 401, bei nicht prüfbaren Schlüsseln 503. Das gilt auch bei `AUTH_REQUIRE_JWT=false`.
- Ohne den Kopf bleibt alles wie bisher: `require_health`, `mcp_katalog` und die Agenten am Ort gehen direkt auf `127.0.0.1:8080`.
- Der Kopf macht nur strenger. Wer ihn selbst setzt, verliert nur die anonymen Wege.

### Konfiguration
Keine. Der Kopf kommt aus dem nginx-Block der cloud-api (`svc_weiterleitung.py`, `MCP_KOPF`).

### Prüfen
- `tests/test_oeffentlicher_weg_5096.py`.
- Von außen: `POST /svc/mcp/<server>/` mit `initialize` und `Authorization: Bearer x` gibt 401, ohne Token 403.

### Rückweg
Revert. Dann gilt nur noch die Sperre in nginx: Ohne Bearer, für `/` und für `/health` bleibt es zu, nur der Handshake mit erfundenem Token wäre wieder offen. Zuletzt geprobt: noch nicht (mit dem Probe-Paar des Tages).

### Bekannte Grenzen
- Mit gültigem Token laufen `/health` und `/.well-known/…` über den öffentlichen Weg durch die normale Rechteprüfung (erster Pfadteil als Server), also meist 403. nginx lässt beide ohnehin nicht durch.
- Ein Gateway ohne diese Fassung übergeht den Kopf. Dann ist nur der Handshake mit erfundenem Token offen.

## Rollout ohne Abriss: kein GET-Strom, Stopp mit Frist (#4646)

### Zweck
Jeder Rollout startet den Gateway mit `systemctl restart mcp-server` neu (`deploy.yml`). Bis #4646 hielt jeder Client je Server einen GET-Strom offen, am Hub etwa 2000 Verbindungen (01.12.2026). Im zustandslosen Modus trägt dieser Strom nie eine Nachricht: mcp 1.21 legt je GET einen eigenen Transport an, den kein anderer Aufruf erreicht. Beim Neustart brachen alle Ströme zugleich ab, alle Clients bauten sie gleichzeitig neu auf (1132 GET in 2 min nach 16:02Z), und jeder Neuaufbau rief den headersHelper (cloud-api #4645). Der Stopp brauchte über 10 s und endete mit SIGKILL: 1657 abgebrochene Aufgaben, danach ein Sitzungsverwalter nach dem anderen.

### Regeln
- **Zustandslose Server bieten keinen GET-Strom.** `server.FastMCP` legt um die App jedes Servers mit `stateless_http=True` die Hülle `strom_sperre.OhneGetStrom`. GET bekommt sofort 405 mit `Allow: POST, DELETE`. Nach der MCP-Spezifikation heißt das „kein Strom“, der Client arbeitet ohne weiter: Claude Code (TS-SDK) und rmcp (`ServerDoesNotSupportSse`) übergehen es. So antworten schon die Durchreiche über ihrer Stromgrenze (#4180) und das Auth-Tor bei einem GET ohne Token. POST und DELETE gehen unverändert durch.
- Die Durchreiche (`passthrough.py`) bleibt, wie sie ist. Ihre Ziele können Sitzungen führen und brauchen ihren Strom.
- **Stopp mit Frist.** `shutdown()` schließt die Sitzungsverwalter nacheinander in der Lifespan-Aufgabe. Anders geht es nicht: Jeder Verwalter ist eine anyio-Taskgruppe, die in der Aufgabe geschlossen werden muss, die sie geöffnet hat. Zusammen dauert das höchstens `BEENDEN_FRIST_S = 5` s (dienstlokal). Was dann noch offen ist, steht in einer WARNING „MCP-Sitzungen nach … nicht geschlossen“. Die Frist passt in `TimeoutStopSec=10` nach `--timeout-graceful-shutdown 3`.
- Die Socket-Aktivierung (`mcp-server.socket` hält 127.0.0.1:8004 über den Neustart) bleibt, auch mit den Releases aus #5382: Neu gestartet wird nur `mcp-server.service`.

### Prüfen
- `tests/test_ohne_get_strom_4646.py`: Die GET-Fälle laufen am echten App-Pfad, einmal mit einem eigenen zustandslosen Server, einmal durch `server.app` samt JWT-Tor und echtem Start für `cloud`. Ergebnis 405 mit `Allow`, am alten Stand 200 `text/event-stream`. POST (`initialize`, `tools/list`) geht unverändert. Alle eingehängten FastMCP-Server tragen die Hülle. Der Stopp schließt in umgekehrter Reihenfolge in derselben Aufgabe und hängt nie über die Frist.
- Am Hub nach dem Ausrollen, nur lesend:
  - `ss -tn state established '( sport = :8004 )' | wc -l` liegt weit unter den 2009 vom 01.12.
  - Im Journal folgt auf einen Stopp kein „Cancel N running task(s)“ mit vierstelligem N und kein `stop-sigterm timed out`.
  - In den 2 min nach einem Neustart kommen kaum GET 200.

### Rückweg
Revert über Cloud-release (Release dev → main, Deploy). Keine Daten. Danach öffnen die Clients wieder GET-Ströme, und ein Stopp kann wieder in den SIGKILL laufen.

Zuletzt geprobt am 03.12.2026 mit dem Release main 6467d08 (#4646, Kommentar 17614 und Fertigmeldung):
- **Vor** 06:20:54Z, Health 200 06:21:12Z. Der Stopp des alten Prozesses lief ein letztes Mal in `Cancel 1990 running task(s)` und SIGKILL (06:21:04Z). `ss :8004` 1990 → 0. In den 2 min danach 1990 `GET 200` (alte Ströme, beim Ende protokolliert) und 1955 `GET 405` (Wiederaufbau gegen #74), kein Go-Client mit GET.
- **Zurück** auf main 80859f9 (Release 1, ohne `strom_sperre.py`) 06:24:26Z: Stopp 0,16 s, kein Cancel, kein SIGKILL. Health 200 06:24:31Z.
- **Wieder vor** auf 6467d08 06:25:43Z: Stopp 0,16 s, Health 200 06:25:48Z, `strom_sperre.py` da, `ss :8004` 0.
- Diese Proben liefen noch über einen Deploy-Auftrag auf einen Zweig. Seit #5382 schaltet der Rückweg das vorige Release um, main bleibt auch dabei stehen.

Client-Test mit echten Clients gegen einen lokalen Gateway (02./03.12.2026, #4646 Kommentare 17033 und 17614): Claude Code 2.1.334, agy 1.5.21 und Codex 0.173.0. Im Fall #74 → #74 bricht keiner. Im Übergang alt → #74 schließt agy die Verbindung einmal (`standalone SSE stream: Method Not Allowed`) und baut sie beim nächsten Aufruf neu auf. Codex öffnet bei zustandslosen Servern gar keinen GET-Strom.

### Bekannte Grenzen
- POSTs, die beim Stopp gerade laufen, brechen nach `--timeout-graceful-shutdown 3` weiter ab. Der Client meldet dann „Connection reset“ und verbindet neu. Das sind wenige statt aller.
- Hängt ein Sitzungsverwalter länger als die Frist, bleiben die folgenden ungeschlossen. Der Prozess endet trotzdem, systemd muss nicht töten.
- Das Verhalten der Clients ist an den Quellen gelesen: typescript-sdk main (`packages/client/src/client/streamableHttp.ts`: „405 … expected case that should not trigger an error“) und rust-sdk main (`get_stream`: 405 wird `ServerDoesNotSupportSse`, der Client arbeitet weiter). Cloud-Security hat zusätzlich die auf arkserver installierten Programme geprüft: Claude Code 2.1.333 und die Codex CLI (`ServerDoesNotSupportSse`) nehmen 405 auf GET regulär als „kein Strom“ (#4646, Freigabe ffd52c53). Über die Durchreiche (#4180) und das Auth-Tor bekommen Clients 405 ohnehin schon seit Wochen.
- Bricht der Antwortstrom eines POST beim Neustart ab, versucht ein Client das Fortsetzen per GET. Das gibt jetzt 405, und die Anfrage endet sofort. Fortsetzen ging im zustandslosen Modus ohnehin nie, es gibt keinen Ereignisspeicher. Vorher öffnete das GET einen leeren Strom, und der Aufruf wartete.

## Belege für gemini_text (#4582, Teil von #4580)

### Zweck
`gemini_text` nimmt optional `storage_ids` (höchstens 10). Das sind Bilder oder PDFs aus dem Storage, auch private, die das Modell lesen soll, etwa Kassenbons und Rechnungen der P3-Buchhaltung. Vertrag v1 steht im Kommentar an #4580 (AiApi).

### Regeln
- Signiert wird in einem Aufruf von `POST /api/agents/self/media-urls` mit der Identität des aufrufenden Agenten (Post 5782, wie `transcribe_audio`). Ohne Agent kommt `requires_agent`.
- Ist eine ID nicht an den Agenten gebunden, kommt `{"error": "<code>", "ids": [...]}` zurück, und die api-ai wird nicht aufgerufen.
- Die signierten Adressen gehen nur im JSON-Rumpf als `image_paths` an `/ai/gemini`. Spiegelt die api-ai sie doch, ersetzt das Werkzeug sie im Ergebnis durch `[signiert]`.
- Lokale Pfade nimmt das Werkzeug nicht an: Ein Pfad meint den Gateway-Rechner und hätte keine Bindung an den Aufrufer.
- PDF-Seiten, Seitengrenze und das Laden der Adressen macht die api-ai (AiApi, #4580). Ohne `storage_ids` ist der Aufruf unverändert.

### Prüfen
- `tests/test_gemini_belege_4582.py`.
- Am Ziel: `gemini_text` mit einer fremden `storage_id` ergibt `not_granted`, ohne Aufruf der api-ai.

### Rückweg
Revert über Cloud-release (Release dev → main), keine Daten. Danach kennt `gemini_text` `storage_ids` nicht mehr. Zuletzt geprobt am 01.12.2026 über Cloud-release (Release PR #65, main 3c5953a3): zurück auf 75989ed9, Deploy 11:35:32–11:36:46Z, Gateway neu 11:36:33Z, Health 200 11:37:03Z, `_signiere_mehrere_fuer_aufrufer` 0; wieder vor auf 3c5953a3, Deploy 11:37:20–11:38:54Z, Gateway neu 11:38:15Z, Health 200 11:38:58Z, Merkmal 2. Live-Probe 11:40Z: `gemini_text` mit nicht gebundener `storage_id` ergab `{"error": "not_found", "ids": [...]}` ohne Modellaufruf.

### Bekannte Grenzen
- Ob die api-ai einer Instanz PDFs und Storage-Adressen schon selbst lädt, hängt an ihrem Stand (#4580). Ältere api-ai bekommt die Adressen nur als `image_paths` und lehnt private Dateien ohne Signatur ab.
- agy braucht auf der Instanz eine Anmeldung (P3: #4166).

## Projekt aus einer Gruppe anlegen (#4865)

`vorgabe_anlegen` (Server `projekt`, `projekt_tools.py`) nimmt zusätzlich `gruppe` (Beitrag der Gruppe im Portal) und `abschnitt` (die Zeilen „Gruppe:“ und „Abschnitt:“ der Projektzeile). Sie gehen als `gruppe: {post_id, abschnitt}` an die project-api.

- Die project-api antwortet nach dem Anlegen im Abschnitt der Gruppe mit dem Canvas-Link. Ohne Abschnitt antwortet sie in der jüngsten offenen Frage und merkt sich die Gruppe als Herkunft.
- Ob die Antwort ankam, steht in `gruppe_rueckmeldung`.
- `abschnitt` ohne `gruppe` ergibt den Fehler `abschnitt_ohne_gruppe` ohne Anfrage.
- **Abhängigkeit:** project-api ab 642e279 (Project Manager). Ein älterer Stand ignoriert das Feld, das Projekt wird trotzdem angelegt.
- **Prüfen:** `tests/test_projekt_tools.py` (Fälle zu `gruppe`).
- **Rückweg:** Revert und Release, keine Daten. Zuletzt geprobt am 03.12.2026 mit dem Release main 6612d53: vor 07:42:28Z, zurück auf 6467d08 07:43:49Z, wieder vor 07:45:05Z, Health je 200, Merkmal `abschnitt_ohne_gruppe` in `projekt_tools.py` 1/0/1.

## Aufträge aus einem Kanal (#7542)

Ein Agent im Kanal schlägt mit `vorgabe_anlegen` einen Auftrag vor, AgentOS Team zeigt ihn unter der Nachricht.

- `kanal` und `nachricht` gehen als `herkunft: {kanal_id, nachricht_id}` an `POST /vorgaben`. Fehlt eines von beiden, kommt `herkunft_unvollstaendig` ohne Anfrage. Ob der Agent die Nachricht lesen darf, prüft die project-api mit seinem Token.
- `frist` (ISO-Zeit mit Zone) und `vorgang_id` (Wiederholungsschutz) gehen unverändert durch.
- `vorgaben_liste(kanal=…)` nutzt `GET /vorgaben?kanal=`, `abnahme_zuruecknehmen` nutzt `POST /vorgaben/{id}/abnahme/zuruecknehmen` (nur Freigeber oder Verwalter des Space, das prüft die project-api).
- **Abhängigkeit:** project-api mit Migration `0011_team`. Ein älterer Stand ignoriert `herkunft`, `frist` und `vorgang_id` still, deshalb kommt dieses Release erst nach der project-api.
- **Prüfen:** `tests/test_projekt_tools_7542.py`.

## Canvas-Handlungen als Werkzeuge (#7530)

Alex, 18.12.2026: „Gibt es für die Projekt api auch alles als mcp?“ Seit dem 23.11. gilt: Was ein Mensch im Canvas tut, kann sein Agent über den Server `projekt` genauso. Der Abgleich vom 18.12. (project-api main 3a40826) fand Handlungen ohne Werkzeug. Diese Werkzeuge ziehen sie nach. Jedes reicht nur an eine bestehende Route durch. Die Rechte prüft weiter die project-api (`freigeber`, `leser`, Anmeldung).

| Werkzeug | Route der project-api |
|---|---|
| `idee_starten` | `POST /vorgaben/{id}/starten` |
| `idee_aendern` | `PUT /vorgaben/{id}/text`, mit `verbessern` `POST /vorgaben/{id}/schaerfen` |
| `karte_verschieben` | `PUT /vorgaben/{id}/space` |
| `space_anlegen` | `POST /spaces` |
| `space_mitglieder` | `GET` bzw. `PUT /spaces/{id}/mitglieder` |
| `problem_melden` | `POST /vorgaben/{id}/problem` |
| `analyse_hinweis` | `POST /vorgaben/{id}/analyse/hinweis` |
| `plan_anmerken` | `POST`, `GET` bzw. `DELETE /vorgaben/{id}/anmerkungen` (aktuelle Fassung) |
| `plan_fassungen` | `GET /vorgaben/{id}/plaene[/{version}]` |
| `projekt_bericht` | `GET /projekt/projekte/{post}/bericht` (die Kurzfassung zum Absegnen liest nur der Freigeber selbst, #4464) |
| `paket_verlauf` mit `zeitleiste` | `GET /projekt/aufgaben/{post}/{section}/zeitleiste` |
| `agent_fragen`, `agent_fragen_lesen` | `POST`/`GET /projekt/fragen`, `GET /projekt/fragen/{post}/{section}` |
| `board_freigaben` | `GET /projekt/projekte/{post}/board-freigaben`, mit `entziehen` `POST …/entziehen` |
| `projekt_wecken` | `POST /projekt/projekte/{post}/abgleich` |
| `projekt_kennzahlen` | `GET /projekt/eigenstaendigkeit`, `/projekt/arbeitsfenster`, `/auswertung/befund` |
| `aufgaben_liste` | `GET /aufgaben` mit Filtern und Cursor `weiter` |
| `aufgabe_anhaenge` | `GET`/`POST /aufgaben/{id}/anhaenge`, `DELETE …/{storage_id}` |

- **Bewusst ohne Werkzeug:** Technik des Canvas (Ereignisse, Verweise, Diktat, Hochladen, Leselinks, Lagen, Linien, Live-Board), Dienstwege (Kartenantworten der cloud-api, Ablage von FileSync, `aufgaben/dienst/offen`) und das Löschen von Aufgaben, das Menschen vorbehalten ist.
- **Noch offen, je mit eigenem Issue:** „Wartet auf mich“ antwortet Agenten mit 403 `nur_menschen`. Space umbenennen und archivieren (`PATCH /spaces/{id}`) prüft nur die Anmeldung. Beides ändert erst die project-api.
- **Prüfen:** `tests/test_projekt_tools_7530.py` prüft Methode, Pfad und Rumpf je Werkzeug. Die Namenslisten stehen in `tests/test_projekt_tools.py` und `tests/test_aufgaben_tools_i7.py`.
- **Rückweg:** Revert des Commits und Release, keine Daten.

## Agenten privater Konten: Uploads nur verschlüsselt, LLM-TIME aus (Projekt 39, I10, #4685)

Zweck: Was ein Agent eines privaten Kontos über das Gateway in den Storage gibt, landet verschlüsselt oder wird abgelehnt. Die LLM-TIME-Werkzeuge sind für ihn aus.

- **Wer privat ist** (`privat_agent.py`): Der Aufrufer ist privat, wenn sein geprüftes JWT `privat: true` trägt (Claim aus 6701/I3, beim Ausstellen gesetzt). Bei Agenten zählt außerdem live `GET /api/v1/auth/rbac/agents/{name}` mit dem JWT des Aufrufers (Feld `privat`), zwischengespeichert 60 s. Fällt die Abfrage aus: Ein gelernter Stand „privat“ gilt unbefristet (abschalten geht nur an der auth-api selbst), „nicht privat“ bis 900 s, danach ist der Status ungeklärt (WARN-Zeile `privat-agent: … nicht abfragbar`). Ungeklärt heißt für die Storage-Werkzeuge: der Claim, denn die storage-api prüft selbst (N1, Inhaber aus den Scopes). Für LLM-TIME, hinter dem niemand prüft: Ablehnung `privat_status_unbekannt`. Eine auth-api vor 6701/I3 (Zeile ohne `privat`) heißt „nicht privat“.
- **`assets_upload`, `assets_upload_file`, `assets_upload_ticket`** (auch `TICKET`): Für private Aufrufer gilt `encrypted=true`, gleich was sie angeben. Dann laufen die Wege für Verschlüsseltes aus #3234: Bestätigung `encrypted: true`, Anmeldung bei cloud-api, Hinweis. Eine angegebene Frist (`ttl_hours`) geht mit (#7063); die storage-api löscht abgelaufenes Chiffrat mit `cleanup_expired`. Rückweg: Revert des Merges, danach wird die Frist wieder still verworfen.
- **Abgelehnt mit `privat_konto_unverschluesselt`**, Verweis auf `assets_upload_ticket`: `CHUNK:`, `assets_upload_chunked` und `assets_fetch`. Außerdem jedes andere Werkzeug, das über `call_storage_upload` unverschlüsselt hochlädt, etwa der Event-Export.
- **`assets_register_reference`** (Projekt 67, N5): Das Gateway gibt den Aufruf eines privaten Agenten mit dessen Scope (`grant_scope`) an die storage-api weiter, sie allein entscheidet. Erlaubt ist dort nur ein Video aus dem Bereich „Webseiten-Medien“ desselben Mandanten, mit `ai_mode=none` und `private=true` (Freigabe Alex, Runde 2456). Alles andere beantwortet sie mit 422 `privat_konto_unverschluesselt`, der Code kommt beim Agenten an. Ein privater Aufrufer ohne eigenen Scope bleibt am Gateway gesperrt, denn ohne Scope erkennt die storage-api den Inhaber nicht. Eine storage-api ohne die Ausnahme lehnt weiter jede Referenz ab.
- **LLM-TIME:** `call_llmtime_api` lehnt private Aufrufer ab (`privat_konto: …`), bevor eine Anfrage hinausgeht. Das gilt für alle llmtime-Werkzeuge.

Konfiguration: keine neue. Es gelten `AUTH_API_JWKS_URL` bzw. `MCP_JWT_BASE_URL` (Basis der auth-api) wie bei den Live-Rechten (#3987).

Prüfen: `tests/test_privat_agent_6701_i10.py`
- die drei Werkzeuge mit `encrypted=False` → `encrypted=true` (auch über `TICKET`);
- die drei Ablehnungen ohne jede Anfrage an den Storage;
- Referenz: mit Scope an die storage-api, ohne Scope gesperrt, deren 422 im Wortlaut;
- der Rückfall in `call_storage_upload`;
- `items_list` abgelehnt ohne Anfrage an LLM-TIME;
- ein offener Agent bleibt unverändert;
- Claim ohne Abfrage;
- Ausfall der auth-api: „privat“ hält unbefristet, „nicht privat“ bis 900 s, danach ungeklärt; LLM-TIME lehnt dann ab, Storage-Wege nicht; Aufräumen behält die privaten Einträge; auth-api ohne Feld heißt nicht privat.

Rückweg: Revert und Release über Cloud-release. Keine Daten. Danach verschlüsselt nur noch die storage-api (N1), und die llmtime-Werkzeuge gehen wieder. Zuletzt geprobt am 03.12.2026 mit dem mcp-server-Release main 6467d08 (#4646). Vor 06:20:54Z, Health 200 06:21:12Z. Zurück auf main 80859f9 (Baum ohne `privat_agent.py`) 06:24:26Z, Health 200 06:24:31Z. Wieder vor 06:25:43Z, Health 200 06:25:48Z.

Grenzen:
- Werkzeuge anderer Server, die selbst in den Storage schreiben (Comm, project-api), deckt N1 ab, nicht dieses Gateway.
- Ein Mensch mit privatem Konto zählt hier nur über seinen Claim, eine Live-Abfrage gibt es nur für Agenten.

## Google-Drive-Werkzeuge (#5803)

Agenten lesen die Google-Ablage (Google Drive) eines Menschen über dessen Google-Quelle in comm-api
(`/api/v1/drive/<quelle>`). Die Werkzeuge liegen auf dem Server `comm` (`google_drive_tools.py`). Sie heißen `google_drive_*`, damit
sie nicht mit dem Server `drive` (AgentOS Drive) verwechselt werden:

- `google_drive_liste(source, ordner|ordner_id, seite, anzahl)`
- `google_drive_datei(source, datei_id, format)`: kurzer Text direkt, sonst `storage_id` (privat, an den Agenten gebunden)
- `google_drive_freigabe_anfordern(source)`: comm schickt den Einmal-Link an das Postfach der Quelle, nie in die Antwort

Abhängigkeiten: comm-api mit #5803. Ältere Stände antworten 404. Konfiguration: keine eigene. Transport
`call_comm_api_als_aufrufer`, ohne JWT keine Anfrage. Rechte prüft comm-api: Schalter `drive_lesen` an der Quelle und Zugriff
auf die Quelle wie beim Mail-Lesen. Prüfen: `tests/test_google_drive_tools_5803.py`. Rückweg: `git revert` und Release.

## Mails ohne Entwurfskarte (#8322)

`mail_ohne_karte` und `mail_ohne_karte_regel` auf dem Server `comm` (`selbstversand_tools.py`) rufen
`/api/v1/selbstversand/<quelle>` von comm-api auf. Regel, Mengen, Sperrliste und Halt prüft comm-api; ohne Regel am
Postfach antwortet es 403 `kein_selbstversand`. Abhängigkeit: comm-api mit #8322, ältere Stände antworten 404.
Konfiguration: keine eigene. Transport `call_comm_api_als_aufrufer`, ohne JWT keine Anfrage. Prüfen:
`tests/test_selbstversand_tools_8322.py`. Rückweg: `git revert` und Release.

## Postfach-Werkzeuge (#4573, Projekt 38)

Agenten richten Postfächer über den bestehenden Schreibweg von comm-api ein (`/api/v1/postfaecher`). Die Werkzeuge liegen auf dem Server `comm` (`postfach_tools.py`):

- `postfach_liste`, `postfach_erkennen`, `postfach_verlauf`
- `postfach_anlegen`, `postfach_aendern`
- `postfach_pruefen` (nur der gespeicherte Zugang), `postfach_verbinden` (Einmal-Link für Google oder Microsoft, den der Agent dem Menschen gibt)
- `postfach_signatur` (#5770): Signatur eines Postfachs lesen (GET), setzen (PUT `{text, html}`) oder entfernen (DELETE) über
  `/api/v1/postfaecher/<kennung>/signatur`. Rechte prüft comm-api: nur Besitzer bzw. sein Agent in einem vom Besitzer
  begonnenen Zug. Braucht comm-api mit #5770 (PR #148), ältere Stände antworten 404. Rückweg: `git revert` und Release.
- `postfach_leser` (#7080): Leseliste eines Postfachs über `/api/v1/postfaecher/<kennung>/leser`.
  `aktion="beantragen"` (POST ohne Rumpf, auch nicht `{}`; comm-api antwortet sonst 422 `rumpf_nicht_erlaubt`)
  beantragt für den Aufrufer selbst, die Karte geht an den Besitzer, erst sein Ja öffnet. `aktion="liste"` (GET, nur
  Besitzer und Betreiber), `aktion="austragen"` (DELETE, `agent` ist Pflicht). Nur Lesen, nie Senden. Braucht comm-api
  ab 2aec70a und einen Agentenausweis mit `agent_id` (auth-api ab 62e142a), sonst 409 `agent_id_fehlt`. Prüfen:
  `tests/test_postfach_leser_rumpf_7080.py` (echter Weg bis httpx). Rückweg: `git revert` und Release.

Abhängigkeiten: comm-api ab 98a6236 (Grenzen aus der Sicherheitsprüfung, #4573 Kommentar 16361). Ältere Stände vor ce5d56c antworten auf jeden Aufruf eines Agenten mit 403 `kein_einrichter`.

Konfiguration: keine eigene. Transport `call_comm_api_als_aufrufer` reicht nur das JWT des Aufrufers weiter. Ohne JWT geht keine Anfrage hinaus (`caller_identity_required`), `COMM_API_KEY` wird nie genommen.

Rechte prüft comm-api: `comm:quellen:einrichten` wörtlich im JWT, nur im eigenen Mandanten, über AuthAPI.

Dienstkonto und Freigaben (#4796): `postfach_anlegen` nimmt zusätzlich `dienstkonto`, `alias`, `senden` und `gesendet_ordner`, `postfach_aendern` `alias`, `senden` und `gesendet_ordner`; nur gesetzt weitergereicht. Regeln und Fehlercodes liegen bei comm-api ab dem Stand mit #4796 (vorher 422 `feld_unbekannt`). Rückweg: Revert und Release, keine Daten.

Zugriff per Karte (#5594): `postfach_anlegen` und `postfach_aendern` nehmen `zugriff` (`besitzer_agenten` oder `""`) und reichen es nur gesetzt an comm-api weiter. Ein Agent setzt es dort nicht selbst: comm schickt dem Besitzer eine Karte (`zugriff_antrag`), erst sein Ja wirkt; zurücknehmen darf der Agent direkt. Wirkung ab comm-api bbdecef. Rückweg: Revert und Release, keine Daten.

Interne Mailserver (#4785): `postfach_anlegen` und `postfach_aendern` nehmen `intern` (bool) und reichen es nur gesetzt an comm-api weiter. Wirkung und Recht (`comm:quellen:intern`, sonst 403 `kein_intern_recht`) liegen bei comm-api ab dem Stand mit #4785; ein älterer Stand antwortet mit 422 `feld_unbekannt`. Rückweg: Revert und Release, keine Daten.

Rückweg von #4785 und #4796 zuletzt geprobt am 03.12.2026 mit dem mcp-server-Release main 6467d08 (#4646). Vor 06:20:54Z, Health 200 06:21:12Z. Zurück auf main 80859f9 06:24:26Z, Health 200 06:24:31Z; dort fehlen `intern` und `gesendet_ordner` (`git grep` im Baum: 0). Wieder vor 06:25:43Z, Health 200 06:25:48Z. Die Gegenprobe vor dem Release: `postfach_tools.py` aus 6214f2c, 406065c bzw. f03a147 gibt 2, 1 bzw. 1 rote Tests, am Release 8 grün.

Ein Kennwort nimmt kein Werkzeug an. Der Mensch tippt es auf der Karte `geheimnis_anfordern(art="generisch", ziel="comm:imap:<kennung>")` ein. Trennen bleibt dem Menschen: Ein Werkzeug dafür gibt es nicht, und comm-api antwortet einem Agenten mit 403 `trennen_nur_mensch`.

Karte neu zustellen (#5602): Gibt es für dasselbe Ziel und denselben Menschen schon eine offene Anfrage, kommt sie mit `bestehend: true` zurück, ohne zweite Karte. Findet der Mensch die Karte nicht mehr, ruft der Agent `geheimnis_anfordern(..., neu_zustellen=true)` auf. Dann geht eine neue Karte zur selben Anfrage hinaus (`neu_zugestellt: true`), und die alte wird geschlossen. Das Werkzeug reicht den Parameter nur gesetzt weiter. Wirkung ab cloud-api PR #231, ein älterer Stand übergeht ihn (200, keine neue Karte). Rückweg: Revert und Release, keine Daten.

Prüfen: `tests/test_postfach_tools_4573.py` (Pfade, Körper, kein Kennwortfeld, Transport ohne Ausweis). Live: `postfach_liste` mit dem Ausweis eines Agenten ohne Recht ergibt 403 `kein_einrichter`.

Rückweg: Revert und Release. Keine Daten. Danach fehlen die sieben Werkzeuge. Zuletzt geprobt am 01.12.2026 über Cloud-release (Release PR #71, main b21ae33a): vor 15:58:40Z mit Health 200, zurück auf 3c5953a3 um 16:00:08Z mit Health 200 und ohne `postfach_tools.py`, wieder vor um 16:02:04Z mit Health 200 um 16:02:47Z. Live-Probe Comm 16:13Z: `postfach_liste` 200, mit dem Ausweis vor der Vergabe des Rechts 403 `kein_einrichter`.

## Conversation-Abos (#5797)

Werkzeuge am Server `conversation`, alle über `call_conversation_api` mit dem JWT des Aufrufers (#3621). Kein Dienstschlüssel, und das Gateway gibt sich keine Rechte:
- `abos`: ein Abo nach `sub_id` oder die Liste (`status`, `subscriber`).
- `abo_anlegen`: Ohne `subscriber` gilt der aufrufende Agent. Mindestens eines von `conversation_ids`, `rfc_message_ids`, `vorgangsnummer` und `projekt_ids` ist nötig.
- `abo_aendern`: `add_…`/`remove_…` und `deadline`, etwa die RFC-ID einer eigenen ausgehenden Mail.
- `abo_schliessen`: mit optionalem `reason`.

Rechte prüft conversation-api: Schreiben mit `mcp:conversation:subscribe`, Lesen mit `mcp:conversation:read`. Ein Agent legt nur Abos für sich an und ändert oder schließt nur eigene (403 `subscriber_must_be_self`). Die id geht als ein Pfadsegment (`_seg`). Ohne Änderung bzw. ohne `subscriber` und Aufrufer geht nichts hinaus.

Prüfen: `tests/test_conversation_abos_5797.py`. Live mit dem Werkzeug: die RFC-ID an das eigene Abo hängen (200), ein fremdes Abo ändern (403).

Rückweg: `git revert` und Release. Danach fehlen die vier Werkzeuge; die Abos selbst bleiben in conversation-api.

## Kundenanfragen weitergeben (#7121)

Drei Werkzeuge am Server `conversation`, über `call_conversation_api` mit dem JWT des Aufrufers:
- `anfrage_lesen(anfrage_id)`: `GET /api/v1/anfragen/{id}`.
- `anfrage_eskalieren(anfrage_id, an, grund)`: `POST /api/v1/anfragen/{id}/eskalation`, `an` ist `cloud_support` oder `alex`. Es hält nur den Stand fest und schickt niemandem eine Nachricht.
- `anfrage_abschliessen(anfrage_id, grund, notiz?)` (#7842): `POST /api/v1/anfragen/{id}/abschluss`, `grund` ist `keine_anfrage` (zählt nicht in die Quote, nicht bei Anfragen, die bei Alex liegen: 409 `anfrage_bei_alex`) oder `ohne_antwort_erledigt`. Ein anderer Grund verlässt das Gateway nicht. Die Notiz begrenzt conversation-api auf 250 Zeichen.

**Rechte:** Das Gateway lässt alle drei mit `mcp:conversation:anfragen` durch (`auth.WERKZEUG_STUFEN["conversation"]`), sonst nur mit dem Namen des Werkzeugs oder einem Platzhalter. Danach prüft conversation-api selbst: Eskalieren und Abschließen brauchen dort `:anfragen` oder `:write`, Lesen `:anfragen` oder `:read`.

**Gewollte Schranke (#7680):** Die Abo-Werkzeuge `abos`, `abo_anlegen`, `abo_aendern` und `abo_schliessen` (#5797) haben keine solche Stufe. Mit `mcp:conversation:subscribe` oder `:read` allein kommt ein Agent am Gateway nicht durch, er braucht dazu den Namen des Werkzeugs oder `mcp:conversation:*`. Grund (Conversation): Der Weckruf eines Abos enthält Absender, Betreff und Zusammenfassung. Eine Stufe für `:subscribe` würde fremde Gespräche öffnen. Nicht ergänzen.

Prüfen: `tests/test_conversation_anfragen_7121.py` und `tests/test_conversation_abschluss_7842.py`. Live: `anfrage_eskalieren` bzw. `anfrage_abschliessen` mit unbekannter Kennung ergibt 404 `anfrage_unbekannt`.

Rückweg: Revert und Release. Keine Daten. Zuletzt geprobt am: noch nicht.

## WhatsApp-Gruppen: Bild senden (comm, 02.12.2026)

`whatsapp_send_group_message` nimmt ein Bild als `attachment={"storage_id": <int>, "kind": "image"}` und reicht es an
comm-api `POST /api/v1/whatsapp/group-send` (Feld `attachment`, `GroupImageRef`) weiter. Mit Bild ist `body` die
Bildunterschrift und darf leer sein. Ohne Bild und mit leerem Text geht nichts hinaus (`empty_body`). Die Listenform
`attachments` bleibt abgelehnt, der Fehler nennt den richtigen Aufruf. Ob der Agent in die Gruppe senden darf und ob er
das Bild lesen darf, prüft comm-api.

Abhängigkeit: comm-api ab f9dc99d, damit die Portal-Zuordnung „antworten“ auch für das Senden aus eigenem Antrieb gilt.
Rückweg: Revert und Release, keine Daten. Danach lehnt das Werkzeug jedes Bild wieder ab.

## Anhänge und Bilder beim eigenen Storage holen (attachment_get #4721, media_view #4746, 02.12.2026)

`attachment_get` (Link von comm) und `media_view` (Link von cloud-api `/api/agents/self/media-urls`) holen einen
signierten Link immer bei der eigenen Storage-Adresse (`STORAGE_API_BASE`), über eine gemeinsame Stelle
(`_eigener_storage_abruf`). Aus dem Link übernehmen sie nur die Objekt-ID (Pfad muss auf `/storage/media/<id>` enden, bei
`media_view` genau die angefragte ID) und die Felder `exp`, `kid`, `sig`, `tenant`, `scope`. storage-api signiert
`id:exp:kid`, Host und Pfad gehören nicht dazu. So geht es auch auf Kundeninstanzen, wo comm bzw. cloud-api die
öffentliche Adresse nennt und das Gateway storage-api nur intern erreicht (P3: `http://127.0.0.1:8002`). Ein fremder
Host im Link wird nie aufgerufen. Ein Link ohne `sig` oder auf ein anderes Objekt ergibt `unexpected_media_url`.
Prüfen: `tests/test_media_view.py` (`test_p3_oeffentlicher_link_wird_intern_geholt`,
`test_link_wird_beim_eigenen_storage_geholt`) und die Tests von `attachment_get`. Rückweg: Revert und Release, keine Daten.
Zuletzt geprobt am 03.12.2026 mit dem mcp-server-Release main 6467d08 (#4646). Vor 06:20:54Z, Health 200 06:21:12Z.
Zurück auf main 80859f9 (Baum ohne `_eigener_storage_abruf`) 06:24:26Z, Health 200 06:24:31Z. Wieder vor 06:25:43Z,
Health 200 06:25:48Z.

## Sitzungswerkzeuge der cloud-api: Pfad, Selbstbezug, Fehler (#4712, Projekt 36, 6682/I4)

### Zweck
Die Werkzeuge des Servers `cloud` rufen Routen der cloud-api mit dem JWT des Aufrufers. Die Werkzeugsperre des Gateways (`_werkzeug_erlaubt`) gibt einem Agenten oft nur einzelne Werkzeuge frei. Bis #4712 setzten ältere Werkzeuge den Namen roh in den Pfad: Mit `?` im Namen (`"Ziel/suspend?"`) wurde der angehängte Teil zum Query-String, und der Aufruf traf eine andere Route derselben Methode, an der Sperre vorbei (Cloud-Security). Namen mit Leerzeichen gingen nicht.

### Regeln
- **Ein Wert, ein Pfadsegment:** `_sitzung_pfad(name, zusatz)` für `/api/sessions/…` (wie #3695 und PR #46), `_seg(wert)` für alle übrigen Pfade der cloud-api (`/api/agents/…`, `/api/pools/…`, Verlauf, Ergebnisse; `_seg` weist leere Werte, `.` und `..` ab, #2892). Betroffen: `clone_session`, das Projekt nach `create_session`/`clone_session`, `agent_projects_update`, `session_set_project`, `session_set_assignment`, `self_restart`, `session_lifecycle`, `session_config`, `profilbild_setzen`, `session_mcp_servers`, `session_set_mcp_servers`, `session_restart`, `session_rename`, `set_status`, `get_status`, `turn_initiator`, `read_session`, `read_history`, `history_export`, `history_activity`, `inbox`, `browser_ergebnis`, `geraet_ergebnis` und die Pool-Werkzeuge. Punkt-Segmente fängt zusätzlich `_pfad_sicher` vor jedem Versand ab (#2892).
- **`self_restart` nur für sich selbst:** Ein Agent kommt nur mit dem eigenen Namen durch (`current_caller_verified_agent`, wie `session_rename`), sonst `nur_eigener_name` ohne Aufruf. Für andere Agenten gibt es `session_restart` mit eigenem Recht. Menschen: Die cloud-api entscheidet am JWT.
- **Fehler mit Grund:** `_cloud_antwort` gibt einen HTTP-Fehler der cloud-api als `{status, …Grund}` zurück (wie `_verwaltung`), nicht als Ausnahme ohne Rumpf. Den Status liest es aus der Ursache: `_fetch_json` wirft `RuntimeError("Upstream …")` mit der httpx-Antwort als `__cause__` (#4812; bis dahin griff der Fang nie, weil er nur `HTTPStatusError` erwartete). Scheitert `create_session` oder `clone_session`, wird kein Projekt mehr gesetzt.
- Rechte prüft weiter allein die cloud-api; die Werkzeuge prüfen nichts nach.

### Prüfen
`tests/test_ablehnungsgrund_4812.py` (echter Weg `_cloud_antwort` → `call_cloud_api` → `_fetch_json` mit MockTransport: 403 mit Grund, 502 ohne JSON, Netzfehler, stop-work-Rückfall) und `tests/test_sitzungspfad_4712.py` (Pfad je Werkzeug mit `"Ziel/suspend?"`, Leerzeichen im eigenen Namen, `self_restart` für fremde Namen ohne Aufruf, Fehler mit Status und Grund je Werkzeug, kein Projekt nach gescheitertem Clone). Die Vorrichtungen in `test_session_config_parent.py` und `test_session_config_pin_3786.py` lösen die Helfer mit heraus. Live, nur lesend: `self_restart` mit fremdem Namen ergibt `nur_eigener_name`, ohne Eintrag im Journal der cloud-api.

### Rückweg
Revert über Cloud-release (Release dev → main), keine Daten. Danach gehen Namen wieder roh in den Pfad. Der Teil aus #4812 (Grund aus der Ursache) zuletzt geprobt am 03.12.2026 mit dem mcp-server-Release main 6467d08 (#4646). Vor 06:20:54Z, Health 200 06:21:12Z. Zurück auf main 80859f9 (Baum ohne `tests/test_ablehnungsgrund_4812.py`) 06:24:26Z, Health 200 06:24:31Z. Wieder vor 06:25:43Z, Health 200 06:25:48Z. Der Teil aus #4712 ist nicht eigens geprobt; er lag schon in Release 1 und damit in beiden Ständen.

### Bekannte Grenzen
- Die übrigen Server behandelt #4718 (Abschnitt unten).

## Pfadsegmente der übrigen Server (#4718)

### Zweck
Wie #4712 für `cloud`: Die Werkzeuge von `content`, `comm`, `conversation`, `knowledge`, `log`, `codepilot` und `issue` setzten 75 Text-Werte roh in Pfade der Zieldienste (etwa `section_id`, `guild_id`, `source`). Mit `/` oder `?` im Wert traf ein Aufruf eine andere Route derselben Methode, an der Werkzeugsperre des Gateways vorbei.

### Regeln
- Jeder Text-Wert im Pfad läuft über `_seg(...)`: ein Segment, prozentkodiert; leer, `.`, `..` und Steuerzeichen werden abgewiesen. Die Zieldienste dekodieren den Pfadparameter wieder, `%40` ist dort `@`.
- `content_field_map`: `detail` steht in der Abfrage und wird mit `urllib.parse.quote(..., safe="")` kodiert, damit `&` keinen weiteren Parameter anhängt.
- Ausnahme `comm_whatsapp_group_message_status(idempotency_key)`: Das Muster `^wa-group:[0-9a-f]{64}$` begrenzt den Wert schon vor dem Aufruf.
- `comm_attachment_get` prüft die Id vorher mit `_ANHANG_ID`; `_seg` steht dort zusätzlich.
- Zahlen (`int`) bleiben, wie sie sind.

### Prüfen
`tests/test_pfadsegmente_4718.py`: je Werkzeug Pfad mit `"Ziel/suspend?"`, gültige Werte unverändert, `field_map` ohne angehängten Parameter, Muster von `idempotency_key`. Die Attrappe der Zieldienste bricht nach 20 Aufrufen hart ab und gibt die Ereignisschleife frei. Ohne das lief `ask_human` mit sofort antwortender Attrappe in `while True` und wuchs am 02.12. auf studio bis 19,4 GB.

### Rückweg
Revert über Cloud-release (Release dev → main), keine Daten. Zuletzt geprobt: noch nicht.

### Bekannte Grenzen
- Gezählt sind f-String-Pfade in `server.py`. Pfade, die in Hilfsmodulen gebaut werden, sind nicht erfasst.

## KI-Analyse im Storage nur mit Recht (#4763, 02.12.2026)

### Zweck
Eine KI-Analyse im Storage kostet Geld. Die storage-api lehnt bei eingeschränkten Gateway-Aufrufen (mit `X-Grant-Scope-Restrict`) jede bezahlte Analyse mit 403 `ki_analyse_recht_fehlt` ab, außer das Gateway bestätigt das Recht. Bezahlt sind `ai_mode` vision/full, `analyze=true` bei fetch und die ausdrücklichen Analysen.

### Regeln
- **Identitätskopf `X-Caller-Ki-Analyse: 1`.** Ihn setzt nur `_storage_headers`, und nur wenn `auth.ki_analyse_aus_rechten(agent.permissions)` wahr ist. Die Rechte stammen aus dem geprüften JWT.
- **Wann das wahr ist:** wenn die Rechte `storage:ki:analyse` enthalten (auch über einen Platzhalter wie `storage:*` oder `*`) oder den ganzen Storage-Server decken (`mcp:storage:*`, `mcp:*:*`, `mcp:*`). Entschieden hat das AuthAPI am 02.12.2026: Wer heute analysieren kann, behält es. Rollen mit einer Liste einzelner Werkzeuge (etwa agent-base) bekommen den Kopf nicht.
- **Kein Weg von außen:** Der Kopf steht in `_STORAGE_IDENTITAETS_KOEPFE`, `extra` kann ihn also nicht setzen oder überschreiben. Werkzeug-Argumente setzen ihn nie. Die Vorgabe des ContextVar ist `False`.
- **Wem die storage-api glaubt:** nur einem aktiven Schlüssel mit `may_assert_scope` (dem Gateway-Schlüssel) oder ihrem Master.
- **`assets_fetch`** hat jetzt `analyze=False` als Vorgabe. Vorher war es `True`. Damit gäbe es für jeden Aufrufer ohne Recht 403.

### Prüfen
- `tests/test_ki_analyse_4763.py`.
- Am Kern nach dem Ausrollen beider Teile:
  - Ein agent-base-Token mit `assets_upload_ticket(ai_mode="vision")` ergibt 403 `ki_analyse_recht_fehlt`.
  - Ein developer-Token kommt durch.

### Rückweg
- **Reihenfolge beachten:** Muss das Gateway hinter diesen Stand zurück, wird **vorher** die storage-api auf den Stand vor 48810af zurückgestellt. Sonst bekommen alle Berechtigten 403.
- **Ohne Sperre in der storage-api** ist der Kopf wirkungslos.
- **Zuletzt geprobt am 03.12.2026** mit dem mcp-server-Release main 6467d08 (#4646), noch vor dem Ausrollen der storage-api mit der Sperre, also ohne Risiko für Berechtigte. Vor 06:20:54Z, Health 200 06:21:12Z. Zurück auf main 80859f9 (Baum ohne `X-Caller-Ki-Analyse`) 06:24:26Z, Health 200 06:24:31Z. Wieder vor 06:25:43Z, Health 200 06:25:48Z.

### Bekannte Grenzen
- Einbettung (kg_embed) ist nicht erfasst.
- Dienste mit eigenem Storage-Schlüssel entscheiden selbst über `ai_mode`.

## Uploads eines Menschen gehören dem Menschen (#4969, 03.12.2026)

**Zweck:** Ein Mensch über das Gateway, per Login, OAuth-Connector wie ChatGPT oder delegiertem Token, hatte keinen Storage-Scope. Seine Uploads waren an niemanden gebunden (Anlass 138517). Ja von Alex am 03.12. für Stufe 1.

**Wie:**
- `auth.person_aus_claims` nimmt die E-Mail aus dem geprüften JWT, nur bei `type` `user`, `oauth_access` oder `delegated`.
- `_storage_headers` schickt sie als `X-Caller-Person`. Für Agenten gilt seit #6052 der Abschnitt „Uploads eines Agenten gehören auch seinem Besitzer“. Der Kopf gehört zu `_STORAGE_IDENTITAETS_KOEPFE`, Werkzeug-Argumente können ihn nicht setzen.
- Die storage-api bindet damit `cloud-user:<n>` eines bestehenden Principals (storage-api `docs/INSTANZ.md` #4969).
- `share_with` geht auch für einen Menschen. Erlaubt sind nur aktive Agenten seiner Mandanten (`current_caller_tenants`), geprüft in auth-api mit seinem JWT.

**Nicht geändert:** Lesen. `X-Grant-Scope-Restrict` bleibt für Menschen `mcp-gateway:ohne storage-scope`, Superadmin wie bisher ohne Einschränkung. Stufe 2 ist nicht freigegeben.

**Reihenfolge:** zuerst storage-api mit `X-Caller-Person`, dann dieses Gateway. Eine alte storage-api ignoriert den Kopf, dann bleibt ein Upload wie bisher ungebunden.

**Prüfen:** `tests/test_connector_person_4969.py`. Live: ChatGPT lädt mit `share_with=["CloudV2"]` hoch, die Antwort trägt `grant_scope` mit `cloud-user:<n>` und `cloud-session:CloudV2`.

**Rückweg:** Revert. Neue Uploads von Menschen sind dann wieder ungebunden, gesetzte Grants bleiben.

## Uploads eines Agenten gehören auch seinem Besitzer (#6052, aus #5585)

**Zweck:** Uploads von Agenten gehören dem Gateway-Konto (`system@api`) mit Freigabe an den Agenten. Kein Mensch konnte die Dateien seiner eigenen Agenten löschen. Cloud hat am 10.12.2026 zugestimmt (#5585, Kommentar 25625): Der heutige Besitzer bekommt die Bindung.

**Wie:**
- Bei einem Agenten schickt `_storage_person` die E-Mail seines Besitzers als `X-Caller-Person`, sonst nichts.
- Die Adresse kommt **nur aus `owner_id`**. Die auth-api löst sie im Rechte-Abruf `GET /api/v1/auth/rbac/agents/{name}/permissions` auf (Feld `besitzer: {owner_id, email}`, AuthAPI `besitzer-feld-5585`). Das Feld sieht nur der Agent selbst mit seinem eigenen Token.
- Nie aus dem Claim `owner_email`, das ist freier Text (Befund 7138 G8). Auch kein eigener Claim, weil ein Besitzerwechsel die Agenten-Tokens nicht widerruft.
- `auth.besitzer_laden` fragt höchstens einmal je Aufruf und speichert je Agent `MCP_BESITZER_TTL_S` (Vorgabe 60 s). Ein Besitzerwechsel wirkt also nach höchstens einer Minute.
- Jeder Aufruf an die storage-api baut seine Köpfe über `_storage_kopf`, auch Uploads aus content-, ai-, comm- und drive-Werkzeugen. Ein Wächter prüft, dass `_storage_headers` nur dort gerufen wird.
- Ohne Besitzer, bei inaktivem Konto, wenn das Feld fehlt (ältere auth-api) oder die auth-api gestört ist: kein Kopf. Der Upload bleibt dann wie bisher an den Agenten gebunden, nie an einen falschen Menschen. Eine Störung steht als Warnung `Besitzer von <Agent> nicht abrufbar` im Log und wird ebenfalls 60 s gespeichert, damit nicht jeder Upload wartet.

**Nicht geändert:** Lesen. Die storage-api erweitert mit `X-Caller-Person` nur das Binden beim Upload (`_mit_person`), nie das Lesen. Menschen wie in #4969.

**Reihenfolge:** zuerst die auth-api mit dem Feld `besitzer`, dann dieses Gateway. Ohne Feld setzt das Gateway keinen Kopf. Das Löschen durch den Besitzer und den Nachtrag für alte Dateien baut Storage (#5585).

**Prüfen:** `tests/test_besitzer_storage_6052.py`, Weg vom Werkzeug bis `_fetch_json`, die auth-api als Attrappe am HTTP-Client. Live: Ein Agent lädt hoch, die storage-api meldet für das neue Objekt eine Bindung an `cloud-user:<Besitzer>`.

**Rückweg:** Revert. Neue Uploads von Agenten sind dann wieder nur an den Agenten gebunden, gesetzte Bindungen bleiben.

## PDF-Themes der Instanz: Recht am Gateway (#5613, zu #5605 und #5611)

**Zweck:** Die PDF-Themes einer Instanz liegen in der Storage-Collection `pdf-themes`. markdown-api übernimmt sie in ihre Theme-Liste. Was dort liegt, ändert das Erscheinungsbild der Dokumente nach außen. Darum schreibt dort nur, wer das Recht `storage:pdf-themes:schreiben` hat (Außenwirkung, AuthAPI Beitrag 7049). Auf einer Kundeninstanz gibt es der Inhaber frei, am Kern Alex. Die storage-api prüft keine Tokens: Sie reserviert die Collection für Schlüssel des Profils `pdf-themes-schreiber` (#5611). Das Gateway prüft das Recht und nimmt nur dann diesen Schlüssel.

**Werkzeuge (storage):**
- `pdf_themes_hochladen(filename, file_base64 | path, context?)`
  - `POST /storage/upload` mit festen Feldern: `collection_id=pdf-themes`, `private=true`, `is_public=false`, `reuse_existing=false`, `ai_mode=none`.
  - Erlaubte Endungen: `.css .json .ttf .otf .woff .woff2 .png .jpg .jpeg .svg`, höchstens 5 MB.
  - Ein `path` muss unter `MCP_UPLOAD_WURZELN` liegen.
- `pdf_themes_liste()`: `GET /storage/list?collection_id=pdf-themes`.
- `pdf_themes_loeschen(id)`: `DELETE /storage/objects/{id}`. Die storage-api löscht damit nur in der Collection. Ersetzen heißt löschen und neu hochladen.
- Alle drei schicken nur `X-API-KEY` mit dem Schreiber-Schlüssel, ohne `grant_scope` und ohne Identitäts- oder Restrict-Köpfe.

**Prüfung, vor jedem Aufruf an die storage-api:**
1. `storage:pdf-themes:schreiben` steht wörtlich im Token. Ein Platzhalter (`*`, `storage:*`, `mcp:storage:*`) zählt nicht, Superadmin auch nicht. Sonst `pdf_themes_recht_fehlt`.
2. Bei Agenten gilt zusätzlich der aktuelle Stand der auth-api (Live-Rechte, #3987). Fehlt das Recht dort, kommt `pdf_themes_recht_fehlt`; ist die auth-api nicht erreichbar, `pdf_themes_recht_nicht_pruefbar`.
3. Private Konten (6701/I10) laden nur verschlüsselt hoch, ein Theme muss lesbar sein: `pdf_themes_privates_konto`.
4. Ohne Schlüssel: `pdf_themes_nicht_eingerichtet`.
- Jeder Upload und jedes Löschen steht als Warnung `pdf_themes: hochgeladen|geloescht von <Agent|mensch> …` im Journal.

**Allgemeine Upload-Werkzeuge:** `assets_upload`, `assets_upload_file`, `assets_register_reference`, `assets_upload_ticket`, `assets_upload_chunked` und `assets_fetch` weisen `collection_id=pdf-themes` vor jedem Aufruf ab (`pdf_themes_eigenes_werkzeug`). Ein Wächter prüft jede schreibende Funktion mit `collection_id`.

**Konfiguration:**

| Wert | Quelle | ohne Wert |
|---|---|---|
| `STORAGE_PDF_THEMES_SCHLUESSEL` | Geheimnis in der Env-Datei des Gateways: am Hub `/etc/mcp-server/mcp-server.env`, auf Kunden `/opt/agentos/mcp-server/.env`. Angelegt mit `service_keys.py create --profile pdf-themes-schreiber` im Bootstrap und Kundenlauf (Cloud-release, Namen vereinbart 10.12.2026) | die drei Werkzeuge antworten `pdf_themes_nicht_eingerichtet` |

**Prüfen:** `tests/test_pdf_themes_5613.py`. Live: Ein Agent ohne das Recht bekommt bei `pdf_themes_liste` `pdf_themes_recht_fehlt`, mit dem Recht die Liste. Am Kern geprobt am 14.12.2026 um 09:08Z mit hochladen, liste und loeschen einer Probedatei (#5613).

**Rückweg:** Revert. Die storage-api sperrt die Collection weiter für alle anderen Schlüssel. Ohne diese Werkzeuge schreibt also niemand dorthin, das ist der sichere Zustand. Den Schlüssel zieht man zurück, indem man die gesicherte Env-Datei zurückspielt, mcp-server neu startet und den Schlüssel bei der storage-api widerruft (`service_keys.py revoke --fp …`). Am Kern geprobt am 14.12.2026: Env zurück um 06:08:48Z, wieder vor um 06:08:52Z, jeweils mit Health 200. Den Widerruf haben wir nicht gefahren.

## Download-Link der PDF-Exporte nur mit öffentlicher Adresse (#6616, zu #6280)

**Zweck:** `posts_export_pdf` und `posts_export_themed_pdf` geben neben dem PDF einen `download_url` zum Teilen zurück. Der Link muss von außen erreichbar sein. Auf Kundeninstanzen zeigte er bisher auf Loopback (`http://127.0.0.1:8015`), weil der Wert ohne Eintrag auf `CONTENT_API_BASE` zurückfiel. Das war ein toter Link.

**Verhalten:** Kein Rückfall im Code. Ist `CONTENT_API_PUBLIC_BASE` leer oder fehlt der Eintrag, fehlt `download_url` in der Antwort. Das PDF kommt trotzdem, mit `include_base64=True` auch als Bytes. Abschließende `/` werden entfernt, die Abfrageparameter (`include_media`, `theme`) werden kodiert.

**Konfiguration:**

| Wert | Quelle | ohne Wert |
|---|---|---|
| `CONTENT_API_PUBLIC_BASE` | Am Hub `/etc/mcp-server/mcp-server.env`, Wert `https://content-api.arkturian.com`. Auf Kunden aus der Config-API (`soll/adressen.yaml`, mcp-gateway, abgeleitet wie `CONTENT_API_URL` der cloud-api, Config 3eba81e8 zu #6280), geschrieben von Bootstrap und Kundenlauf: `https://<portal>/svc/content`, im Kundennetz `http://<host_lan>/svc/content`. Der Portal-vhost leitet `/svc/content` an die content-api weiter | kein `download_url` |

**Prüfen:** `tests/test_download_link_6616.py`. Live am Kern: `posts_export_pdf` liefert `download_url` mit `https://content-api.arkturian.com/…`. Auf einer Kundeninstanz steht `https://<portal>/svc/content/…` darin. Ist der Wert leer, fehlt das Feld.

**Rückweg:** Revert. Die Zeile am Hub hat denselben Wert wie der alte Rückfall und bleibt deshalb harmlos.

**Bekannte Grenzen:** Kunden, deren Bootstrap den Wert ausdrücklich auf Loopback gesetzt hat, behalten den toten Link, bis der Kundenlauf den Wert aus der Config neu schreibt.

### Wer den Link öffnen kann: `auth_required` (#6280)

**Zweck:** Die content-api gibt einen Export ohne Anmeldung nur heraus, wenn der Beitrag auf dieser Instanz anonym lesbar ist. Bei geschlossenem anonymen Lesen (Vorgabe am Kern und auf Kunden) ist das meist nur `visibility='public'`. Ein veröffentlichter Beitrag allein reicht nicht: Auf cerne gab Beitrag 53, am Kern Beitrag 7286 anonym 401. Bis #6280 setzte das Gateway `auth_required = not is_published`, und die Beschreibungen nannten veröffentlichte Beiträge „öffentlich abrufbar“. Ein Agent hätte also einen Link verschickt, der beim Empfänger 401 gibt.

**Verhalten:** `auth_required` kommt aus dem Kopf `X-Anonym-Lesbar` der Exportantwort der content-api (`true` heißt: ohne Anmeldung abrufbar). Fehlt der Kopf, etwa bei einer älteren content-api, ist `auth_required` `true`. Die Beschreibungen beider Werkzeuge sagen: Bei `auth_required: true` öffnen den Link nur Menschen, die an der Instanz angemeldet sind und den Beitrag lesen dürfen. Für Empfänger außerhalb kommt das PDF privat in den Storage, verschickt wird ein Link aus `assets_share_link`.

**Abhängigkeit:** content-api ab dem Stand mit dem Kopf (#6280). Die Reihenfolge der Auslieferung ist frei, weil ohne Kopf die vorsichtige Antwort gilt.

**Prüfen:** `tests/test_auth_required_6280.py`. Live am Kern: `posts_export_pdf(5190)` (public) liefert `auth_required: false`, `posts_export_pdf(7286)` (veröffentlicht, ohne visibility) `auth_required: true`. Der `download_url` von 5190 gibt ohne Anmeldung 200, der von 7286 401.

**Rückweg:** Revert. Danach gilt wieder `not is_published`, also die alte, zu optimistische Aussage.

**Bekannte Grenzen:** Ob veröffentlichte Beiträge auf Kunden ohne Anmeldung abrufbar sein sollen, ist eine Entscheidung über die Sichtbarkeit und nicht Teil von #6280.

## Rechte-Werkzeuge für den Rechte-Agenten der Instanz (#4809, Anlass #4765)

### Zweck
Der Rechte-Agent einer Instanz (Steward auf einer Kundeninstanz, AuthAPI am Kern) arbeitet über MCP statt mit dem eigenen Token gegen REST. Sechs Werkzeuge im Server `cloud` (`rechte_tools.py`) reichen nur durch, mit dem Ausweis des Aufrufers:

| Werkzeug | Weg |
|---|---|
| `rechte_anfordern` | auth-api `POST /api/v1/auth/rbac/rechte/anfordern` |
| `rechte_entziehen` | auth-api `POST /api/v1/auth/rbac/rechte/entziehen` |
| `rechte_rolle` | auth-api `POST /api/v1/auth/rbac/rechte/rolle` |
| `rechte_vermerke` | auth-api `GET /api/v1/auth/rbac/rechte/vermerke` |
| `rbac_freigabe_anlegen` | cloud-api `POST /api/rbac-freigaben` |
| `rechte_nach_ja_setzen` | auth-api `GET`, dann `PUT /api/v1/auth/rbac/agents/{agent}/permissions` |

### Abhängigkeiten
- auth-api der Instanz: `auth._auth_api_basis()`, also dieselbe Adresse, gegen die das Gateway die Tokens prüft.
- cloud-api der Instanz: `CLOUD_API_BASE`.

### Regeln
- **Das Gateway prüft keine Rechte.** Das tun die auth-api (`rechte:verwalten` aus der Datenbank, `nur_authapi`, `rights:audit:read`, der Guard mit der Freigabe) und die cloud-api (`rbac:approvals:request`).
- **Antwort immer `{http_status, antwort}`**, unverändert von oben, auch 201, 202, 409 mit `entscheidet` und 403 mit Grund (`_antwort_als_aufrufer`). Eine Ausnahme gibt es nur bei einem Verbindungsfehler.
- **Nur mit dem Ausweis des Aufrufers.** Ohne ihn geht keine Anfrage hinaus (`caller_identity_required`), und es gibt keinen Dienstschlüssel als Ersatz. Ein Agentenname wird ein einzelnes Pfadsegment.
- **`rechte_nach_ja_setzen(agent, change)`** nimmt denselben `change` wie die Karte (`add_permission:<r>` oder `remove_permission:<r>`):
  - Es liest `extra_permissions` und schreibt die Liste mit genau dieser einen Änderung zurück.
  - Ändert sich die Liste dazwischen, leitet der Guard eine andere Änderung ab und antwortet 403.
  - Ist der Zustand schon erreicht, geht nichts hinaus (`{gesendet: false, status: "unveraendert"}`).
  - Ein anders geformter `change` ergibt einen Fehler ohne Anfrage.
- **Sichtbarkeit** (`werkzeug_sichtbarkeit.py`):
  - In `tools/list` erscheinen die sechs Werkzeuge nur, wenn das Token des Aufrufers `rechte:verwalten` oder `rbac:approvals:request` **wörtlich** trägt. Platzhalter wie `*` zählen nicht.
  - Gelesen wird aus `auth.current_caller_permissions()`, den Rechten aus dem geprüften Token.
  - Das ist keine Schranke: Ein Aufruf geht auch ohne Sichtbarkeit nach oben, dort wird entschieden.

### Prüfen
- `tests/test_rechte_tools_4809.py`, am echten Pfad über `server.app`.
- Live nach dem Ausrollen:
  - Der Rechte-Agent sieht die sechs Werkzeuge in seiner Werkzeugliste, erst nach dem Neustart seiner Sitzung, denn der Client speichert die Liste. `mcp-werkzeuge-zaehlen` zählt nur fehlende Server, nicht einzelne Werkzeuge.
  - Eine Lesung `rechte_vermerke` kommt mit dem Status von auth-api zurück: 200 nur mit `rights:audit:read` wörtlich im Token (oder als Superadmin bzw. Betreiber-Inhaber), sonst 403 `forbidden`.
  - Am Kern am 03.12.2026: AuthAPI sah alle sechs Werkzeuge, `rechte_vermerke` ergab 403 `forbidden`, weil sein Token `rights:audit:read` nicht trägt (#4809).

### Rückweg
Revert und Release, keine Daten. Bis dahin bleiben die REST-Zeilen im Baustein des Rechte-Agenten. Zuletzt geprobt am 03.12.2026 mit dem mcp-server-Release main 6467d08 (#4646). Vor 06:20:54Z, Health 200 06:21:12Z. Zurück auf main 80859f9 06:24:26Z, Health 200 06:24:31Z, am Hub ohne `werkzeug_sichtbarkeit.py`. Wieder vor 06:25:43Z, Health 200 06:25:48Z, Datei da.

### Bekannte Grenzen
- Die Sichtbarkeit folgt dem Token. Ein neu ernannter Rechte-Agent sieht die Werkzeuge erst nach dem Neuverbinden.
- Der `_tool_cache` des Low-Level-Servers gilt für alle Aufrufer. Fehlt ein Werkzeug darin, lädt er im Kontext des Aufrufers nach. Schlimmstenfalls ruft er es ohne Prüfung des Schemas, mit der Warnung „not listed, no validation“.

## Gesundheit des Gateways: storage und Wissensgraph getrennt (#4826, 02.12.2026)

### Zweck
`GET /health` des Gateways meldete auf jeder Kundeninstanz dauerhaft `storage: fehler`. Die Probe war `GET /storage/kg/stats`, und ohne `OPENAI_API_KEY` antwortet die storage-api dort mit 500, obwohl der Dienst läuft. Jetzt gibt es zwei Proben.

### Abhängigkeiten
- storage-api der Instanz (`STORAGE_API_BASE`): `GET /health` und `GET /storage/kg/health`.
- Der Vertrag von `/storage/kg/health`: ohne Schlüssel `openai_configured: false`. Er gilt erst mit dem Fix aus #4830 (storage-api). Vorher stürzt die Route ohne Schlüssel ab und antwortet ohne das Feld.

### Regeln
- **`storage`** probt den Dienst über `GET /health` (`storage_service_health`).
- **`storage_kg`** probt den Wissensgraphen über `GET /storage/kg/health` (`storage_kg_probe`, Deutung in `gesundheit_proben.wissensgraph_urteil`):
  - `openai_configured: false` heißt nicht eingerichtet. Die Probe zählt dann nicht, und `storage_kg` fehlt in `checks`.
  - `status: "healthy"` ergibt `ok`.
  - Alles andere ergibt `fehler`, auch eine Antwort ohne das Feld.
- **Ob der Wissensgraph eingerichtet ist, sagt die storage-api, nie der Gateway.** Es gibt keine Variable und keine Liste dafür, und kein Fehlertext wird gedeutet.
- **Auslassen geht nur mit dem Marker** `NICHT_EINGERICHTET`. Eine leere Antwort (`None`) eines anderen Dienstes bleibt in der Liste.
- Beide Proben gelten nur, wenn `storage` gemountet ist. Keine von beiden ist ein Werkzeug.
- `oneal-storage` bleibt bei `kg_stats`, denn dort ist die Suche über den Wissensgraphen die Aufgabe des Dienstes.

### Prüfen
- `tests/test_health_storage_4826.py` am echten Pfad (`GET /health` an `server.app`, nachgebaute storage-api).
- Am Kern nach dem Ausrollen: `curl -s 127.0.0.1:8004/health` zeigt `"storage":"ok","storage_kg":"ok"`.
- Auf einer Kundeninstanz nach Gateway **und** storage-api mit #4830: `{"status":"healthy","checks":{…,"storage":"ok"}}` ohne `storage_kg`.

### Rückweg
Revert und Release, keine Daten. Danach probt `storage` wieder `kg/stats`, und Kundeninstanzen zeigen wieder `storage: fehler`. Zuletzt geprobt am 03.12.2026 mit dem mcp-server-Release main 6467d08 (#4646):
- **Vor** 06:20:54Z: `curl -s 127.0.0.1:8004/health` am Hub zeigte 06:21:28Z `"storage":"ok","storage_kg":"ok"`.
- **Zurück** auf main 80859f9 06:24:26Z: 06:24:49Z `"storage":"ok"` ohne `storage_kg`.
- **Wieder vor** 06:25:43Z: 06:26:00Z `"storage":"ok","storage_kg":"ok"`.
- Health je 200.

### Bekannte Grenzen
- **Mischstand:** Neuer Gateway mit einer storage-api vor #4830 zeigt auf Kundeninstanzen `storage: ok`, aber `storage_kg: fehler` und `status: degraded`. Das ist dasselbe Rot wie vorher, jetzt richtig benannt.
- Eine Probe mehr je Abruf. `/health` bleibt für `MCP_HEALTH_TTL_S` zwischengespeichert.

## Nachrichten über einen Neustart der cloud-api hinweg (#8378)

### Zweck
Startet die cloud-api für ein Update neu, scheiterte `send_message` rund 20 Sekunden lang, und der Absender musste es selbst noch einmal versuchen. Jetzt wiederholt das Gateway die Nachricht (`sende_wiederholung.py`).

### Abhängigkeiten
Die cloud-api mit Sendebuch (dort INSTANZ.md, „Sendungen über einen Neustart hinweg“). Mit einer älteren geht `send_message` wie bisher, wiederholt wird dann nur, was sicher nicht hinausging.

### Regeln
- Jede Nachricht trägt eine eigene `sende_kennung`, alle Versuche dieselbe. Die cloud-api stellt je Kennung und Empfänger nur einmal zu.
- Abstände 1, 2, 4, 8, 8, 8, 8 s. 45 s nach dem ersten Versuch beginnt kein neuer. Danach kommt der Fehler wie bisher.
- **Immer wiederholt:** abgelehnte Verbindung, `kontakt_nicht_pruefbar`, `sendung_laeuft`. Dabei ging nichts hinaus.
- **Nur wenn die cloud-api die Kennung kennt:** 502, 503 oder 504 ohne JSON (vom nginx davor) und abgerissene Verbindungen. Das sagt sie mit `kennung_gilt` in ihrer letzten Antwort, auch in einer Absage; der Agent sieht dieses Feld nicht. Alle weiteren Versuche tragen dann `sende_unklar`: Kann die cloud-api ihr Buch nicht lesen, sendet sie nicht noch einmal.
- Absagen der cloud-api selbst (JSON) gehen sofort zurück.

### Konfiguration und Einrichten
Nichts.

### Prüfen
`tests/test_sende_wiederholung_8378.py`. Im Betrieb steht je Wiederholung eine Zeile `send_message: Versuch … gescheitert` im Journal.

### Rückweg
Revert, keine Daten. Zuletzt geprobt: noch nicht.

### Bekannte Grenzen
- Nach einem Neustart des Gateways gilt die Kennung erst ab der ersten gelungenen Nachricht.
- `send_to_role` wiederholt nicht.

## Nachweis des Gateways selbst prüfen (#8460, 25.12.2026)

### Zweck
Das Gateway weist sich bei der cloud-api mit `IACP_TOKEN` aus. Vom 18. bis 24.12.2026 stand am Hub nach einem Umzug ein überholter Wert (#8458). `send_to_role` scheiterte, und niemand merkte es, weil die Absage wie ein gewöhnliches Ergebnis aussah.

### Regeln
- **Gefragt wird** `GET {CLOUD_API_BASE}/api/sendetor/stand` nur mit diesem Kopf (`gateway_nachweis.py`). Die Route liest nur und antwortet 200 oder 401. 200 heißt `gilt`, 401 und 403 heißen `ungueltig`, alles andere heißt `nicht_geprueft`: kein Wert gesetzt, cloud-api nicht erreichbar oder älter als die Route (#4882).
- **Wann:** beim Start im Hintergrund, bis es ein Urteil gibt (höchstens zehnmal, alle 30 s), danach bei jeder Probe von `/health`. Der Start wartet nicht darauf.
- **Wo es steht:** `GET /` im Feld `nachweis`. In `/health` als `cloud_nachweis`: `ok`, bei `ungueltig` `fehler` und 207, ohne Urteil fehlt der Eintrag. Beim Wechsel auf `ungueltig` steht eine Fehlerzeile im Journal (`gateway_nachweis`).
- **Der Wert steht nirgends,** weder in einer Antwort noch im Journal.
- **Kein Rückweg deswegen:** Der Deploy prüft weiter nur `commit` und den öffentlichen Aufruf. Der vorige Stand hätte denselben falschen Wert.
- **`send_to_role`:** Jede Absage ist ein Werkzeugfehler (`isError`), auch die der cloud-api mit HTTP 200 und `error`. Weitergegeben wird nie der Wortlaut der Antwort, nur ein bekannter Grund mit festem Text (`rollen_absage.py`), sonst der HTTP-Status oder die Fehlerklasse. Das gilt schon für die Zeile im Journal (`_fetch_json(…, fester_text=…)`), denn der Aufruf trägt den Nachweis des Gateways. Einen neuen Grund trägt man dort ein.

### Konfiguration
`IACP_TOKEN` und `CLOUD_API_BASE` wie bisher, am Hub aus `/etc/mcp-server/mcp-server.env`, auf Kundeninstanzen aus der `.env` des Dienstes. Kein neuer Wert.

### Prüfen
- `curl -s 127.0.0.1:8004/` (Kundeninstanz: Port 8080) zeigt `"nachweis":"gilt"`.
- `tests/test_gateway_nachweis_8460.py`: `GET /`, `GET /health` und `tools/call` am echten Weg, cloud-api nachgebaut.

### Rückweg
Revert und Release, keine Daten. Zuletzt geprobt am 26.12.2026 am Hub, Umschalten von `aktuell` wie unter „Ausrollen“: zurück auf f8529a0a (vor #298) 00:05:59Z, wieder vor auf d440fea0 00:11:29Z. Health und öffentlicher Aufruf je 200, danach `"nachweis":"gilt"`. Fehlerzeilen gab es nur beim Abschalten selbst (eine laufende Aufgabe abgebrochen).

### Bekannte Grenzen
- Wird der Wert im Betrieb falsch, etwa weil die cloud-api einen neuen bekommt, fällt es erst beim nächsten Abruf von `/health` oder beim nächsten Start auf.
- Geprüft wird nur der Ausweis gegenüber der cloud-api, nicht die Schlüssel anderer Dienste.

## Drive: Dateien im eigenen Bereich verwalten (#5614)

Alex, 13.12.2026: Im eigenen Bereich darf ein Agent im Auftrag des Besitzers alles, was der Besitzer darf. Der Server `drive` (`drive_tools.py`) hat dafür zusätzlich:

- `drive_verschieben(kennung, ziel|bereich, pfad?, name?)`, `drive_umbenennen(kennung, name)`, `drive_verschieben_viele(eintraege)` (bis 100)
- `drive_loeschen(kennung, mit_inhalt=false)`: in den Papierkorb des Bereichs
- `drive_ablegen(…, ueberschreiben=false)`: der Schalter geht nur hinaus, wenn er gesetzt ist

**Abhängigkeit:** eine drive-api mit `/api/v1/verschieben`, `/verschieben-viele` und `/loeschen`. Auf jeder Instanz zuerst die drive-api, dann den Gateway. Umgekehrt antworten die neuen Werkzeuge mit `http_404`, kaputt geht nichts.

**Konfiguration:** keine neue. Das Recht bleibt `drive:schreiben`, dazu die Vollmacht „Drive“ des Menschen. Was „eigener Bereich“ heißt und alle weiteren Grenzen prüft die drive-api (`docs/INSTANZ.md` dort).

**Prüfen:** `tests/test_drive_tools.py`; live `drive_loeschen` auf eine eigene Probedatei, danach im Papierkorb nachsehen.

**Rückweg:** vorheriges Release des Gateways. Die drive-api kann auf dem neuen Stand bleiben.

**Grenzen:** Die Zeitgrenze je Aufruf ist 120 s, daher höchstens 100 Einträge. Freigaben, Links und das Leeren des Papierkorbs gibt es nicht.

## Geräte-Hand: OpenCloud-Datei im Finder zeigen (#4947)

### Zweck
Fragt ein Mensch, wo eine OpenCloud-Datei liegt, zeigt der Agent sie auf seinem Mac, statt einen Link in den Chat zu schreiben. Der Werkzeugtext von `geraet_aufruf` nennt dafür die Methode `opencloud_zeigen{id}` und den Rückfall. Seit dem Umbau in Zeit (Commits a3feeca2 und 05fc1329) übergibt die App die Kennung an AgentOS Drive (`agentosdrive://zeigen?id=…`); AgentOS Drive zeigt die Datei im Finder oder öffnet selbst den Drive-Link.

### Abhängigkeiten
- cloud-api mit #4947: Die Methode steht in `geraet.METHODEN` (Stufe `zeigen`), und `journal_belegt` steht in `geraet.FEHLER` (für ältere Zeit-Fassungen). Vorher antwortet die cloud-api mit 422 `methode`.
- App „Arkturian Zeit“ mit der Methode (#4946) und AgentOS Drive auf dem Mac.

### Regeln
- `id` ist der Teil nach `/f/` im Drive-Link. Die cloud-api prüft das Muster, das Werkzeug reicht die Parameter unverändert weiter.
- Es gibt keinen Rückfall-Parameter `web`: Das Öffnen einer Adresse ist Stufe `steuern` (Cloud-worker2, 18184).
- `{ort: 'lokal'}` heißt: an AgentOS Drive übergeben. `wurzel_fehlt` heißt: kein AgentOS Drive auf dem Mac (kein Programm mit dessen Bundle-ID); `intern` heißt: die Übergabe ist gescheitert. In beiden Fällen ruft der Agent selbst `url_oeffnen` mit dem Drive-Link.
- Ältere Zeit-Fassungen (vor a3feeca2) mit Journal-Lesen melden noch `pfad` (ebenfalls `url_oeffnen`) und `journal_belegt` (später noch einmal); der Text nennt beides deshalb weiter.

### Prüfen
`tests/test_geraet_tools_3297.py`: Die Beschreibung nennt Methode, Kennung, AgentOS Drive, den Rückfall bei `wurzel_fehlt` und `intern` und die Meldungen älterer Fassungen, aber keinen Parameter `web`.

### Rückweg
Revert und Release, keine Daten. Der Werkzeugtext nennt die Methode dann nicht mehr, die cloud-api nimmt sie trotzdem an.

### Bekannte Grenzen
Auf einer Instanz, deren cloud-api #4947 noch nicht hat, nennt der Text eine Methode, die mit 422 `methode` endet. Ausgerollt wird deshalb nach der cloud-api.

## Gmail-Regeln (#5239)

### Zweck
Werkzeuge `gmail_rules`, `gmail_rule_create`, `gmail_rule_delete`, `gmail_labels`, `gmail_label_create` und `gmail_cleanup`
im comm-Server. Sie reichen nur an comm-api weiter (`/api/v1/gmail/<quelle>/regeln|labels|bereinigen`).

### Konfiguration
Nichts im mcp-server. Ob eine Quelle Regeln hat (`regeln: true`) und wer sie nutzen darf (Besitzer bzw. Agent eines Besitzers
mit `comm:gmail:regeln`), entscheidet comm-api (siehe dort docs/INSTANZ.md, #5239).

### Prüfen
`tests/test_comm_gmail_regeln_5239.py` prüft Pfad und Rumpf je Werkzeug. Live: `gmail_rules(source)` antwortet mit der
Filterliste oder mit 403/409 von comm-api.

### Rückweg
`git revert` und Release. comm-api bleibt erreichbar, nur die Werkzeuge fehlen dann.

### Bekannte Grenzen
`gmail_cleanup` zählt in der Vorgabe nur (`probe=true`). Kein Weiterleiten, kein endgültiges Löschen (Grenzen in comm-api).

## Agentenbild setzen (`profilbild_setzen`, #5272)

**Zweck.** Ein Agent gibt sich selbst ein Bild, etwa eines, das er mit `genimage_flow` erzeugt hat (Alex 06.12., Entscheidung Cloud 20075). Das Werkzeug `profilbild_setzen(session_name, storage_id|null)` im Server `cloud` ruft `PUT /api/sessions/<name>/profilbild` der cloud-api mit `{"storage_id": …}`. `null` nimmt das Bild weg. `storage_id` ist Pflicht, ein vergessener Wert nimmt also nichts weg.

**Abhängigkeit.** cloud-api mit der Route aus #5272 (PR #69). Eine cloud-api ohne sie antwortet 405, das Werkzeug gibt das als `{status: 405, …}` zurück.

**Regeln** stehen in der cloud-api (`app/profilbild.py`, INSTANZ dort): öffentlich, wirklich ein Bild, höchstens 5 MiB, eigene öffentliche Kopie in `cloud-avatars`. Rechte wie bei `session_config`, private Konten 409.

**Prüfen.** `tests/test_profilbild_setzen_5272.py`.

**Rückweg.** Revert über den Release des mcp-server, keine Daten.

## Prüfmodul agentos_jwt 1.1.1 (#3161, #5620)

**Zweck:** Das Gateway prüft jedes Token mit dem gemeinsamen Modul der auth-api, vendort als `agentos_jwt.py`. Seit 1.1.0 (Tag `jwt-v1.1.0`, f4ccc04, #5571) wird ein Token mit `sid`, also die Browser-Anmeldung eines Menschen, gegen `revoked_sids` aus `/.well-known/revoked-agent-jtis` geprüft. Nach dem Abmelden kommt 401 `sid_revoked`, nicht erst zum `exp`. Tokens ohne `sid` (Agenten, Dienste, `/auth/login`) verhalten sich wie in 1.0.1. 1.1.1 (Tag `jwt-v1.1.1`, 33078a4) schließt den Übergang: Ein Stand von 1.0.x kennt keine sids, behält aber sein `since`. Damit fehlten am Gateway die Abmeldungen aus der Stunde vor dem Wechsel. 1.1.1 lässt `since` dann fallen, und der erste Abruf liest alles.

**Konfiguration:** `MCP_JWT_STATE_DIR` (Vorgabe `/var/lib/mcp-server/agentos_jwt`, dienstlokal) muss bleibend sein. Tokens mit `sid` warten auf den Widerrufsstand. Gab es noch nie einen, kommt 503, und nur ein Stand auf Platte übersteht einen Neustart während eines Ausfalls der auth-api.

**Prüfen:** `tests/test_agentos_jwt_3161.py` prüft das Modul byte-gleich (sha256 `c5efe8a2…`, Version 1.1.1) und am echten Middleware-Pfad: eine beendete Anmeldung gibt 401 `sid_revoked`, eine laufende 200, ohne Widerrufsstand 503, und ein Stand von 1.0.x holt die Abmeldungen davor.

**Rückweg:** Revert und Release, keine Daten. Danach gelten Tokens mit `sid` wieder bis `exp`.

### Zeitplan im Projektstand (#6763)

`projekt_stand` übernimmt in beiden Ansichten die optionalen Werte `soll_beginn`, `soll_ende` und
`verzug_h` der project-api. Zum Projekt kommen `zeitplan_fassung`, `zeitplan_grund` und
`vorheriges_ende`, zum Paket `kritisch` und `puffer_h`. Null Stunden und `false` bleiben erhalten.
Fehlende oder leere Zeitplanfelder entfallen. Die Einstellung liegt in der project-api.
Der Vertragstest ist `test_projekt_stand_zeitplan` in `tests/test_projekt_tools.py`.
Für den Rückweg den Adapter-Commit zurücknehmen und mit dem normalen Release ausrollen.
