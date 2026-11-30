# mcp-server (Gateway) auf einer Instanz

Anleitung für Betrieb und `Cloud-release`: woher der Gateway seine Werte nimmt, wie man prüft und zurückrollt.
Muster: `docs/INSTANZ.md` der project-api und der Config-API.

**Stand:** Bisher beschreibt das Dokument nur die Mandanten-Schranke (#4378). Die übrigen Teile des Gateways (Rechte,
Durchreichen, Werkzeuge der einzelnen Server) kommen nach und nach dazu.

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
