"""Feste Fehlertexte für `send_to_role` (#8460, Zweitprüfung 46297).

Der Aufruf trägt den Nachweis des Gateways. Wiederholt eine Antwort oder eine Ausnahme ihn im Text, stünde er im Ergebnis
des Werkzeugs und im Journal. Deshalb kommt von einer Absage nie der Wortlaut weiter, nur ein bekannter Grund mit festem
Text, sonst der HTTP-Status.
"""
from __future__ import annotations

import re
from typing import Any

_GRUENDE = (
    (re.compile(r"invalid or missing X-IACP-Token"),
     "nachweis_ungueltig: Die cloud-api erkennt dieses Gateway nicht. Das liegt nicht an deinem Aufruf, melde es Cloud-worker."),
    (re.compile(r"IACP not configured"), "iacp_nicht_eingerichtet: Auf der cloud-api dieser Instanz ist IACP nicht eingerichtet."),
    (re.compile(r"text required"), "text_fehlt: `text` ist leer."),
    (re.compile(r"RBAC: "), "kontakt_nicht_erlaubt: Du darfst den Agenten mit dieser Rolle nicht anschreiben."),
    (re.compile(r"no (LOCAL )?session found for role "), "rolle_ohne_sitzung: Kein Agent hat gerade diese Rolle. Welche es gibt, zeigt list_roles."),
    (re.compile(r"absender_nicht_gedeckt"), "absender_nicht_gedeckt: Der Absender passt nicht zu deiner Anmeldung."),
    (re.compile(r"geheimnis_im_text"),
     "geheimnis_im_text: Der Text sieht nach einem Schlüssel aus und wurde nicht zugestellt. Schick keine Zugangsdaten per Nachricht."),
)


def fester_text(status: int, rumpf: Any) -> str:
    """Grund einer Absage aus `error`, `code` oder `detail`, ohne ein Wort aus der Antwort selbst."""
    d = rumpf if isinstance(rumpf, dict) else {}
    detail = d.get("detail")
    innen = detail if isinstance(detail, dict) else {}
    for feld in (d.get("code"), d.get("error"), innen.get("error"), detail):
        for muster, text in _GRUENDE:
            if isinstance(feld, str) and muster.match(feld):
                return text
    return f"abgelehnt: Die cloud-api hat die Nachricht nicht angenommen (HTTP {status})."
