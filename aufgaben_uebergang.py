"""Stufe B des Aufgabenmodells (Projekt 43, Paket 6725/I7): `sections_patch` auf einem Aufgaben-Abschnitt.

Seit Vertrag 6736 liegen Stand, Warten und Zuständigkeit von Paketen und Aufgaben in der project-api; der
`task`-Abschnitt im Beitrag ist ihr Spiegel. In Stufe B arbeitet `sections_patch` dort unverändert weiter, die
Antwort trägt aber den Hinweis auf `paket_status`, und eine Warnzeile mit fester Marke wird geschrieben. Die
Zeilen sind der Messwert für I12 und I12a („48 h ohne Warnung“, danach sperrt I12 den Weg).

Gezählt wird nur ein Abschnitt, der zu einer Aufgabe der project-api gehört: ein `task` mit `aufgabe_id`
(Spiegel einer Menschenaufgabe) oder `planschluessel` (Paket aus einem Plan). Andere `task`-Abschnitte in
gewöhnlichen Collab-Beiträgen haben keine Aufgabe und lösen nichts aus.
"""

import logging
from typing import Any, Dict, List, Optional

MARKE = "stufe_b_sections_patch"
FELDER = ("status", "wartet_auf", "wartet_was", "wartet_kurz", "assignee")
AUFGABEN_MERKMALE = ("aufgabe_id", "planschluessel")
HINWEIS = (
    "Stand, Warten und Übergabe dieses Abschnitts gehören der project-api (Projekt 43, Vertrag 6736): bitte "
    "`paket_status(post_id, section_id, …)` statt `sections_patch`. Dieser Weg geht in Stufe B noch und wird "
    "später gesperrt (I12)."
)

logger = logging.getLogger("aufgaben-uebergang")


def betroffene_felder(status: Optional[str], attrs: Optional[Dict[str, Any]]) -> List[str]:
    """Die Felder des Aufrufs, die der project-api gehören, in fester Reihenfolge."""
    genannt = set((attrs or {}).keys())
    if status is not None:
        genannt.add("status")
    return [f for f in FELDER if f in genannt]


def ist_aufgaben_abschnitt(abschnitt: Any) -> bool:
    """`task`-Abschnitt, den die project-api als Spiegel einer Aufgabe oder eines Pakets führt."""
    if not isinstance(abschnitt, dict) or abschnitt.get("type") != "task":
        return False
    attrs = abschnitt.get("attrs")
    return isinstance(attrs, dict) and any(str(attrs.get(m) or "").strip() for m in AUFGABEN_MERKMALE)


def pruefen(ergebnis: Any, *, agent: str, post_id: int, section_id: str, status: Optional[str],
            attrs: Optional[Dict[str, Any]]) -> Any:
    """Gibt die Antwort von `sections_patch` zurück; bei einem Aufgaben-Abschnitt mit Hinweis und Warnzeile."""
    felder = betroffene_felder(status, attrs)
    if not felder or not ist_aufgaben_abschnitt(ergebnis):
        return ergebnis
    logger.warning("%s agent=%s post=%s section=%s felder=%s", MARKE, agent or "-", post_id, section_id,
                   ",".join(felder))
    return {**ergebnis, "hinweis": HINWEIS}
