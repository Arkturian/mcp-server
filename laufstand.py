"""Commit des laufenden Releases für `GET /` (#5382).

`agentos-python-release` legt `.deployed-commit` in das Release und prüft nach dem Neustart, ob `GET /` genau diesen
Commit nennt. Gelesen wird einmal beim Start: Die Antwort beschreibt den Prozess, nicht den Ordner. Ohne die Datei
(Entwicklung, Tests, ältere Kundeninstanz) ist der Wert None, nie geraten.
"""
import re
from pathlib import Path
from typing import Optional

WURZEL = Path(__file__).resolve().parent


def lies_commit(wurzel: Path = WURZEL) -> Optional[str]:
    try:
        wert = (wurzel / ".deployed-commit").read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return wert if re.fullmatch(r"[0-9a-f]{40}", wert) else None


COMMIT = lies_commit()
