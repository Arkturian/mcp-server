"""Schnappschuss der Config-API fuer den MCP-Gateway lesen (#4378).

Die Config-API legt ihn als `schnappschuss-mcp-gateway.json` in den Ordner
`MCP_CONFIG_FAKTEN_DIR` (Vorgabe `/var/lib/mcp-server/config-fakten`, neben den
anderen Daten des Dienstes), Form
`{"format": 1, "dienst": "mcp-gateway", "werte": {<schluessel>: <wert>}}`
(Config 6c7592bf, Lieferung wie bei der comm-api). Zur Laufzeit wird nichts
gesetzt, geaendert wird das Soll in der Config-API.

Gleiche Regeln wie der Leser der comm-api und der cloud-api: neu gelesen wird
nur, wenn sich `stat` der Datei aendert. Eine fehlende, unlesbare oder fremde
Datei gilt als "kein Schnappschuss", mit einer Zeile im Log je Zustand. Dann
gelten die bisherigen Variablen der `.env`.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger("mcp-auth")

DATEI = "schnappschuss-mcp-gateway.json"
DIENST = "mcp-gateway"
ORDNER_VORGABE = "/var/lib/mcp-server/config-fakten"


def standard_pfad() -> Path:
    """`<MCP_CONFIG_FAKTEN_DIR>/schnappschuss-mcp-gateway.json`."""
    ordner = (os.getenv("MCP_CONFIG_FAKTEN_DIR") or "").strip() or ORDNER_VORGABE
    return Path(ordner) / DATEI


class SchnappschussLeser:
    """Liest die Werte des Schnappschusses, neu nur bei geaendertem `stat`."""

    def __init__(self, pfad: Callable[[], Optional[Path]] = standard_pfad):
        self._pfad = pfad
        self._sperre = threading.Lock()
        self._schluessel: Optional[tuple] = None
        self._werte: Optional[dict] = None
        self._gemeldet: set = set()

    def einmal(self, art: str, text: str, *args) -> None:
        """Eine Warnung je Zustand, nicht bei jeder Anfrage."""
        with self._sperre:
            if art in self._gemeldet:
                return
            if len(self._gemeldet) > 1000:      # Zustaende wechseln mit jeder Lieferung (Cloud-Security 15229, K1)
                self._gemeldet.clear()
            self._gemeldet.add(art)
        logger.warning(text, *args)

    def stand(self) -> Optional[tuple]:
        """Kennung des zuletzt gelesenen Zustands der Datei (fuer `einmal`)."""
        with self._sperre:
            return self._schluessel

    def werte(self) -> Optional[dict]:
        """Die Werte, oder None (keine Datei, unlesbar, fremd)."""
        p = self._pfad()
        if p is None:
            return None
        try:
            st = p.stat()
            schluessel = (str(p), st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            schluessel = (str(p), None, None, None)
        with self._sperre:
            if self._schluessel == schluessel:
                return self._werte
        w = None
        if schluessel[1] is not None:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                self.einmal(f"kaputt:{schluessel}", "Schnappschuss %s nicht lesbar (%s), gilt als fehlend",
                            p.name, type(exc).__name__)
            else:
                if not isinstance(d, dict) or d.get("format") != 1 or not isinstance(d.get("werte"), dict):
                    self.einmal(f"form:{schluessel}", "Schnappschuss %s nicht im Format 1, gilt als fehlend",
                                p.name)
                elif d.get("dienst") not in (None, DIENST):
                    self.einmal(f"dienst:{schluessel}", "Schnappschuss %s ist fuer %r, nicht %s, gilt als fehlend",
                                p.name, str(d.get("dienst"))[:40], DIENST)
                else:
                    w = d["werte"]
        else:
            self.einmal(f"fehlt:{p}", "Kein Schnappschuss der Config-API unter %s, es gelten die Variablen", p)
        with self._sperre:
            self._schluessel, self._werte = schluessel, w
        return w
