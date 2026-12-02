"""Werkzeuge in `tools/list` nur Aufrufern mit einem bestimmten Recht zeigen (#4809).

Keine Schranke: Ein Aufruf eines ausgeblendeten Werkzeugs geht wie jeder andere nach oben, und dort wird
entschieden. Es geht nur darum, Beschreibungen, die nur wenige Agenten brauchen, nicht in den Kontext jedes
Agenten zu legen.

FastMCP meldet beim Anlegen `self._mcp_server.list_tools()(self.list_tools)` an (mcp 1.21 und 1.26). Hier wird
derselbe Low-Level-Handler neu angemeldet: Er ruft `FastMCP.list_tools` und nimmt die Werkzeuge heraus, deren
Recht der Aufrufer nicht wörtlich trägt. Die Liste von FastMCP selbst (`_tool_manager`, `/health`) bleibt
vollständig.

Der Low-Level-Server hält einen `_tool_cache` für alle Aufrufer. Fehlt ein Werkzeug darin, lädt er im Kontext
des laufenden Aufrufers nach; fehlt es dann noch, ruft er es ohne Prüfung des Schemas (Warnung „not listed, no
validation“). Falsche Antworten entstehen dadurch nicht.
"""
from typing import Callable, Iterable, List, Tuple

_REGELN = "_werkzeug_sichtbarkeit_regeln"

Regel = Tuple[frozenset, frozenset, Callable[[], Iterable[str]]]


def nur_sichtbar_mit(mcp, werkzeuge: Iterable[str], rechte: Iterable[str],
                     rechte_des_aufrufers: Callable[[], Iterable[str]]) -> None:
    """Blendet `werkzeuge` in `tools/list` von `mcp` aus, wenn `rechte_des_aufrufers()` keines der `rechte`
    wörtlich enthält. Platzhalter wie `*` zählen nicht. Mehrere Aufrufe je Server gelten nebeneinander.

    Wirft ValueError, wenn ein genanntes Werkzeug nicht angemeldet ist: Ein Tippfehler bliebe sonst still sichtbar.
    """
    verborgen, noetig = frozenset(werkzeuge), frozenset(rechte)
    if not verborgen or not noetig:
        raise ValueError("werkzeuge und rechte duerfen nicht leer sein")
    angemeldet = {t.name for t in mcp._tool_manager.list_tools()}
    fehlt = sorted(verborgen - angemeldet)
    if fehlt:
        raise ValueError(f"nicht angemeldete Werkzeuge: {', '.join(fehlt)}")

    regeln: List[Regel] = getattr(mcp, _REGELN, None)
    if regeln is None:
        regeln = []
        setattr(mcp, _REGELN, regeln)
        vollstaendig = mcp.list_tools

        async def gefiltert():
            tools = await vollstaendig()
            weg = set()
            for namen, rechte_noetig, quelle in regeln:
                if not rechte_noetig & set(quelle() or ()):
                    weg |= namen
            return [t for t in tools if t.name not in weg]

        mcp._mcp_server.list_tools()(gefiltert)
    regeln.append((verborgen, noetig, rechte_des_aufrufers))
