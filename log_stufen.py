"""#4647: Fremde Bibliotheken schreiben ins Journal des Gateways nur noch Warnungen und Fehler.

Am Hub kamen 146 von 309 MB Journal am Tag vom Gateway (Cloud-Operator, Kommentar 40290 an #4647, 148k Zeilen in 24 h),
fast alles INFO-Zeilen fremder Logger:
- `mcp.server.streamable_http`: `Terminating session: None` nach jeder zustandslosen Anfrage,
- `mcp.server.lowlevel.server`: `Processing request of type ListTools…` bzw. ListResources und ListPrompts,
- `httpx`: `HTTP Request: GET …` je ausgehender Anfrage, vor allem die Health-Abrufe.

`einrichten()` setzt diese Logger auf WARNING. Die eigenen Logger (`arkturian-mcp`, `mcp-auth`, `mcp-aufrufe`,
`mcp-passthrough`) erben weiter INFO vom Wurzel-Logger. Die Stufen bleiben stehen: `FastMCP(log_level=…)` ruft nur
`logging.basicConfig` auf, das bei vorhandenen Handlern nichts tut und benannte Logger nicht anfasst, und uvicorn richtet
nur seine eigenen Logger ein. Die Maske aus `log_schutz` (#5843) gilt weiter für alles, was httpx noch schreibt.
"""
from __future__ import annotations

import logging

LEISE = (
    "httpx",
    "mcp.server.lowlevel.server",
    "mcp.server.streamable_http",
    "mcp.server.streamable_http_manager",
)


def einrichten(stufe: int = logging.WARNING) -> None:
    """Setzt die Logger aus `LEISE` auf `stufe`. Mehrfacher Aufruf ändert nichts weiter."""
    for name in LEISE:
        logging.getLogger(name).setLevel(stufe)
