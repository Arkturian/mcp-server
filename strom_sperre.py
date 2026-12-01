"""strom_sperre.py - Zustandslose MCP-Server bieten keinen GET-Strom (#4646).

Ein `GET /<server>/` oeffnete auch bei `stateless_http=True` einen SSE-Strom: mcp 1.21 legt im zustandslosen
Modus je Anfrage einen eigenen Transport mit eigener Serveraufgabe an (`_handle_stateless_request`). Kein anderer
Aufruf erreicht diesen Strom, er traegt also nie eine Nachricht. Er hielt nur eine Verbindung und zwei Aufgaben:
am Hub ~2000 Dauerverbindungen (01.12.2026), 1657 abgebrochene Aufgaben bei jedem Stopp, und nach jedem Rollout
bauten alle Clients ihre Stroeme gleichzeitig neu auf (1132 GET in 2 min nach 16:02Z), jeder Neuaufbau mit einem
Aufruf des headersHelpers (#4645).

Nach der MCP-Spezifikation (Streamable HTTP) heisst 405 auf GET "der Server bietet keinen Strom"; der Client
arbeitet ohne weiter. So antworten schon die Durchreiche ueber ihrer Stromgrenze (#4180) und das Auth-Tor bei
einem GET ohne Token (#2893). POST und DELETE gehen unveraendert durch.
"""
from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

ERLAUBT = "POST, DELETE"
GRUND = "zustandslos_ohne_strom"


class OhneGetStrom:
    """ASGI-Huelle um die App eines zustandslosen MCP-Servers: GET bekommt 405 mit `Allow`, alles andere geht an
    die App. Nur fuer zustandslose Server: Ein Server mit Sitzungen braucht seinen Strom fuer Nachrichten an den
    Client."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") == "http" and scope.get("method") == "GET":
            antwort = JSONResponse({"error": "Method Not Allowed", "grund": GRUND}, status_code=405,
                                   headers={"Allow": ERLAUBT})
            await antwort(scope, receive, send)
            return
        await self.app(scope, receive, send)
