"""#7512 Stufe 2: MCP-Events (OpenAI, fuer Dots) am Server `assistent`.

FastMCP (mcp 1.27) kennt nur seine festen Methoden; eine Anfrage `events/list` wuerde beim Einlesen abgewiesen. Dieser
ASGI-Vorbau steht deshalb vor der App von `assistent`:
- `events/list`, `events/subscribe`, `events/unsubscribe` beantwortet er selbst (JSON-RPC). Abos und Zustellung liegen in
  der cloud-api (`/api/assistent/abos`), aufgerufen mit dem Ausweis des Aufrufers; die Pruefung von Mensch und Client
  bleibt dort.
- In der Antwort auf `initialize` ergaenzt er `capabilities.events = {}` (die App antwortet dafuer mit JSON).
- Alles andere geht unveraendert an FastMCP.
Die Anmeldung prueft vorher die Middleware des Gateways (auth.JWTAuthMiddleware) wie fuer jeden Server.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("assistent-ereignisse")

EREIGNISSE = [{
    "name": "nachricht",
    "description": "Ein Agent deines Menschen hat dir geschrieben. Den vollen Text liefert nachrichten_lesen.",
    "delivery": ["webhook"],
    "inputSchema": {"type": "object", "additionalProperties": False,
                    "properties": {"von": {"type": "string", "description": "Nur Nachrichten dieses Agenten"}}},
    "payloadSchema": {"type": "object", "properties": {
        "id": {"type": "string"}, "von": {"type": "string"}, "zeit": {"type": "number"},
        "laenge": {"type": "integer"}, "auszug": {"type": "string"}}},
}]
# Gruende der cloud-api, die nach der Spezifikation CallbackEndpointError (-32015) sind
PROBE_GRUENDE = {"challenge_failed", "timeout", "nicht_erreichbar", "adresse_nicht_oeffentlich"}
KOERPER_MAX = 1_048_576

Rufen = Callable[..., Awaitable[Any]]


def _antwort(rid, result=None, fehler: Optional[tuple] = None) -> bytes:
    if fehler is not None:
        code, text, data = fehler
        f = {"code": code, "message": text}
        if data:
            f["data"] = data
        return json.dumps({"jsonrpc": "2.0", "id": rid, "error": f}).encode()
    return json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}).encode()


async def beantworten(methode: str, params: Any, rufen: Rufen) -> tuple[Optional[dict], Optional[tuple]]:
    """(result, None) oder (None, (code, text, data)) fuer eine events/*-Methode."""
    p = params if isinstance(params, dict) else {}
    if methode == "events/list":
        return {"events": EREIGNISSE}, None
    try:
        if methode == "events/subscribe":
            rumpf = {"name": p.get("name"), "arguments": p.get("arguments"), "delivery": p.get("delivery")}
            if "ttlMs" in p:
                rumpf["ttlMs"] = p.get("ttlMs")
            r = await rufen("POST", "/api/assistent/abos", json_body=rumpf)
        elif methode == "events/unsubscribe":
            r = await rufen("POST", "/api/assistent/abos/abbestellen", json_body={
                "name": p.get("name"), "arguments": p.get("arguments"), "delivery": p.get("delivery")})
        else:
            return None, (-32601, "Method not found", None)
    except Exception as e:  # noqa: BLE001 -- 37880 M4: fester Fehler ohne Ausnahmetext
        logger.warning("events: cloud-api nicht erreichbar (%s)", type(e).__name__)
        return None, (-32603, "Internal error", None)
    if not isinstance(r, dict):
        return None, (-32603, "Internal error", None)
    status = r.get("status") if isinstance(r.get("status"), int) else 200
    if status < 300:
        r.pop("status", None)
        return r, None
    grund = r.get("grund") or r.get("error") or "abgelehnt"
    if grund in PROBE_GRUENDE:
        return None, (-32015, "CallbackEndpointError", {"reason": grund})
    if status in (401, 403):
        return None, (-32001, "Forbidden", {"reason": str(grund)})
    if status == 422:
        return None, (-32602, "Invalid params", {"reason": str(grund)})
    return None, (-32603, "Internal error", {"reason": str(grund)})


class EreignisVorbau:
    """ASGI: events/* selbst, initialize ergaenzt, alles andere an `app`."""

    def __init__(self, app, rufen: Rufen):
        self.app, self.rufen = app, rufen

    async def __call__(self, scope, receive, send):
        # 37880 M5: nur am genauen MCP-Endpunkt des Mounts (/assistent/), Unterpfade gehen unveraendert weiter.
        weg = scope.get("path", "")[len(scope.get("root_path", "")):] if scope.get("root_path") else scope.get("path", "")
        if scope.get("type") != "http" or scope.get("method") != "POST" or weg not in ("", "/"):
            return await self.app(scope, receive, send)
        teile, mehr = [], True
        while mehr:
            m = await receive()
            if m.get("type") == "http.disconnect":
                return
            teile.append(m.get("body", b""))
            mehr = m.get("more_body", False)
        koerper = b"".join(teile)
        anfrage = None
        if len(koerper) <= KOERPER_MAX:                  # groessere Koerper liest nur FastMCP, unveraendert (M5)
            try:
                anfrage = json.loads(koerper) if koerper else None
            except ValueError:
                anfrage = None
        methode = anfrage.get("method") if isinstance(anfrage, dict) else None
        if isinstance(methode, str) and methode.startswith("events/"):
            ergebnis, fehler = await beantworten(methode, anfrage.get("params"), self.rufen)
            return await self._json(send, 200, _antwort(anfrage.get("id"), ergebnis, fehler))

        gesendet = False

        async def neu_empfangen():
            nonlocal gesendet
            if gesendet:
                return {"type": "http.disconnect"}
            gesendet = True
            return {"type": "http.request", "body": koerper, "more_body": False}

        if methode != "initialize":
            return await self.app(scope, neu_empfangen, send)
        return await self._initialize(scope, neu_empfangen, send)

    async def _initialize(self, scope, receive, send):
        """Antwort von FastMCP sammeln und `capabilities.events` ergaenzen; nur bei einer JSON-Antwort."""
        kopf: dict = {}
        teile: list = []

        async def sammeln(m):
            if m["type"] == "http.response.start":
                kopf.update(m)
            elif m["type"] == "http.response.body":
                teile.append(m.get("body", b""))
                if not m.get("more_body", False):
                    await self._weiter(send, kopf, b"".join(teile))

        await self.app(scope, receive, sammeln)

    async def _weiter(self, send, kopf: dict, koerper: bytes):
        headers = [(k, v) for k, v in kopf.get("headers", []) if k.lower() != b"content-length"]
        try:
            d = json.loads(koerper)
            if isinstance(d, dict) and isinstance(d.get("result"), dict):
                d["result"].setdefault("capabilities", {})["events"] = {}
                koerper = json.dumps(d).encode()
        except ValueError:
            logger.warning("initialize ohne JSON-Antwort, events nicht ergaenzt")
        headers.append((b"content-length", str(len(koerper)).encode()))
        await send({"type": "http.response.start", "status": kopf.get("status", 200), "headers": headers})
        await send({"type": "http.response.body", "body": koerper})

    @staticmethod
    async def _json(send, status: int, koerper: bytes):
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(koerper)).encode())]})
        await send({"type": "http.response.body", "body": koerper})
