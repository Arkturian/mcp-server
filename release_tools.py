"""release_tools.py - #6130 Teil 2 (Beitrag 7161, Hebel 3): `release_stand` statt Nachfrage bei Cloud-release.

„Ist PR X draussen?“, „Wann hat cerne Y?“ kostete je Frage einen teuren Zug bei Cloud-release. Dieses Werkzeug liest
denselben Stand deterministisch und ohne KI aus der cloud-api (`GET /api/release/auslieferung`, Index des
Takt-Berichts): auf main mit welchem Takt, am Kern seit wann, je Kundeninstanz seit wann bzw. rot.

Wer lesen darf, entscheidet die cloud-api (nur der Betreiber-Mandant, sonst 403). Fehlt der Index, antwortet sie
`{"stand": "unbekannt", "grund": ...}`. Dieses Modul prueft nur die Frage (genau eines von pr, issue, sha).

Einbinden in server.py (cloud-MCP), neben register_zeit_tools:
    from release_tools import register_release_tools
    register_release_tools(cloud_mcp, call_cloud_api)
"""
from __future__ import annotations

import re
from typing import Any, Awaitable, Callable

Transport = Callable[..., Awaitable[Any]]
_SHA = re.compile(r"[0-9a-f]{7,40}")


def frage(pr: int = 0, issue: int = 0, sha: str = "") -> dict:
    """Die Abfrage fuer die cloud-api oder ValueError mit Grund."""
    params: dict = {}
    if pr:
        params["pr"] = int(pr)
    if issue:
        params["issue"] = int(issue)
    sha = (sha or "").strip().lower()
    if sha:
        if not _SHA.fullmatch(sha):
            raise ValueError("sha: 7 bis 40 Zeichen hex")
        params["sha"] = sha
    if len(params) != 1 or any(isinstance(v, int) and v < 1 for v in params.values()):
        raise ValueError("genau eines von pr, issue, sha")
    return params


def register_release_tools(mcp, transport: Transport) -> None:
    """``transport(method, path, params=?, timeout=?)`` ruft cloud-api mit dem JWT des Aufrufers."""

    @mcp.tool(
        name="release_stand",
        description=(
            "Wo ist ein PR der cloud-api ausgeliefert? Statt Cloud-release zu fragen (#6130). Genau eines: "
            "`pr` (Nummer), `issue` (Eigner-Issue) oder `sha` (7-40 hex, Kopf oder main). Liefert aus dem Index des "
            "Takt-Berichts je PR: issue, kopf, takt (Lauf), tag (R…), main, kern_seit (UTC) und `instanzen` je "
            "Kundeninstanz mit ergebnis (ok/fehler), seit (UTC), lauf, manifest. `stand`: bekannt, nicht_gefunden "
            "(noch nicht ausgerollt oder aelter als 14 Tage) oder unbekannt mit `grund` (Index fehlt bzw. kaputt). "
            "Nur fuer den Betreiber-Mandanten, sonst 403. Deterministisch, ohne KI."
        ),
    )
    async def release_stand(pr: int = 0, issue: int = 0, sha: str = "") -> Any:
        try:
            params = frage(pr, issue, sha)
        except ValueError as e:
            return {"error": "frage", "meldung": str(e)}
        return await transport("GET", "/api/release/auslieferung", params=params, timeout=30)
