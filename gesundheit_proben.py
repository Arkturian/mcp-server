"""Deutung der Gesundheitsproben des Gateways (#4826).

`/health` probt jeden gemounteten Upstream (server._health_probes). Eine Probe
liefert ihr Ergebnis oder wirft. Fuer Teile, die nicht jede Instanz hat, kann sie
ausdruecklich NICHT_EINGERICHTET liefern: Dann laesst health() sie aus, statt sie
als Fehler zu zaehlen. Ob ein Teil eingerichtet ist, sagt der Dienst selbst, nie
der Gateway.
"""
from __future__ import annotations

from typing import Any


class _NichtEingerichtet:
    """Marker: der Dienst meldet den Teil als nicht eingerichtet. Bewusst nicht None,
    damit eine leere Antwort eines anderen Dienstes nicht aus der Liste faellt."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "NICHT_EINGERICHTET"


NICHT_EINGERICHTET = _NichtEingerichtet()


def wissensgraph_urteil(antwort: Any) -> Any:
    """Antwort von storage-api `GET /storage/kg/health` deuten.

    Vertrag der storage-api (0686665, #4830): ohne OPENAI_API_KEY
    `openai_configured: false`, der Speicher selbst ist unberuehrt. Dann ist der
    Wissensgraph auf dieser Instanz nicht eingerichtet. Sonst zaehlt nur
    `status == "healthy"`; alles andere, auch eine Antwort ohne das Feld, ist ein
    Fehler.
    """
    if isinstance(antwort, dict) and antwort.get("openai_configured") is False:
        return NICHT_EINGERICHTET
    status = antwort.get("status") if isinstance(antwort, dict) else None
    if status != "healthy":
        raise RuntimeError(f"wissensgraph_{status or 'ohne_status'}")
    return antwort
