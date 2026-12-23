"""Mails ohne Entwurfskarte aus einem privaten Postfach (#8322, Anlass #8319).

Die Werkzeuge rufen `/api/v1/selbstversand/{quelle}` von comm-api mit dem JWT des aufrufenden Agenten auf. comm-api prueft
alles selbst: Regel am Postfach, Agent, Tagesmenge, Sperrliste, Ruecklaeufer. Hier wird nur weitergereicht.
"""
from typing import Any, Awaitable, Callable, Dict, Optional
from urllib.parse import quote

Transport = Callable[..., Awaitable[Any]]
API = "/api/v1/selbstversand"
AKTIONEN = ("stand", "sperren", "anhalten", "fortsetzen")


def _pfad(quelle: str) -> str:
    s = str(quelle or "").strip()
    if not s:
        raise ValueError("quelle angeben (Kennung des Postfachs)")
    return f"{API}/{quote(s, safe='')}"


def register_selbstversand_tools(mcp, transport: Transport) -> None:
    """Die zwei Werkzeuge auf ``mcp`` anmelden; ``transport(method, path, json_body=…)``."""

    @mcp.tool(name="mail_ohne_karte", description="""Eine Mail ohne Entwurfskarte senden, nur aus einem Postfach, dessen
        Besitzer das für genau dich freigegeben hat (sonst 403 `kein_selbstversand`, dann gilt die Karte). Genau eins von:
        `an`: Erstmail oder Nachfassen an eine Adresse. Zählt zur Tagesmenge, nur Montag bis Freitag in der
        Zeitzone der Postfachregel, je Adresse mit Abstand. Bei einer neuen Adresse `fundstelle` angeben (wo sie veröffentlicht ist).
        `antwort_auf`: Message-ID (`<…@…>`) einer Mail in INBOX. Empfänger ist ihr Absender, der Faden bleibt erhalten.
        Reiner Text, keine Anhänge, keine Storage-Links. Die Antwort nennt `code` und `hint`: 409 `adresse_gesperrt`,
        `angehalten`, `kein_werktag`, `zu_frueh` (mit `fruehestens`); 429 Menge erreicht; 409 `reply_to_abweichend`,
        `automatische_mail`, `absender_nicht_bestaetigt` u. a.: Antwort nur über die Karte. 504 `ausgang_unklar` oder ein
        verlorenes Ergebnis: Die Mail kann angekommen sein. Kläre zuerst den Ausgang: `mail_ohne_karte_regel` (Stand),
        Ordner Gesendet, oder derselbe Aufruf wörtlich noch einmal. Eine Antwort (`antwort_auf`) geht wörtlich gleich nie
        zweimal hinaus, du bekommst ihren Stand (`wiederholt: true` oder 409 `auftrag_offen`). Ein Anschreiben (`an`) nur
        bis zum Ende des Mindestabstands (Vorgabe der Postfachregel, etwa 3 Tage). Danach sendet derselbe Aufruf wirklich
        noch einmal: nur, wenn du bewusst nachfassen willst.
        Umgeh keine Absage.
        Geld, Verträge, verbindliche Zusagen und Presse gehören immer auf die Karte; das prüft niemand für dich.""")
    async def mail_ohne_karte(quelle: str, betreff: str, text: str, an: Optional[str] = None,
                              antwort_auf: Optional[str] = None, fundstelle: Optional[str] = None) -> Dict[str, Any]:
        if bool((an or "").strip()) == bool((antwort_auf or "").strip()):
            raise ValueError("genau eins von an und antwort_auf angeben")
        koerper = {"betreff": betreff, "text": text, "an": an, "antwort_auf": antwort_auf, "fundstelle": fundstelle}
        return await transport("POST", f"{_pfad(quelle)}/mails",
                               json_body={k: v for k, v in koerper.items() if v is not None})

    @mcp.tool(name="mail_ohne_karte_regel", description="""Stand und Bremse des Versands ohne Karte.
        `aktion="stand"`: heutige Mengen, Rückläufer, Halt, gesperrte Adressen.
        `aktion="sperren"` mit `adresse` und `grund`: Dorthin geht nichts mehr ohne Karte, auch keine Antwort. Mach das
        sofort, wenn jemand keine Post will. Entsperren gibt es nicht.
        `aktion="anhalten"` mit `grund`: Der ganze Versand ruht, etwa nach einer Beschwerde.
        `aktion="fortsetzen"` mit `grund`: weiter, wenn die Ursache behoben ist. Hat der Besitzer angehalten, geht das nur
        in einem Zug, den er selbst begonnen hat (403 `vom_besitzer_angehalten`).""")
    async def mail_ohne_karte_regel(quelle: str, aktion: str = "stand", adresse: Optional[str] = None,
                                    grund: Optional[str] = None) -> Dict[str, Any]:
        if aktion not in AKTIONEN:
            raise ValueError(f"aktion: {', '.join(AKTIONEN)}")
        if aktion == "stand":
            return await transport("GET", _pfad(quelle))
        koerper = {"grund": grund or ""}
        if aktion == "sperren":
            koerper["adresse"] = adresse or ""
        return await transport("POST", f"{_pfad(quelle)}/{aktion}", json_body=koerper)
