"""
auth.py — JWT authentication and RBAC permission checking for MCP Server.

Validates agent tokens issued by Auth-API (RS256 JWTs).
Checks permissions before tool execution based on the agent's role.

Flow:
  1. Agent sends request with Authorization: Bearer <jwt>
  2. Middleware validates JWT signature against Auth-API public key
  3. Extracts agent identity (name, role, department, permissions)
  4. Before tool execution, checks if agent has mcp:<server>:<tool> permission
  5. Propagates agent context to backend API calls via X-Agent-* headers

Configuration:
  AUTH_API_ISSUER     — iss der auth-api (Vorgabe auth-api.arkturian.com, ohne https://)
  AUTH_API_JWKS_URL   — JWKS endpoint (default: https://auth-api.arkturian.com/api/v1/auth/.well-known/jwks.json);
                        der Widerruf (revoked-agent-jtis) liegt daneben. Gilt, solange
                        MCP_JWT_BASE_URL leer ist.
  MCP_JWT_BASE_URL    — Abrufadresse der auth-api fuer JWKS und Widerruf (agentos_jwt, #3161);
                        auf arkturian http://localhost:8050.
  MCP_JWT_STATE_DIR   — Widerrufszustand des Pruefmoduls (Vorgabe /var/lib/mcp-server/agentos_jwt,
                        0700/0600). Pflicht, weil Agenten- und Dienst-Tokens angenommen werden.
  AUTH_REQUIRE_JWT    — If "true", reject requests without JWT (default: "true", fail-closed).
                        Mit dem Kopf X-AgentOS-Weg (oeffentlicher Weg /svc/mcp/, #5096) gilt der strenge
                        Modus immer, ohne Ausnahmen fuer PUBLIC_PATHS und den Handshake.
  MCP_ERLAUBTE_AUD    — OAuth-Zielgruppen (genaue client_ids, kommagetrennt), die das
                        Gateway als oauth_access annimmt (#2976, #3161). Jedes andere aud gibt
                        401, auch bei leerer Liste: dann gelten nur Tokens ohne aud.
  MCP_ASSISTENT_AUD   — #7512: client_ids persoenlicher Assistenten (Dot in ChatGPT). Ihre Tokens gelten nur
                        am Server `assistent`, und `assistent` nimmt nur sie an. Nie zugleich in
                        MCP_ERLAUBTE_AUD (dann gilt der Eintrag nicht). Nur für alte Ausweise ohne Bindung (#7539).
  MCP_SUPERADMIN_OHNE_SCOPE — Uebergang (B) bis OBO (#3004): "an" (Vorgabe) liest fuer einen
                        Connector aus MCP_ERLAUBTE_AUD ohne mcp:-Scope is_superadmin aus dem
                        gepruften Token; "aus": Superadmin nur nach dem Pruefmodul.
  REVOKED_AGENT_JTIS  — Notnagel: zusaetzlich gesperrte jti, kommagetrennt.
"""

from __future__ import annotations

import contextvars
import logging
import os
from functools import lru_cache
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import json as _json

import jwt
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

import config_schnappschuss

# ContextVars holding the current caller's identity for the duration of a
# single MCP request. FastMCP tool functions don't get the Request object
# directly, but ContextVars propagate through asyncio.copy_context() across
# every task spawned during the request, so tools can read these to forward
# the caller's JWT to upstream APIs (content-api, auth-api, etc.).
#
# JWTAuthMiddleware sets them; tools read via current_caller_jwt() etc.
_current_jwt: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_caller_jwt", default=""
)
_current_agent_name: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_caller_agent", default=""
)
# Nur fuer Tokens mit type=agent gesetzt. Ein Benutzer-Token traegt im
# Namensfeld seinen sub, das ist kein Agent (Storage-Freigabe-Scope, #5250).
_current_is_agent: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "current_caller_is_agent", default=False
)
# Nur fuer gepruefte Tokens mit is_superadmin=true (Betreiber). Ohne diese
# Markierung schraenkt das Gateway Storage-Aufrufe eines Nicht-Agenten ein (#3138).
_current_is_superadmin: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "current_caller_is_superadmin", default=False
)


# #3329 (Storage df15d25a): Mandanten des geprueften Aufrufers fuer storage-api
# (X-Grant-Scope-Tenants), damit die Grant-Einschraenkung personal- und
# intern-Objekte des eigenen Mandanten erkennt. Nur aus dem geprueften JWT.
_current_tenants: contextvars.ContextVar[tuple] = contextvars.ContextVar(
    "current_caller_tenants", default=()
)
MANDANT_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
MANDANTEN_MAX = 100

# #3811: Heimat-Mandant des geprueften Aufrufers, genau der `tenant`-Claim
# (bei Agenten agents.tenant_id, laut AuthAPI immer ein einzelner Wert). Geht
# als X-Caller-Tenant an storage-api, die damit Uploads nach Herkunft markiert.
# Nie `tenant_ids` (die bringt die Mandanten des Besitzers mit).
_current_home_tenant: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_caller_home_tenant", default=""
)


# 6701/I10: Claim `privat` des geprueften Aufrufers (Konto privat, beim Ausstellen gesetzt). Nur ein Hinweis in eine
# Richtung: true zaehlt sofort, false prueft privat_agent live nach (das Token gilt ein Jahr).
_current_privat_claim: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "current_caller_privat_claim", default=False
)


def current_caller_privat_claim() -> bool:
    """True, wenn das gepruefte JWT des Aufrufers `privat: true` traegt."""
    return _current_privat_claim.get()


# #4969: E-Mail des Menschen hinter dem Aufruf (Login, OAuth-Connector wie
# ChatGPT, delegiertes Token). Agenten und Dienste haben keine. storage-api
# bindet damit Uploads an den Menschen (X-Caller-Person).
_MENSCH_TYPEN = ("user", "oauth_access", "delegated")
_EMAIL_RE = re.compile(r"^[^@\s,;]{1,200}@[^@\s,;]{1,118}$")
_current_person: contextvars.ContextVar[str] = contextvars.ContextVar("current_caller_person", default="")


def person_aus_claims(claims: dict) -> str:
    """Kleingeschriebene E-Mail eines Menschen-Tokens, sonst ""."""
    if claims.get("type") not in _MENSCH_TYPEN:
        return ""
    email = str(claims.get("email") or "").strip().lower()
    return email if _EMAIL_RE.match(email) else ""


def current_caller_person() -> str:
    """E-Mail des geprueften Menschen hinter dem Aufruf (person_aus_claims), sonst ""."""
    return _current_person.get()


# #6052 (#5585): Besitzer eines Agenten, fuer X-Caller-Person an storage. Nur aus
# `owner_id` des Agenten, aufgeloest von der auth-api (Feld `besitzer` im
# Rechte-Abruf), nie aus dem Claim `owner_email` (freier Text, Befund 7138 G8).
# None = in diesem Aufruf noch nicht geladen (besitzer_laden).
_current_besitzer: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "current_caller_besitzer", default=None
)


def current_caller_besitzer() -> str:
    """E-Mail des Besitzers des aufrufenden Agenten, wenn besitzer_laden sie fand, sonst ""."""
    return _current_besitzer.get() or ""


# #4763: KI-Analyse im Storage kostet Geld. Das Gateway sagt storage-api per
# X-Caller-Ki-Analyse, ob der gepruefte Aufrufer sie anfordern darf: mit dem
# Recht storage:ki:analyse (auch ueber einen Platzhalter, der es deckt) oder mit
# einem Recht auf den ganzen Storage-Server (Entscheid AuthAPI 02.12.2026: wer
# heute analysieren kann, behaelt es; gesperrt sind Rollen mit Werkzeugliste).
KI_ANALYSE_RECHT = "storage:ki:analyse"
_KI_SERVER_RECHTE = frozenset({"*", "mcp:*", "mcp:*:*", "mcp:storage:*"})
_current_ki_analyse: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "current_caller_ki_analyse", default=False
)


def ki_analyse_aus_rechten(permissions) -> bool:
    """True, wenn diese Rechte die KI-Analyse im Storage erlauben."""
    return any(str(p) in _KI_SERVER_RECHTE or _match_permission(str(p), KI_ANALYSE_RECHT)
               for p in (permissions or []))


def current_caller_ki_analyse() -> bool:
    """Darf der gepruefte Aufrufer eine KI-Analyse im Storage anfordern?"""
    return _current_ki_analyse.get()


# #4809: Die Rechte aus dem gepruften Token des Aufrufers (_rechte_aus_claims), fuer die Sichtbarkeit
# einzelner Werkzeuge in tools/list (werkzeug_sichtbarkeit). Keine Schranke: entschieden wird oben.
_current_permissions: contextvars.ContextVar[tuple] = contextvars.ContextVar(
    "current_caller_permissions", default=()
)


def current_caller_permissions() -> tuple:
    """Die Rechte des gepruften Aufrufers aus seinem Token; leer ohne Anmeldung."""
    return _current_permissions.get()


def heimat_mandant_aus_claims(claims: dict) -> str:
    """Der `tenant`-Claim, wenn er wie ein Mandant aussieht, sonst ""."""
    t = str(claims.get("tenant") or "").strip()
    return t if MANDANT_RE.match(t) else ""


def current_caller_home_tenant() -> str:
    """Heimat-Mandant des geprueften Aufrufers (heimat_mandant_aus_claims), sonst ""."""
    return _current_home_tenant.get()


def mandanten_aus_claims(claims: dict) -> tuple:
    """Mandanten eines geprueften JWT fuer storage-api, hoechstens MANDANTEN_MAX.

    - Agent (type=agent mit agent_name): der `tenant`-Claim, sonst nichts
      (nicht `tenant_ids`, das die Mandanten des Besitzers mitbringt).
    - Mensch (type user/oauth_access): seine Mitgliedschaften `roles[].tid`. Ein
      Gast-Mandant ist dort keine Mitgliedschaft (auth-api fuehrt ihn getrennt);
      nennt ein Token ihn doch, wird er abgezogen.
    - Alle anderen (Dienst, ohne type): keine.
    Werte ausserhalb `[a-z0-9_-]` werden verworfen, nicht umgeformt."""
    typ = claims.get("type")
    if typ == "agent" and claims.get("agent_name"):
        roh = [claims.get("tenant")]
    elif typ in ("user", "oauth_access"):
        roh = _rollen_mandanten(claims)
    else:
        return ()
    gast = {str(claims.get(k) or "").strip() for k in ("guest_tenant", "guest_tenant_id")} - {""}
    out: list = []
    for t in roh:
        t = str(t or "").strip()
        if t and MANDANT_RE.match(t) and t not in gast and t not in out:
            out.append(t)
    return tuple(out[:MANDANTEN_MAX])


def current_caller_tenants() -> tuple:
    """Mandanten des geprueften Aufrufers (mandanten_aus_claims), sonst ()."""
    return _current_tenants.get()


def current_caller_jwt() -> str:
    """Return the JWT (raw token string) of the agent that made the
    current MCP request, or empty string if anonymous/no auth.
    """
    return _current_jwt.get()


def current_caller_agent_name() -> str:
    """Return the agent_name claim of the current caller, or empty string."""
    return _current_agent_name.get()


def current_caller_verified_agent() -> str:
    """Name des Agenten, wenn das geprüfte JWT ein Agenten-Token ist, sonst ""."""
    return _current_agent_name.get() if _current_is_agent.get() else ""


def current_caller_is_superadmin() -> bool:
    """True, wenn das geprüfte JWT des Aufrufers is_superadmin=true trägt."""
    return _current_is_superadmin.get()

logger = logging.getLogger("mcp-auth")

# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────

AUTH_API_JWKS_URL = os.getenv(
    "AUTH_API_JWKS_URL",
    "https://auth-api.arkturian.com/api/v1/auth/.well-known/jwks.json",
)
AUTH_API_ISSUER = os.getenv("AUTH_API_ISSUER", "auth-api.arkturian.com")
# Fail-closed (Steward/David 2026-08-28, dort #24): mit dem alten Default
# "false" fuehrte JEDER anonyme Aufrufer, der das Gateway erreicht, Werkzeuge
# aus -- verifiziert an einem mutierenden Aufruf, der ein Attribut wirklich
# schrieb, weil der Upstream-Helfer danach auf den Service-Key zurueckfaellt.
# Ein Uebergangs-Default, der Schreibzugriff ohne Identitaet erlaubt, ist die
# falsche Richtung; wer den alten Zustand braucht, setzt ihn ausdruecklich.
AUTH_REQUIRE_JWT = os.getenv("AUTH_REQUIRE_JWT", "true").lower() == "true"

# Paths that don't require auth. /docs und /openapi.json sind seit #2893 aus
# (MCP_DOCS=an schaltet sie ein, dann auch hier offen).
PUBLIC_PATHS = {"/", "/health", "/.well-known/mcp.json"}
if os.getenv("MCP_DOCS", "aus").strip().lower() in ("an", "1", "true", "yes"):
    PUBLIC_PATHS |= {"/docs", "/redoc", "/openapi.json"}

# JSON-RPC-Methoden, die OHNE Anmeldung durchgehen (#2893): nur der Handshake.
# Alles andere -- tools/list, resources/*, prompts/*, andere HTTP-Verben,
# Rumpf ohne JSON -- braucht ein gueltiges JWT mit Recht am Server.
OHNE_ANMELDUNG = {"initialize", "notifications/initialized", "ping"}
# #7463 (Cloud-Operator 1bc75029, entschieden von Cloud-worker a307196a): Claude Code ab 2.1.352 fragt beim Start je
# Server `server/discover`, bevor der headersHelper greift, also ohne Token. Die eingehaengten Server (mcp 1.27) kennen
# die Methode nicht. Das Gateway antwortet darauf selbst wie ein Server ohne diese Methode (JSON-RPC -32601), ohne
# Weiterleitung und ohne jede Angabe. Vorher kam 403, bei einem grossen Neustart Hunderte in einer Minute (Alarm 401/403).
# Nur eine einzelne Anfrage mit id an genau einen eingehaengten Endpunkt, nie auf dem oeffentlichen Weg.
UNBEKANNT_OHNE_ANMELDUNG = "server/discover"
# ReviewCodex 37503 M1: die Endpunkte genau so, wie mount_mcp sie einhaengt (`/<pfad>/`, Gross- und Kleinschreibung wie
# eingehaengt). GATEWAY_SERVER (erster Pfadteil, klein) bleibt der Name fuer die Protokollzeile, nicht dieser Abgleich.
GATEWAY_PFADE: set = set()

# #5096 (Befund Cloud-Operator 04.12., CW2 S1): Kopf, den nginx auf dem oeffentlichen Weg /svc/mcp/ einer Instanz
# fest setzt (`proxy_set_header X-AgentOS-Weg oeffentlich;`, ein Wert des Clients wird ueberschrieben). Mit ihm gelten
# weder PUBLIC_PATHS noch das GET-Praefix /.well-known/ noch OHNE_ANMELDUNG, und der strenge Modus gilt unabhaengig
# von AUTH_REQUIRE_JWT: Von aussen braucht jede Anfrage ausser OPTIONS ein gueltiges JWT. Ohne den Kopf (direkt auf
# 127.0.0.1:8080: require_health, mcp_katalog, Agenten am Ort) bleibt alles wie bisher. Jeder Wert zaehlt: der Kopf
# macht nur strenger, wer ihn selbst setzt, verliert nur die anonymen Wege.
OEFFENTLICH_KOPF = "x-agentos-weg"


def oeffentlicher_weg(request) -> bool:
    """Kam die Anfrage ueber den oeffentlichen Weg der Instanz (#5096)?"""
    return OEFFENTLICH_KOPF in request.headers


# ──────────────────────────────────────────────────────────────
# Agent context (stored in request.state.agent)
# ──────────────────────────────────────────────────────────────

@dataclass
class AgentContext:
    """Identity and permissions of the authenticated agent."""
    name: str = ""
    agent_type: str = ""
    role: str = ""
    department: str = ""
    tenant: str = ""
    # Fail-closed (#2890): ohne Recht kein Recht. Vorher ["*"] -- ein Kontext,
    # dem niemand Rechte zugewiesen hatte, durfte alles.
    permissions: list[str] = field(default_factory=list)
    authenticated: bool = False

    def has_permission(self, required: str) -> bool:
        """Check if this agent has a specific permission."""
        return any(_match_permission(p, required) for p in self.permissions)


def _match_permission(held: str, required: str) -> bool:
    """Wildcard permission matching."""
    if held == "*":
        return True
    held_parts = held.split(":")
    required_parts = required.split(":")
    for i, hp in enumerate(held_parts):
        if hp == "*":
            return True
        if i >= len(required_parts):
            return False
        if hp != required_parts[i]:
            return False
    return len(held_parts) == len(required_parts)


# ──────────────────────────────────────────────────────────────
# JWT-Pruefung: agentos_jwt v1.1.1 (#3161, Teil von #2972/#2970; 1.1.x mit #5620)
# ──────────────────────────────────────────────────────────────
# Vorher stand hier eine eigene Pruefung: JWKS je kid mit Rueckfall auf den einzigen
# Schluessel bei Tokens ohne kid, eigener Abruf der Widerrufsliste (revoked-agent-jtis,
# min_agent_iat) mit eigenem Zustand, aud-Tor in _token_abweisen, verify_aud=False.
# Jetzt das gemeinsame Pruefmodul der auth-api, von Cloud-Security abgenommen (#2987,
# Kommentar 8827): vendort als agentos_jwt.py, Tag jwt-v1.1.1 (33078a4, #5620, CW2 22781; vorher jwt-v1.0.1
# 225a7e7), sha256 c5efe8a25d9e89740dc0fefa7547ccc8b30835f951863e81b71f6a5eb4239963
# (tests/test_agentos_jwt_3161.py prueft die Summe). Es prueft:
#   - Signatur nur RS256, Schluessel nur nach kid (ohne kid: abgewiesen), JWKS
#     hoechstens 300 s alt, unbekannter kid laedt einmal nach (hoechstens alle 10 s);
#   - Klasse (type) und aud je Klasse, seltsame Claim-Formen als `malformed` (401);
#   - Widerruf fuer agent/service: jti-Liste, min_agent_iat, owner_min_iat, Zustand in
#     MCP_JWT_STATE_DIR (ein Fehlschlag beim Abruf loescht ihn nie).
#   - 1.1.0 (#5571, #5620): jedes Token mit `sid` (Browser-Anmeldung eines Menschen) gegen
#     `revoked_sids`: nach dem Abmelden 401 `sid_revoked`; ohne je geladenen Stand 503. Darum
#     muss MCP_JWT_STATE_DIR bleibend sein (nicht tmpfs), auch wenn nur Menschen-Tokens kaemen.
#   - 1.1.1: ein Stand, den 1.0.x geschrieben hat (ohne sids), verliert sein `since`; der erste Abruf
#     liest alles, damit Abmeldungen der Stunde davor nicht fehlen.
# Angenommen am Gateway:
#   agent, service, user  -- ohne aud
#   oauth_access          -- aud aus MCP_ERLAUBTE_AUD (genaue client_ids, #2976)
# Nie: delegated, realtime_grant (Voice), ephemeral_capability, Tokens ohne type.
import agentos_jwt as _aj

# Positive Liste der OAuth-Zielgruppen (client_id), kommagetrennt, je Gateway (#2976,
# Entscheid Cloud 15.11.2026). Seit #3161 GENAUE client_ids: das Modul vergleicht
# exakt, Muster mit * ? [ gelten nicht mehr (Fehlerzeile beim Laden). Jedes andere aud
# gibt 401 -- auch bei LEERER Liste: dann gelten nur Tokens ohne aud (Agenten, Dienste,
# eigenes Login). Das schliesst die Kette ueber anonym per DCR registrierte Clients
# (Befund 76); Tokens fuer andere Anwendungen (OpenCloud-Web, Voice-Grants) fallen
# ebenso heraus.
_ERLAUBTE_AUD = [m.strip() for m in os.getenv("MCP_ERLAUBTE_AUD", "").split(",") if m.strip()]
# Uebergang (B) fuer Connectoren ohne mcp:-Scope, siehe _superadmin().
_SUPERADMIN_OHNE_SCOPE = os.getenv("MCP_SUPERADMIN_OHNE_SCOPE", "an").strip().lower() not in ("aus", "0", "false", "no")
# Widerrufszustand des Moduls (revocation.json, 0600; das Verzeichnis legt das Modul
# mit 0700 an). Unter ProtectSystem=strict liegt es unter /var/lib/mcp-server (#2895).
MCP_JWT_STATE_DIR = os.getenv("MCP_JWT_STATE_DIR", "/var/lib/mcp-server/agentos_jwt")
# Abrufadresse der auth-api fuer JWKS und Widerruf. Auf arkturian (gleicher Host wie
# auth-api): http://localhost:8050. Leer: JWKS aus AUTH_API_JWKS_URL, Widerruf daneben.
MCP_JWT_BASE_URL = os.getenv("MCP_JWT_BASE_URL", "").strip()


def _connector_ids() -> list[str]:
    ids = []
    for m in _ERLAUBTE_AUD:
        if any(z in m for z in "*?["):
            logger.error("MCP_ERLAUBTE_AUD: Muster %r gilt seit #3161 nicht mehr, nur genaue client_ids", m)
            continue
        if m in _ASSISTENT_AUD:
            # #7512 (ReviewCodex 37866): Ein Client in beiden Listen gilt in keiner, sonst kaeme er als Connector an
            # jeden Server. Die Meldung steht bei _assistent_ids.
            continue
        ids.append(m)
    return ids


# #7512: OAuth-Clients persoenlicher Assistenten (Dot in ChatGPT), genaue client_ids. Ein Token eines solchen Clients
# gilt nur am Server `assistent`, und `assistent` nimmt nur diese Clients an (Trennung von /cloud/, AuthAPI 37787,
# ReviewCodex 37799). Bewusst nicht in MCP_ERLAUBTE_AUD: Dort gaelte der Client an jedem Server.
_ASSISTENT_AUD = [m.strip() for m in os.getenv("MCP_ASSISTENT_AUD", "").split(",") if m.strip()]
ASSISTENT_SERVER = "assistent"


def _assistent_ids() -> list[str]:
    ids = []
    for m in _ASSISTENT_AUD:
        if any(z in m for z in "*?[") or m in _ERLAUBTE_AUD:
            logger.error("MCP_ASSISTENT_AUD: %r ist ein Muster oder steht auch in MCP_ERLAUBTE_AUD, gilt nicht", m)
            continue
        ids.append(m)
    return ids


def assistent_client(claims: dict) -> bool:
    """Traegt dieses (gepruefte) Token den Client eines persoenlichen Assistenten?"""
    return claims.get("type") == "oauth_access" and bool(set(_aud_werte(claims)) & set(_assistent_ids()))


def assistent_trennung(mcp_server: str, claims: dict, *, verbunden: bool = False) -> Optional[str]:
    """None, wenn Server und Client zusammenpassen, sonst der Grund (#7512)."""
    if not mcp_server:
        return None
    ist_client = verbunden or assistent_client(claims)
    if mcp_server == ASSISTENT_SERVER and not ist_client:
        return "nur_assistent_client"
    if mcp_server != ASSISTENT_SERVER and ist_client:
        return "client_nur_assistent"
    return None


def _annahme() -> dict:
    accept: dict = {"agent": None, "service": None, "user": None}
    ids = _connector_ids() + _assistent_ids()
    if ids:
        accept["oauth_access"] = set(ids)
    return accept


def _verifier_bauen(**anders) -> "_aj.Verifier":
    """Der Verifier dieses Prozesses. `anders` nur fuer Tests (ephemeral_state, afetch)."""
    if MCP_JWT_BASE_URL:
        adressen = {"base_url": MCP_JWT_BASE_URL}
    else:
        adressen = {"jwks_url": AUTH_API_JWKS_URL,
                    "revocation_url": AUTH_API_JWKS_URL.rsplit("/", 1)[0] + "/revoked-agent-jtis"}
    args = dict(issuer=AUTH_API_ISSUER, accept=_annahme(), state_dir=MCP_JWT_STATE_DIR, **adressen)
    args.update(anders)
    if args.get("ephemeral_state"):
        args["state_dir"] = None
    return _aj.Verifier(**args)


_verifier_obj: Optional["_aj.Verifier"] = None


def _verifier() -> "_aj.Verifier":
    global _verifier_obj
    if _verifier_obj is None:
        _verifier_obj = _verifier_bauen()
    return _verifier_obj


def _aud_werte(claims: dict) -> list:
    aud = claims.get("aud")
    return [str(a) for a in (aud if isinstance(aud, list) else ([aud] if aud else []))]


def _notnagel_widerrufen(claims: dict) -> bool:
    """REVOKED_AGENT_JTIS (kommagetrennt): Sperre einzelner jti ohne Release, falls die
    Widerrufsliste der auth-api einmal nicht reicht. Zusaetzlich zum Modul, nie statt."""
    jti = str(claims.get("jti") or "")
    if not jti:
        return False
    return jti in {x.strip() for x in os.getenv("REVOKED_AGENT_JTIS", "").split(",") if x.strip()}


def _superadmin(token: str, claims: dict) -> bool:
    """Superadmin am Gateway. Grundsatz: nur der Wert des Moduls -- True allein bei
    user/delegated mit is_superadmin=true; ein Agenten-, Dienst- oder OAuth-Client-Token
    traegt nie Superadmin-Macht.

    UEBERGANG (B), Entscheid Cloud 16.11.2026 (IACP 060afe45): Die Connectoren des
    Betreibers (ChatGPT, iOS-App) tragen keine mcp:-Scopes und kamen bisher nur ueber
    is_superadmin an "*". Damit nichts still wegbricht, liest das Gateway is_superadmin
    aus dem signierten Token -- aber nur fuer oauth_access, dessen aud in
    MCP_ERLAUBTE_AUD steht und das das Modul eben vollstaendig geprueft hat (Signatur,
    Klasse, aud), und nur solange MCP_SUPERADMIN_OHNE_SCOPE an ist. Endet mit OBO
    (#3004): Dann tauscht das Gateway das Connector-Token gegen ein delegated-Token,
    dessen is_superadmin das Modul selbst liefert, und dieser Zweig faellt weg."""
    if claims.get("is_superadmin") is True:
        return True
    if not _SUPERADMIN_OHNE_SCOPE or claims.get("type") != "oauth_access":
        return False
    if not set(_aud_werte(claims)) & set(_connector_ids()):
        return False
    try:
        roh = jwt.decode(token, options={"verify_signature": False})   # dasselbe, eben gepruefte Token
    except jwt.PyJWTError:
        return False
    return isinstance(roh, dict) and roh.get("is_superadmin") is True


async def _zugang(token: str) -> str:
    """Nur die cloud-api bestätigt die Zielgruppe für diesen Aufrufer (#7539)."""
    import httpx
    from server import CLOUD_API_BASE

    try:
        async with httpx.AsyncClient(timeout=4, follow_redirects=False) as client:
            response = await client.get(CLOUD_API_BASE.rstrip("/") + "/api/assistent/zugang",
                                        headers={"Authorization": "Bearer " + token})
        if response.status_code == 200:
            daten = response.json()
            if isinstance(daten, dict) and isinstance(daten.get("aud"), str):
                return daten["aud"]
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Assistentenprüfung ohne Antwort (%s)", type(exc).__name__)
    return ""


def _gebunden(claims):
    return "vbd" in claims or "vgen" in claims


def _mit_bindung(token):
    """Nur die Prüfstelle wählen. Die Entscheidung fällt erst nach Signaturprüfung."""
    try:
        return _gebunden(jwt.decode(token, options={"verify_signature": False}))
    except jwt.PyJWTError:
        return False


@lru_cache(maxsize=32)
def _client_pruefer(bauen, aud):
    """Nur den Signaturprüfer wiederverwenden. Der Aufrufer fragt die Bindung jedes Mal neu ab."""
    return bauen(accept={"oauth_access": {aud}}, state_dir=None)


async def _verbindung_pruefen(token):
    aud = await _zugang(token)
    if not aud or aud in _ERLAUBTE_AUD:
        raise _aj.TokenRejected("aud_mismatch")
    verifier = _client_pruefer(_verifier_bauen, aud)
    claims = await verifier.averify(token)
    if (claims.get("aud") != aud or claims.get("client_id", aud) != aud
            or not isinstance(claims.get("vbd"), str) or not claims["vbd"]
            or type(claims.get("vgen")) is not int or claims["vgen"] < 1
            or claims.get("scope") != "mcp:assistent" or _notnagel_widerrufen(claims)):
        raise _aj.TokenRejected("aud_mismatch")
    claims["is_superadmin"] = False
    return claims


async def _pruefen(token: str) -> dict:
    """Die geprueften Claims des Aufrufers. `is_superadmin` ist der Wert am Gateway
    (_superadmin), `type` immer gesetzt. Wirft agentos_jwt.TokenRejected (401),
    RevocationUnknown / KeysUnavailable (503)."""
    claims = await _verifier().averify(token)
    if _notnagel_widerrufen(claims):
        logger.warning("JWT abgewiesen: jti %s per REVOKED_AGENT_JTIS gesperrt (sub=%s)",
                       claims.get("jti"), claims.get("sub"))
        raise _aj.TokenRejected("jti_revoked")
    claims["is_superadmin"] = _superadmin(token, claims)
    return claims


def _rechte_aus_claims(claims: dict) -> list:
    """Die Rechte eines gepruften Tokens -- nie aus dem FEHLEN eines Claims (#2890).

      - Agent und Dienst (type agent/service): genau ihr `permissions`-Claim.
      - Mensch mit OAuth-Token: je Scope `mcp:<server>` das Recht mcp:<server>:*.
      - Superadmin am Gateway (_superadmin: eigenes Login, oder im Uebergang (B) ein
        Connector aus MCP_ERLAUBTE_AUD ohne mcp:-Scope): "*".
      - sonst: keine Rechte.
    """
    typ = claims.get("type")
    if typ in ("agent", "service"):
        p = claims.get("permissions")
        return [str(x) for x in p] if isinstance(p, list) else []
    scopes = str(claims.get("scope") or "").split()
    aus_scopes = sorted({f"mcp:{sc[4:]}:*" for sc in scopes
                         if sc.startswith("mcp:") and sc.count(":") == 1 and len(sc) > 4})
    if aus_scopes:
        return aus_scopes
    if claims.get("is_superadmin") is True:
        return ["*"]
    return []


# ──────────────────────────────────────────────────────────────
# MCP path → permission mapping
# ──────────────────────────────────────────────────────────────

# Server, an denen Platzhalter ("*", "mcp:*", "mcp:*:*", "mcp:*:<tool>") nicht
# zaehlen: durch kommt nur, wer mcp:<server>:* oder mcp:<server>:<tool>
# ausdruecklich traegt. server.py meldet hier die Durchreichen an (Entscheid
# Alex 26.10.2026: p3-buchhaltung nur mit ausdruecklichem Recht).
EXPLICIT_ONLY_SERVERS: set[str] = set()
# Server, deren Upstream-Helfer einen BETREIBER-Hauptschluessel statt des
# Aufrufer-JWT schicken (#2890: business, oneal-storage, artrack, story;
# codepilot ist seit #7303 entfernt). Ein Platzhalterrecht reicht dort nicht -- sonst ruft jeder mit "*"
# die Hauptschluessel-Dienste ueber Mandantengrenzen hinweg auf. Je Gateway
# per MCP_EXPLIZIT_SERVER aenderbar (leer = keiner).
_HAUPTSCHLUESSEL_SERVER = os.getenv("MCP_EXPLIZIT_SERVER", "business,oneal-storage,artrack,story")
EXPLICIT_ONLY_SERVERS.update(s.strip().lower() for s in _HAUPTSCHLUESSEL_SERVER.split(",") if s.strip())
# #7512: Der Server persoenlicher Assistenten nimmt nie Platzhalter, unabhaengig von MCP_EXPLIZIT_SERVER und davon,
# ob server.py nach einem Neuladen dieses Moduls noch einmal importiert wird (Takt-Suite, test_offene_server).
ASSISTENT_SERVER = "assistent"
EXPLICIT_ONLY_SERVERS.add(ASSISTENT_SERVER)


# Mandanten-Schranke (Cloud-Security AP 2.2, 15.11.2026): An Servern, deren Upstream
# einen BETREIBER-Hauptschluessel bekommt (business, storage, oneal ...), zaehlt neben
# dem Recht auch der Mandant aus dem JWT. Sonst erreichen Agenten fremder Mandanten mit
# einer globalen Rolle (engineering/developer traegt mcp:business:* usw.) die
# Buchhaltung und den Speicher des Betreibers. Form: "srv1,srv2:mand1,mand2;srv3:mand3".
# Vorgabe LEER: dieselbe Codebasis laeuft als Gateway jeder Kundeninstanz mit eigenem
# Mandanten -- gesetzt wird die Schranke je Gateway per MCP_MANDANTEN_SCHRANKE.
# Ohne tenant-Claim (Alt-Tokens eigener Agenten, Connectoren) greift sie nicht.
# #4378: Fuehrende Quelle ist seit 29.11.2026 die Config-API (Parameter
# mcp.mandanten_schranke, siehe mandanten_schranke()); die Variable bleibt der Rueckfall.
def _schranke_laden(spec: str) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for teil in (spec or "").split(";"):
        if ":" not in teil:
            continue
        server, mandanten = teil.split(":", 1)
        erlaubt = frozenset(m.strip().lower() for m in mandanten.split(",") if m.strip())
        for srv in server.split(","):
            if srv.strip() and erlaubt:
                out[srv.strip().lower()] = erlaubt
    return out


# Rueckfall aus der .env, wenn kein gueltiger Schnappschuss der Config-API vorliegt.
MANDANTEN_SCHRANKE: dict[str, frozenset[str]] = _schranke_laden(os.getenv("MCP_MANDANTEN_SCHRANKE", ""))

# #4378: Die Schranke ist ein gemeinsamer Parameter der Config-API (Config c8488a7f/6c7592bf):
# mcp.mandanten_schranke fuer den Gateway, cloud.mcp_mandanten_schranke fuer die cloud-api, eine
# Ableitung aus soll/instanzen/kern.yaml (Block mcp_schranke). So streicht die cloud-api dieselben
# Server aus der Liste eines Agenten, die der Gateway ihm sperrt. Form: Tabelle, je Zeile ein
# Server mit dem Feld `mandanten` als Text, {"oneal-storage": {"mandanten": "arkturian,oneal"}}.
# Ein Server ohne Zeile ist offen.
SCHRANKE_SCHLUESSEL = "mcp.mandanten_schranke"
_SCHRANKE_SERVER = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_SCHRANKE_MANDANT = re.compile(r"[a-z0-9][a-z0-9_.-]{0,127}")
_SCHRANKE_LESER = config_schnappschuss.SchnappschussLeser()
_schranke_stand: dict = {"roh": None, "tabelle": None}
_schranke_sperre = threading.Lock()


def _schranke_aus_tabelle(roh) -> Optional[dict[str, frozenset[str]]]:
    """Die Tabelle aus dem Schnappschuss als {server: erlaubte Mandanten}, oder None, wenn sie nicht
    lesbar ist. Eine einzige kaputte Zeile macht die ganze Tabelle unlesbar: Eine halb gelesene
    Schranke oeffnete sonst einen Server, den das Soll schliesst. Eine leere Tabelle ist ebenfalls nicht
    lesbar (Cloud-Security 15229, A1): Ein versehentlich leerer Block im Soll schaltet die Schranke so nie
    still ab, es gilt mit Warnung MCP_MANDANTEN_SCHRANKE. "Alles offen" heisst im Soll: kein Block."""
    if not isinstance(roh, dict) or not roh:
        return None
    out: dict[str, frozenset[str]] = {}
    for name, zeile in roh.items():
        server = str(name or "").strip().lower()
        if not _SCHRANKE_SERVER.fullmatch(server) or server in out:
            return None
        text = zeile.get("mandanten") if isinstance(zeile, dict) else None
        if not isinstance(text, str):
            return None
        mandanten = frozenset(m.strip().lower() for m in text.split(",") if m.strip())
        if not mandanten or not all(_SCHRANKE_MANDANT.fullmatch(m) for m in mandanten):
            return None
        out[server] = mandanten
    return out


def mandanten_schranke() -> dict[str, frozenset[str]]:
    """Die wirksame Schranke: der Schnappschuss der Config-API, sonst MCP_MANDANTEN_SCHRANKE.

    - Gueltiger Wert im Schnappschuss (nicht leer, jede Zeile lesbar): allein er.
    - Kein Schnappschuss, kein Wert oder nicht lesbar: die Variable aus der .env, mit einer Warnung
      je Zustand der Datei (Kundeninstanzen ohne Lieferung, Uebergang bis Config liefert).
    Neu gelesen nur, wenn sich die Datei aendert."""
    werte = _SCHRANKE_LESER.werte()
    roh = werte.get(SCHRANKE_SCHLUESSEL) if isinstance(werte, dict) else None
    if roh is not None:
        with _schranke_sperre:
            if _schranke_stand["roh"] is not roh:
                _schranke_stand["roh"], _schranke_stand["tabelle"] = roh, _schranke_aus_tabelle(roh)
            tabelle = _schranke_stand["tabelle"]
        if tabelle is not None:
            return tabelle
        _SCHRANKE_LESER.einmal(f"schranke-form:{_SCHRANKE_LESER.stand()}",
                               "Schnappschuss: %s nicht lesbar, es gilt MCP_MANDANTEN_SCHRANKE", SCHRANKE_SCHLUESSEL)
    elif werte is not None:
        _SCHRANKE_LESER.einmal(f"schranke-fehlt:{_SCHRANKE_LESER.stand()}",
                               "Schnappschuss ohne %s, es gilt MCP_MANDANTEN_SCHRANKE", SCHRANKE_SCHLUESSEL)
    return MANDANTEN_SCHRANKE


def mandant_gesperrt(mcp_server: str, tenant: str, *, ist_agent: bool = True,
                     user_tids=(), superadmin: bool = False) -> bool:
    """True, wenn ein Aufrufer mit diesem Mandanten den Server nicht erreichen darf.

    Agenten-/Dienst-Tokens: der einzelne `tenant`-Claim; ohne Claim (Alt-Tokens eigener
    Agenten) unveraendert durchgelassen. Menschen-/OAuth-Tokens tragen keinen `tenant`,
    sondern `roles[].tid` (Cloud-Security AP 2.2): durch nur Superadmin oder wer einen
    zugelassenen Mandanten in seinen Rollen hat -- sonst fail-closed."""
    erlaubt = mandanten_schranke().get((mcp_server or "").lower())
    if not erlaubt:
        return False
    t = (tenant or "").strip().lower()
    if t:
        return t not in erlaubt
    if ist_agent or superadmin:
        return False
    tids = {str(x or "").strip().lower() for x in (user_tids or ())}
    return not (tids & erlaubt)


def _rollen_mandanten(claims: dict) -> list:
    return [r.get("tid") for r in (claims.get("roles") or []) if isinstance(r, dict) and r.get("tid")]


# Server, die JEDER angemeldete Agent dieser Instanz nutzen darf, ohne eigenes
# mcp:<server>:*-Recht (Alex 08.11.2026 zu llmtime, #2679: "die Agents sollen das
# Recht haben" -- und es soll einfach funktionieren, ohne Rollenpflege je neuem
# Dienst). Je Gateway per MCP_OFFENE_SERVER (kommagetrennt), Vorgabe leer: eine
# Kundeninstanz oeffnet so nichts, was sie nicht selbst einstellt. Die
# Anmeldung (gueltiges JWT) bleibt Pflicht; EXPLICIT_ONLY_SERVERS gewinnt.
# 7281/I2a: Fuehrende Quelle ist die Config-API (offene_server()); die Variable bleibt der Rueckfall.
OFFENE_SERVER: set[str] = {
    s.strip().lower() for s in os.getenv("MCP_OFFENE_SERVER", "").split(",") if s.strip()
}

# 7281/I2a (#6315, Config 2253a476): Die offenen Server sind ein gemeinsamer Parameter der Config-API,
# mcp.offene_server fuer den Gateway (cloud.mcp_offene_server fuer die cloud-api), eine nach Namen sortierte
# Liste, Vorgabe []. Wie mandanten_schranke(), mit den Bedingungen von SWFME (1ee42cfd):
# - `[]` heisst: nichts ist offen. Zurueck auf MCP_OFFENE_SERVER nur, wenn der Schluessel fehlt oder nicht
#   lesbar ist (kein Schnappschuss, keine Liste, ein Name ungueltig oder doppelt), mit einer Warnung je Zustand.
# - EXPLICIT_ONLY_SERVERS geht vor, ROLLEN_OHNE_OFFENE_SERVER bleibt (beides in _offen()).
OFFEN_SCHLUESSEL = "mcp.offene_server"
_OFFEN_LESER = config_schnappschuss.SchnappschussLeser()
_offen_stand: dict = {"roh": None, "liste": None}
_offen_sperre = threading.Lock()


def _offen_aus_liste(roh) -> Optional[frozenset[str]]:
    """Die Liste aus dem Schnappschuss als Menge, oder None, wenn sie nicht lesbar ist. Ein einziger kaputter
    Eintrag macht die ganze Liste unlesbar: Halb gelesen oeffnete oder schloesse sie Server, die das Soll anders
    stellt. Die leere Liste ist lesbar und heisst: nichts offen."""
    if not isinstance(roh, list):
        return None
    out: set[str] = set()
    for name in roh:
        server = name.strip().lower() if isinstance(name, str) else ""
        if not _SCHRANKE_SERVER.fullmatch(server) or server in out:
            return None
        out.add(server)
    return frozenset(out)


def offene_server() -> "frozenset[str] | set[str]":
    """Die wirksamen offenen Server: der Schnappschuss der Config-API, sonst MCP_OFFENE_SERVER.
    Neu gelesen nur, wenn sich die Datei aendert; eine Aenderung wirkt ohne Neustart."""
    werte = _OFFEN_LESER.werte()
    roh = werte.get(OFFEN_SCHLUESSEL) if isinstance(werte, dict) else None
    if roh is not None:
        with _offen_sperre:
            if _offen_stand["roh"] is not roh:
                _offen_stand["roh"], _offen_stand["liste"] = roh, _offen_aus_liste(roh)
            liste = _offen_stand["liste"]
        if liste is not None:
            return liste
        _OFFEN_LESER.einmal(f"offen-form:{_OFFEN_LESER.stand()}",
                            "Schnappschuss: %s nicht lesbar, es gilt MCP_OFFENE_SERVER", OFFEN_SCHLUESSEL)
    elif werte is not None:
        _OFFEN_LESER.einmal(f"offen-fehlt:{_OFFEN_LESER.stand()}",
                            "Schnappschuss ohne %s, es gilt MCP_OFFENE_SERVER", OFFEN_SCHLUESSEL)
    return OFFENE_SERVER


# Server mit Rechte-STUFEN statt Rechten je Werkzeug (#2441, person-api): Werkzeug ->
# Stufe, z. B. {"person": {"persons_list": "read", "person_create": "write"}}. Ein
# Werkzeug ist dann mit mcp:<server>:<stufe> ODER mcp:<server>:<werkzeug> frei.
# Die Stufen gelten woertlich, ohne Vererbung -- wie in der person-api selbst --,
# ausser der Server steht in STUFEN_REIHE. server.py meldet die Zuordnung beim
# Einhaengen an.
WERKZEUG_STUFEN: dict[str, dict[str, str]] = {}

# Gestaffelte Stufen (#3130), aufsteigend: eine hoehere Stufe enthaelt alle
# niedrigeren. tree: ("read", "status", "write") wie tree-api app/auth.py
# tree_scopes (write ⊇ status ⊇ read), damit dasselbe Recht ueber REST und MCP
# dasselbe bedeutet. Ohne Eintrag (person) bleiben die Stufen woertlich.
STUFEN_REIHE: dict[str, tuple[str, ...]] = {}


def _stufen_fuer(mcp_server: str, tool_name: str) -> list[str]:
    """Die Stufen, die ein Werkzeug freigeben: seine eigene und, bei gestaffelten
    Servern, jede hoehere. Leer, wenn das Werkzeug keine Stufe hat."""
    stufe = WERKZEUG_STUFEN.get(mcp_server, {}).get(tool_name)
    if stufe is None:
        return []
    reihe = STUFEN_REIHE.get(mcp_server) or ()
    return list(reihe[reihe.index(stufe):]) if stufe in reihe else [stufe]


# Werkzeuge, die NUR ein ausdrueckliches Recht mcp:<server>:<werkzeug> oeffnet (#4188): kein
# Platzhalter (mcp:<server>:*, mcp:*, *) und keine Stufe. Anlass: session_rename im cloud-MCP soll nur
# fuer die Agenten des Mandanten lesser gelten (Alex 27.11.), die Rolle customer-agent traegt aber
# mcp:cloud:* auch in anderen Mandanten. Form "server:werkzeug", kommagetrennt; MCP_NUR_AUSDRUECKLICH
# ersetzt die Vorgabe (leer setzen schaltet sie ab).
# business:tenant_update (#5095) aendert u. a. die Bankverbindung auf allen Rechnungen eines
# Mandanten. Ein Platzhalter-Recht wie mcp:business:* soll das nicht nebenbei mitbringen.
_NUR_AUSDRUECKLICH_VORGABE = "cloud:session_rename,business:tenant_update"
NUR_AUSDRUECKLICH_WERKZEUGE: set[tuple[str, str]] = {
    (t.split(":", 1)[0].strip().lower(), t.split(":", 1)[1].strip())
    for t in os.getenv("MCP_NUR_AUSDRUECKLICH", _NUR_AUSDRUECKLICH_VORGABE).split(",")
    if ":" in t and t.split(":", 1)[1].strip()
}


def nur_ausdruecklich(mcp_server: str, tool_name: str) -> bool:
    return ((mcp_server or "").lower(), tool_name or "") in NUR_AUSDRUECKLICH_WERKZEUGE


def _werkzeug_erlaubt(perms: list[str], mcp_server: str, tool_name: str) -> bool:
    """Darf ein Agent mit `perms` (schon nach _permissions_for_server) das Werkzeug rufen?"""
    if nur_ausdruecklich(mcp_server, tool_name):
        return f"mcp:{mcp_server}:{tool_name}" in perms                  # #4188: woertlich
    ziele = [f"mcp:{mcp_server}:{tool_name}"] + [f"mcp:{mcp_server}:{s}" for s in _stufen_fuer(mcp_server, tool_name)]
    return any(_match_permission(p, z) for p in perms for z in ziele)


# ──────────────────────────────────────────────────────────────
# Live-Rechte fuer Server mit Wirkung (#3987)
# ──────────────────────────────────────────────────────────────
# Ein Agenten-Token traegt die Rechte vom Zeitpunkt des Praegens und gilt 8760 h; Claude Code
# holt es nur beim Verbinden (headersHelper). Entzieht auth-api ein Recht (#3987: mcp:business:*
# aus 11 Grundrollen), behielten laufende Agenten es bis zum naechsten Neustart. Fuer die Server
# hier wird deshalb jeder tools/call ZUSAETZLICH gegen die aktuellen Rechte in auth-api geprueft
# (GET /rbac/agents/{name}/permissions, effective_permissions, mit dem Token des Aufrufers).
# Nur einengend: erlaubt ist, was Token UND auth-api erlauben. Nur fuer type=agent und nur fuer
# tools/call (tools/list bleibt beim Token: ein 403 dort hiesse "MCP server failed", und der
# MCP-Waechter startete den Agenten neu). Antwortet auth-api nicht, gilt ein Stand bis
# LIVE_RECHTE_NOTSTAND_S; danach wird abgewiesen (fail-closed, Geld-Werkzeuge).
def _live_server_vorgabe() -> frozenset:
    """MCP_LIVE_RECHTE_SERVER, kommagetrennt; Vorgabe business. Leer gesetzt schaltet den Abgleich ab."""
    return frozenset(s.strip().lower() for s in os.getenv("MCP_LIVE_RECHTE_SERVER", "business").split(",")
                     if s.strip())


LIVE_RECHTE_SERVER: frozenset = _live_server_vorgabe()
LIVE_RECHTE_TTL_S = float(os.getenv("MCP_LIVE_RECHTE_TTL_S", "60"))
LIVE_RECHTE_NOTSTAND_S = float(os.getenv("MCP_LIVE_RECHTE_NOTSTAND_S", "900"))
_LIVE_RECHTE: dict[str, tuple[float, list[str]]] = {}


class LiveRechteUnbekannt(Exception):
    """auth-api lieferte keinen verwertbaren Stand (Ausfall, 5xx, kaputte Antwort)."""


def _auth_api_basis() -> str:
    if MCP_JWT_BASE_URL:
        return MCP_JWT_BASE_URL.rstrip("/")
    return AUTH_API_JWKS_URL.split("/api/v1/auth/", 1)[0].rstrip("/")


async def _live_rechte_abruf(agent_name: str, token: str) -> list[str]:
    """Aktuelle effektive Rechte eines Agenten aus auth-api. 404 (Agent weg) ergibt []."""
    import httpx
    from urllib.parse import quote
    url = f"{_auth_api_basis()}/api/v1/auth/rbac/agents/{quote(agent_name, safe='')}/permissions"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(url, headers={"Authorization": f"Bearer {token}"})
    except Exception as e:
        raise LiveRechteUnbekannt(type(e).__name__) from None
    if r.status_code == 404:
        return []
    if r.status_code != 200:
        raise LiveRechteUnbekannt(f"HTTP {r.status_code}")
    try:
        roh = (r.json() or {}).get("effective_permissions")
    except Exception:
        raise LiveRechteUnbekannt("keine JSON-Antwort") from None
    if not isinstance(roh, list):
        raise LiveRechteUnbekannt("effective_permissions fehlt")
    return [p for p in roh if isinstance(p, str) and p.strip()]


async def _live_rechte(agent_name: str, token: str, jetzt: float) -> list[str]:
    """Rechte mit Zwischenspeicher je Agent: frisch fuer LIVE_RECHTE_TTL_S; scheitert der Abruf,
    gilt ein Stand bis LIVE_RECHTE_NOTSTAND_S, sonst LiveRechteUnbekannt."""
    stand = _LIVE_RECHTE.get(agent_name)
    if stand and jetzt - stand[0] < LIVE_RECHTE_TTL_S:
        return stand[1]
    try:
        rechte = await _live_rechte_abruf(agent_name, token)
    except LiveRechteUnbekannt as e:
        if stand and jetzt - stand[0] < LIVE_RECHTE_NOTSTAND_S:
            logger.warning("Live-Rechte von %s nicht abrufbar (%s), Stand von vor %.0f s gilt",
                           agent_name, e, jetzt - stand[0])
            return stand[1]
        raise
    _LIVE_RECHTE[agent_name] = (jetzt, rechte)
    return rechte


BESITZER_TTL_S = float(os.getenv("MCP_BESITZER_TTL_S", "60"))
_BESITZER: dict[str, tuple[float, str]] = {}


class BesitzerUnbekannt(Exception):
    """auth-api lieferte keinen verwertbaren Stand zum Besitzer (Ausfall, 5xx, kaputte Antwort)."""


def besitzer_aus_antwort(daten) -> str:
    """Kleingeschriebene E-Mail aus `besitzer` des Rechte-Abrufs, sonst "".

    Nur mit `owner_id`: die auth-api nimmt die Adresse aus `owner_id` -> users, nie aus
    der Spalte `owner_email`. Fehlt das Feld (aeltere auth-api), gibt es keinen Besitzer."""
    b = daten.get("besitzer") if isinstance(daten, dict) else None
    if not isinstance(b, dict) or not isinstance(b.get("owner_id"), str) or not b.get("owner_id"):
        return ""
    email = str(b.get("email") or "").strip().lower()
    return email if _EMAIL_RE.match(email) else ""


async def _besitzer_abruf(agent_name: str, token: str) -> str:
    """Besitzer eines Agenten aus auth-api (mit dessen eigenem Token). 404 (Agent weg) ergibt ""."""
    import httpx
    from urllib.parse import quote
    url = f"{_auth_api_basis()}/api/v1/auth/rbac/agents/{quote(agent_name, safe='')}/permissions"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(url, headers={"Authorization": f"Bearer {token}"})
    except Exception as e:
        raise BesitzerUnbekannt(type(e).__name__) from None
    if r.status_code == 404:
        return ""
    if r.status_code != 200:
        raise BesitzerUnbekannt(f"HTTP {r.status_code}")
    try:
        daten = r.json()
    except Exception:
        raise BesitzerUnbekannt("keine JSON-Antwort") from None
    return besitzer_aus_antwort(daten)


async def _besitzer(agent_name: str, token: str, jetzt: float) -> str:
    """Besitzer mit Zwischenspeicher je Agent (BESITZER_TTL_S). Scheitert der Abruf, gibt es
    keinen Besitzer, auch fuer die Dauer des Speichers: Der Upload bleibt dann wie bisher
    ungebunden, nie falsch gebunden, und ein Ausfall der auth-api bremst nicht jeden Upload."""
    stand = _BESITZER.get(agent_name)
    if stand and jetzt - stand[0] < BESITZER_TTL_S:
        return stand[1]
    try:
        email = await _besitzer_abruf(agent_name, token)
    except BesitzerUnbekannt as e:
        logger.warning("Besitzer von %s nicht abrufbar (%s), Upload ohne X-Caller-Person", agent_name, e)
        email = ""
    _BESITZER[agent_name] = (jetzt, email)
    return email


async def besitzer_laden() -> str:
    """Besitzer des aufrufenden Agenten fuer diesen Aufruf laden (einmal je Aufruf), sonst "".

    Nur fuer ein gepruefte Agenten-Token. Menschen und Dienste bekommen hier nichts; fuer
    Menschen gilt weiter person_aus_claims (#4969)."""
    import time as _t
    agent = current_caller_verified_agent()
    if not agent:
        return ""
    v = _current_besitzer.get()
    if v is not None:
        return v
    email = await _besitzer(agent, current_caller_jwt(), _t.monotonic())
    _current_besitzer.set(email)
    return email


def _live_verweigert(live: list[str], mcp_server: str, werkzeuge: list) -> str:
    """Das erste Werkzeug, das die aktuellen Rechte NICHT erlauben, sonst ""."""
    perms = _permissions_for_server(live, mcp_server)
    for w in werkzeuge:
        if not w or not _werkzeug_erlaubt(perms, mcp_server, w):
            return w or "?"
    return ""


async def _live_pruefung(agent: "AgentContext", mcp_server: str, token: str, body_bytes):
    """JSONResponse zum Abweisen, oder None. Fail-closed: auch ein Fehler in der Pruefung weist ab."""
    import time as _t
    body_json = None
    try:
        body_json = _json.loads(body_bytes)
        werkzeuge = _aufgerufene_werkzeuge(body_json)
        live = await _live_rechte(agent.name, token, _t.monotonic())
        verweigert = _live_verweigert(live, mcp_server, werkzeuge)
    except LiveRechteUnbekannt as e:
        logger.error("Live-Rechte nicht pruefbar, abgewiesen: agent=%s mcp:%s (%s)", agent.name, mcp_server, e)
        return JSONResponse({"jsonrpc": "2.0", "id": body_json.get("id") if isinstance(body_json, dict) else None,
                             "error": {"code": -32603,
                                       "message": f"Rechte fuer mcp:{mcp_server} gerade nicht pruefbar "
                                                  f"(auth-api), Aufruf abgewiesen. Bitte spaeter erneut."}},
                            status_code=503)
    except Exception:
        logger.exception("Live-Rechte-Pruefung gescheitert, abgewiesen: agent=%s mcp:%s", agent.name, mcp_server)
        verweigert = "?"
    if not verweigert:
        return None
    logger.warning("RBAC denied (live, #3987): agent=%s role=%s perm=mcp:%s:%s",
                   agent.name, agent.role, mcp_server, verweigert)
    if verweigert != "?":                               # #4171: Sperre nach Recht, keine Stoerung
        return _rolle_gesperrt(body_json, agent.role, f"mcp:{mcp_server}:{verweigert}",
                               "Recht laut auth-api entzogen",
                               erlaubt=erlaubte_werkzeuge(_permissions_for_server(live, mcp_server), mcp_server, verweigert))
    return JSONResponse({"jsonrpc": "2.0", "id": body_json.get("id") if isinstance(body_json, dict) else None,
                         "error": {"code": -32600,
                                   "message": f"Permission denied: agent '{agent.name}' cannot call "
                                              f"mcp:{mcp_server}:{verweigert} (Recht laut auth-api entzogen)"}},
                        status_code=403)


def _jsonrpc_teile(body_json) -> list:
    """Einzelne JSON-RPC-Nachrichten; ein Stapel (Liste) wird aufgefaechert."""
    teile = body_json if isinstance(body_json, list) else [body_json]
    return [t for t in teile if isinstance(t, dict)]


ERLAUBTE_NENNEN = 8                                # so viele Werkzeuge nennt eine Absage hoechstens
_WERKZEUGNAME = re.compile(r"[A-Za-z0-9_]{1,64}")


def erlaubte_werkzeuge(perms: list[str], mcp_server: str, gesucht: str) -> list[str]:
    """#8146: Die Werkzeuge dieses Servers, die die Rechte woertlich nennen, das aehnlichste zum gesuchten zuerst. Platzhalter und
    Rechte-Stufen (#2441) nennen kein Werkzeug und fehlen hier."""
    vorsatz = f"mcp:{mcp_server}:"
    stufen = {*WERKZEUG_STUFEN.get(mcp_server, {}).values(), *(STUFEN_REIHE.get(mcp_server) or ())}
    teile = set(gesucht.split("_"))
    namen = {p[len(vorsatz):] for p in perms if p.startswith(vorsatz)} - stufen - {gesucht}
    return sorted((n for n in namen if _WERKZEUGNAME.fullmatch(n)), key=lambda n: (-len(teile & set(n.split("_"))), n))


def _rolle_gesperrt(body_json, rolle: str, werkzeug: str, grund: str = "",
                    ausdruecklich: bool = False, erlaubt: Sequence[str] = ()) -> JSONResponse:
    """#4171 (Cloud 14267): Sperre nach Werkzeugrecht bei GUELTIGEM Token. Antwort als Werkzeugergebnis
    (HTTP 200, `isError: true`), nicht als HTTP 403: aus dem 403 machte der Client eine Meldung zu
    Anmeldedaten, und die Sitzung (Projektleitung-v24) hielt die Sperre fuer eine Stoerung und meldete sie.
    Der Text beginnt mit dem Code `rolle_gesperrt` und nennt Werkzeug und Rolle. Ein Stapel (mehrere
    Aufrufe in einer Anfrage) bleibt bei 403 mit demselben Text: ein Werkzeugergebnis gehoert zu genau
    einem Aufruf. Fehlende oder ungueltige Tokens sind hier nie gemeint (dort bleibt 401/403).
    `erlaubt` (#8146): was der Aufrufer stattdessen rufen darf. Ein Assistent griff zu `gmail_search_all`, las „gesperrt, nicht
    wiederholen“ und sagte dem Kunden ab, obwohl er die Mail mit `gmail_list_messages` haette lesen duerfen."""
    if ausdruecklich:
        # #4106 (29.11.): Ein Agent rief session_rename 15 min nach der Freigabe mit dem Token von
        # vor der Freigabe auf, las "fuer die Rolle customer-agent gesperrt ... Nicht wiederholen" und gab
        # auch nach dem Neustart auf. Ein Werkzeug mit ausdruecklichem Recht haengt nicht an der Rolle.
        text = (f"rolle_gesperrt: Werkzeug {werkzeug} braucht das ausdrueckliche Recht {werkzeug}, dein Token "
                f"traegt es nicht (Rolle {rolle or '?'}). Ein eben erteiltes Recht gilt erst mit dem Token nach "
                f"deinem naechsten Neustart, danach einmal neu versuchen. Mit diesem Token nicht wiederholen, "
                f"nicht melden.")
    else:
        text = (f"rolle_gesperrt: Werkzeug {werkzeug} ist fuer die Rolle {rolle or '?'} gesperrt"
                + (f" ({grund})" if grund else "") + ". Nicht wiederholen, nicht melden.")
        if erlaubt:
            mehr = len(erlaubt) - ERLAUBTE_NENNEN
            text += (f" Auf diesem Server darfst du: {', '.join(erlaubt[:ERLAUBTE_NENNEN])}"
                     + (f" und {mehr} weitere" if mehr > 0 else "") + ". Loest eines davon die Aufgabe, ruf es jetzt auf.")
    if isinstance(body_json, dict):
        return JSONResponse({"jsonrpc": "2.0", "id": body_json.get("id"),
                             "result": {"content": [{"type": "text", "text": text}], "isError": True}},
                            status_code=200)
    return JSONResponse({"jsonrpc": "2.0", "id": None,
                         "error": {"code": -32600, "message": text,
                                   "data": {"code": "rolle_gesperrt", "werkzeug": werkzeug, "rolle": rolle}}},
                        status_code=403)


def _aufgerufene_werkzeuge(body_json) -> list:
    """Namen aller tools/call-Aufrufe im Rumpf, auch aus einem Stapel. Ein Aufruf
    ohne Namen ergibt "" -- der Aufrufer lehnt ihn ab."""
    return [str((t.get("params") if isinstance(t.get("params"), dict) else {}).get("name") or "")
            for t in _jsonrpc_teile(body_json) if t.get("method") == "tools/call"]


# Werkzeug-Parameter, die entfernt sind und die FastMCP sonst STILL verwerfen
# wuerde (#2894; FastMCP ignoriert unbekannte Argumente). business_*(api_key=...)
# liefe danach mit dem Schluessel des Gateways -- also womoeglich im falschen
# Mandanten, denn business-api bindet den Mandanten an den Schluessel. Lieber eine
# klare Ablehnung als ein Aufruf in einem anderen Mandanten.
ENTFERNTE_ARGUMENTE = {
    "business": {
        "api_key": ("api_key ist kein Werkzeug-Parameter mehr (#2894): die business-Werkzeuge "
                    "laufen mit dem Mandanten dieses Gateways. Fuer einen anderen Mandanten "
                    "bitte Cloud fragen, den Schluessel nicht im Aufruf mitgeben."),
    },
}


def _entfernte_argumente(mcp_server: str, body_json) -> str:
    """Grund, wenn ein tools/call ein entferntes Argument mitschickt, sonst ""."""
    regeln = ENTFERNTE_ARGUMENTE.get(mcp_server) or {}
    if not regeln:
        return ""
    for t in _jsonrpc_teile(body_json):
        if t.get("method") != "tools/call":
            continue
        params = t.get("params") if isinstance(t.get("params"), dict) else {}
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        for name, grund in regeln.items():
            if name in args:
                return grund
    return ""


# Rollen, fuer die offene Server nicht gelten: Es zaehlen nur ihre eigenen Rechte (#3857, Entwurf 6426
# Abschnitt 4). Ein Projektleiter darf ueber `projekt` nur seine fuenf Werkzeuge rufen, auch wenn er in einem
# Zug arbeitet, den Alex begonnen hat; sonst ginge eine Freigeber-Handlung "im Auftrag" ueber ihn (#3809).
# Merkmal ist der Rollen-Claim, nicht der Name (wie #3710).
ROLLEN_OHNE_OFFENE_SERVER: frozenset = frozenset({"projektleitung"})


def _offen(mcp_server: str, rolle: str = "") -> bool:
    if str(rolle or "").strip().lower() in ROLLEN_OHNE_OFFENE_SERVER:
        return False
    return mcp_server in offene_server() and mcp_server not in EXPLICIT_ONLY_SERVERS


def _permissions_for_server(permissions: list[str], mcp_server: str) -> list[str]:
    """Die Rechte, die an diesem Server zaehlen."""
    if mcp_server in EXPLICIT_ONLY_SERVERS:
        prefix = f"mcp:{mcp_server}:"
        return [p for p in permissions if p.startswith(prefix)]
    return permissions


def gegriffenes_recht(permissions: list[str], mcp_server: str, tool_name: str, rolle: str = "") -> str:
    """Das GENAUESTE Recht, das diesen Aufruf erlaubt (#2806): mcp:<s>:<tool> bzw.
    die Stufe vor mcp:<s>:* vor mcp:*:* / mcp:* vor *. Steht hier ein Platzhalter,
    war er fuer den Aufruf noetig. "offen" fuer offene Server; dieselbe Pruefung
    wie im Tor (_permissions_for_server, _match_permission, WERKZEUG_STUFEN)."""
    import aufruf_protokoll as _ap
    if nur_ausdruecklich(mcp_server, tool_name):                     # #4188: nur woertlich
        return f"mcp:{mcp_server}:{tool_name}" if f"mcp:{mcp_server}:{tool_name}" in permissions else "?"
    if mcp_server and _offen(mcp_server, rolle):
        return "offen"
    perms = _permissions_for_server(permissions, mcp_server)
    ziele = [f"mcp:{mcp_server}:{tool_name}"] + [f"mcp:{mcp_server}:{s}" for s in _stufen_fuer(mcp_server, tool_name)]

    def _rang(p: str) -> int:
        # Gleich genau: das Werkzeug selbst vor seiner eigenen Stufe vor hoeheren (#3130).
        return min((i for i, z in enumerate(ziele) if _match_permission(p, z)), default=len(ziele))
    treffer = [p for p in perms if any(_match_permission(p, z) for z in ziele)]
    if not treffer:
        return "?"
    return max(treffer, key=lambda p: (_ap.genauigkeit(p)[0], -_rang(p), _ap.genauigkeit(p)[1]))


def _aufrufe_vermerken(agent: "AgentContext", mcp_server: str, body_bytes) -> None:
    """Erlaubte Aufrufe zaehlen (aufruf_protokoll). Nie Argumente; ein Fehler
    hier haelt keinen Aufruf auf."""
    try:
        import aufruf_protokoll as _ap
        werkzeuge = _aufgerufene_werkzeuge(_json.loads(body_bytes)) if body_bytes else []
        for werkzeug in werkzeuge or [""]:
            _ap.protokoll().vermerken(agent.name, agent.role, mcp_server, werkzeug,
                                      gegriffenes_recht(agent.permissions, mcp_server, werkzeug, agent.role))
    except Exception:
        logger.debug("aufruf-protokoll: vermerken gescheitert", exc_info=True)


# #5871 (09.12.2026): Die Antwort "Authorization required" (403 ohne Token) schrieb keine Zeile. Am Hub standen
# Wellen von 403 der Satelliten; ob ein Recht fehlte oder das Token ganz, liess sich nur an der Laenge der Antwort
# (34 Byte) erraten. Jetzt eine Zeile je Server, Absender und Programm, hoechstens alle OHNE_TOKEN_ABSTAND_S; die
# dazwischen abgewiesenen zaehlt `weitere` in der naechsten Zeile. Kein Inhalt des Rumpfs, keine Abfrage.
OHNE_TOKEN_ABSTAND_S = float(os.getenv("MCP_OHNE_TOKEN_LOG_S", "60"))
_OHNE_TOKEN_HOECHSTENS = 512                     # Schluessel im Speicher; darueber wird neu begonnen
_ohne_token: dict = {}
_ohne_token_lock = threading.Lock()
_uhr = time.monotonic                            # Naht fuer Tests (nicht das globale time.monotonic patchen)
# Cloud-worker2 M1: Nur Server, die das Gateway einhaengt, stehen im Klartext in der Zeile (server.mount_mcp traegt
# sie ein); jeder andere Pfad heisst "?" und teilt sich einen Schluessel. Sonst schrieb ein Aufrufer ohne Anmeldung
# Steuerzeichen und beliebig lange Texte ins Journal, und jeder Pfad umging die Drossel.
GATEWAY_SERVER: set = set()
# Cloud-worker2 H2: hoechstens so viele Zeilen je OHNE_TOKEN_ABSTAND_S, ueber alle Schluessel; was darueber liegt,
# zaehlt `ueber_grenze` in der ersten Zeile des naechsten Abstands.
OHNE_TOKEN_GRENZE = int(os.getenv("MCP_OHNE_TOKEN_GRENZE", "100"))
_ohne_token_fenster = [float("-inf"), 0, 0]     # [Beginn, geschrieben, ueber der Grenze]


def _kopf_text(wert: str, laenge: int) -> str:
    """Kopfzeilen-Wert fuer eine Logzeile: nur druckbare Zeichen ohne Leerraum-Steuerung, gekuerzt."""
    return "".join(c if (c.isprintable() and c not in "\r\n\t") else "?" for c in (wert or ""))[:laenge] or "-"


def ohne_token_vermerken(request, methoden: str = "", jetzt: Optional[float] = None) -> bool:
    """Eine Abweisung ohne Token vermerken (WARN `ohne Token abgewiesen: …`). True, wenn eine Zeile geschrieben
    wurde; sonst zaehlt sie fuer die naechste Zeile desselben Schluessels."""
    name = (_extract_mcp_server_from_path(request.url.path) or "").lower()
    server = name if name in GATEWAY_SERVER else "?"
    # Cloud-worker2 H1: die LETZTE Adresse aus X-Forwarded-For setzt unser nginx; die erste gibt der Aufrufer selbst an.
    roh = request.headers.get("x-forwarded-for") or (request.client.host if request.client else "")
    von = _kopf_text(roh.split(",")[-1].strip(), 64)
    ua = _kopf_text(request.headers.get("user-agent", ""), 80)
    jetzt = _uhr() if jetzt is None else jetzt
    schluessel = (server, von, ua)
    with _ohne_token_lock:
        e = _ohne_token.get(schluessel)
        if e is not None and jetzt - e[0] < OHNE_TOKEN_ABSTAND_S:
            e[1] += 1
            return False
        f = _ohne_token_fenster
        if jetzt - f[0] >= OHNE_TOKEN_ABSTAND_S:
            f[0], f[1] = jetzt, 0
        if f[1] >= OHNE_TOKEN_GRENZE:
            f[2] += 1
            return False
        f[1] += 1
        ueber, f[2] = f[2], 0
        weitere = e[1] if e is not None else 0
        if e is None and len(_ohne_token) >= _OHNE_TOKEN_HOECHSTENS:
            _ohne_token.clear()
        _ohne_token[schluessel] = [jetzt, 0]
    logger.warning("ohne Token abgewiesen: server=%s methode=%s von=%s ua=%s weitere=%d%s",
                   server, _kopf_text(methoden, 60), von, ua, weitere,
                   f" ueber_grenze={ueber}" if ueber else "")
    return True


def _extract_mcp_server_from_path(path: str) -> str:
    """Extract MCP server name from request path.

    /storage/...  → storage
    /business/... → business
    /cloud/...    → cloud
    """
    parts = path.strip("/").split("/")
    return parts[0] if parts else ""


# ──────────────────────────────────────────────────────────────
# FastAPI Middleware
# ──────────────────────────────────────────────────────────────

class JWTAuthMiddleware(BaseHTTPMiddleware):
    """Validate JWT tokens and inject AgentContext into request.state."""

    async def dispatch(self, request: Request, call_next):
        # Skip auth for public paths
        pfad = request.url.path
        oeffentlich = oeffentlicher_weg(request)
        assistent = _extract_mcp_server_from_path(pfad) == ASSISTENT_SERVER
        streng = AUTH_REQUIRE_JWT or oeffentlich or assistent
        if request.method == "OPTIONS" or (not oeffentlich and (
                pfad in PUBLIC_PATHS or (request.method == "GET" and pfad.startswith("/.well-known/")))):
            request.state.agent = AgentContext()
            return await call_next(request)

        # Ohne Anmeldung geht nur der Handshake (#2893, fail-closed). Vorher
        # galt die Pruefung nur fuer tools/call: GET, andere Verben, Rumpf ohne
        # JSON und tools/list, resources/read, prompts/get liefen ohne JWT --
        # auch an EXPLICIT_ONLY_SERVERS und durch die Durchreiche. Fehlt das
        # Token, antwortet das Gateway 403 (nicht 401: kein OAuth-Ausloeser in
        # Claude Code), ein GET ohne Token 405 wie ein zustandsloser MCP-Server.
        body_bytes = None
        jsonrpc_method = ""
        methoden: list = []
        einzeln = None                      # #7463: der Rumpf, wenn er eine einzelne Anfrage ist
        if request.method == "POST":
            try:
                body_bytes = await request.body()
                request._body = body_bytes  # cache for downstream
                body_json = _json.loads(body_bytes)
                # Ein Stapel mit einem Werkzeugaufruf zaehlt als Werkzeugaufruf
                # (fail-closed). Vorher warf `.get` auf der Liste, und der Stapel
                # lief ohne JWT-Pruefung weiter; mcp 1.21/1.26 lehnt Stapel heute
                # selbst mit 400 ab, eine kuenftige Fassung soll hier kein Loch finden.
                methoden = [t.get("method", "") for t in _jsonrpc_teile(body_json)]
                einzeln = body_json if isinstance(body_json, dict) else None
                jsonrpc_method = "tools/call" if "tools/call" in methoden else (
                    methoden[0] if len(methoden) == 1 else "")
            except Exception:
                methoden = []

        is_tool_call = jsonrpc_method == "tools/call"
        if is_tool_call and body_bytes:
            try:
                _koerper = _json.loads(body_bytes)
                _grund = _entfernte_argumente(_extract_mcp_server_from_path(request.url.path), _koerper)
            except Exception:
                _koerper, _grund = None, ""
            if _grund:
                return JSONResponse({"jsonrpc": "2.0",
                                     "id": _koerper.get("id") if isinstance(_koerper, dict) else None,
                                     "error": {"code": -32602, "message": _grund}}, status_code=400)
        if not oeffentlich and request.method == "POST" and einzeln is not None and methoden == [UNBEKANNT_OHNE_ANMELDUNG] \
                and isinstance(einzeln.get("id"), (str, int)) and not isinstance(einzeln.get("id"), bool) \
                and pfad in GATEWAY_PFADE:
            return JSONResponse({"jsonrpc": "2.0", "id": einzeln["id"],
                                 "error": {"code": -32601, "message": "Method not found"}}, status_code=200)
        if not oeffentlich and request.method == "POST" and methoden and all(m in OHNE_ANMELDUNG for m in methoden):
            request.state.agent = AgentContext()
            return await call_next(request)

        # Extract token from Authorization header
        auth_header = request.headers.get("authorization", "")
        token = ""
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]

        if not token:
            if streng:
                if request.method == "GET":
                    return JSONResponse({"error": "Method Not Allowed"}, status_code=405)
                ohne_token_vermerken(request, ",".join(m for m in methoden if m))       # #5871
                return JSONResponse(
                    {"error": "Authorization required"},
                    status_code=403,  # 403 not 401 — avoids OAuth trigger
                )
            # No token = anonymous (transition period). SICHTBAR machen, wer
            # das ueberhaupt nutzt: ohne diese Zeile ist "wir sehen keine
            # anonymen Aufrufe" kein Befund, sondern eine fehlende Messung
            # (#1462). Werkzeugname und Aufrufer-IP genuegen zur Entscheidung,
            # ob der strikte Modus jemanden abschneidet.
            try:
                _tool = ""
                if body_bytes:
                    _tool = ",".join(_aufgerufene_werkzeuge(_json.loads(body_bytes)))
                _peer = request.headers.get("x-forwarded-for") or (
                    request.client.host if request.client else "?")
                logger.warning(
                    "anonymous tools/call zugelassen (AUTH_REQUIRE_JWT=false): tool=%s von=%s",
                    _tool or "?", _peer)
            except Exception:
                pass
            request.state.agent = AgentContext()
            return await call_next(request)

        # Validate JWT (agentos_jwt, #3161)
        try:
            verbunden = assistent and _mit_bindung(token)
            if verbunden:
                claims = await _verbindung_pruefen(token)
            else:
                claims = await _pruefen(token)
                if _gebunden(claims):
                    raise _aj.TokenRejected("aud_mismatch")
                if assistent and assistent_client(claims) and await _zugang(token) != claims.get("aud"):
                    raise _aj.TokenRejected("aud_mismatch")
        except _aj.TokenRejected as e:
            # Das Modul protokolliert reason, sub und jti selbst, nie das Token.
            return JSONResponse({"error": f"Invalid token: {e.reason}", "reason": e.reason},
                                status_code=401)
        except (_aj.RevocationUnknown, _aj.KeysUnavailable) as e:
            # Schluessel oder Widerrufsstand fehlen (auth-api nicht erreichbar):
            # im strikten Modus 503, sonst wie bisher anonym (Uebergangsmodus).
            logger.error("JWT nicht pruefbar: %s", type(e).__name__)
            if streng:
                return JSONResponse({"error": "Auth service unavailable",
                                     "reason": type(e).__name__}, status_code=503)
            request.state.agent = AgentContext()
            return await call_next(request)

        agent = AgentContext(
            name=claims.get("agent_name", claims.get("sub", "")),
            agent_type=claims.get("agent_type", ""),
            role=claims.get("role", ""),
            department=claims.get("department", ""),
            tenant=claims.get("tenant", ""),
            permissions=_rechte_aus_claims(claims),
            authenticated=True,
        )
        request.state.agent = agent

        # Stash the raw JWT into ContextVars so tool functions further
        # downstream can read it for upstream API forwarding. Reset on
        # response (no token-leak between requests).
        _jwt_token = _current_jwt.set(token)
        _name_token = _current_agent_name.set(agent.name)
        _is_agent_token = _current_is_agent.set(
            claims.get("type") == "agent" and bool(claims.get("agent_name"))
        )
        _superadmin_token = _current_is_superadmin.set(claims.get("is_superadmin") is True)
        _tenants_token = _current_tenants.set(mandanten_aus_claims(claims))
        _home_tenant_token = _current_home_tenant.set(heimat_mandant_aus_claims(claims))
        _privat_token = _current_privat_claim.set(claims.get("privat") is True)       # 6701/I10
        _person_token = _current_person.set(person_aus_claims(claims))             # #4969
        _besitzer_token = _current_besitzer.set(None)                               # #6052
        _ki_token = _current_ki_analyse.set(ki_analyse_aus_rechten(agent.permissions))
        _perms_token = _current_permissions.set(tuple(agent.permissions))           # #4809

        # Permission check: server-level + tool-level
        mcp_server = _extract_mcp_server_from_path(request.url.path)
        if mcp_server and mandant_gesperrt(
            mcp_server, agent.tenant,
            ist_agent=claims.get("type") in ("agent", "service"),
            user_tids=_rollen_mandanten(claims),
            superadmin=claims.get("is_superadmin") is True,
        ):
            logger.warning(
                "Mandanten-Schranke: agent=%s tenant=%s mcp:%s abgewiesen",
                agent.name, agent.tenant, mcp_server,
            )
            return JSONResponse(
                {
                    "error": f"Permission denied: tenant '{agent.tenant}' has no access to mcp:{mcp_server}",
                    "agent": agent.name,
                    "code": "mandant_nicht_zugelassen",
                },
                status_code=403,
            )
        _trennung = assistent_trennung(mcp_server, claims, verbunden=verbunden)        # #7512, vor jeder anderen Freigabe
        if _trennung:
            logger.warning("Assistenten-Trennung: mcp:%s abgewiesen (%s)", mcp_server, _trennung)
            return JSONResponse({"error": f"Permission denied: mcp:{mcp_server}", "code": _trennung},
                                status_code=403)
        if mcp_server and _offen(mcp_server, claims.get("role") or agent.role):
            pass  # offener Server: jedes gueltige Agenten-JWT genuegt (nicht fuer Projektleiter, #3857)
        elif mcp_server:
            # 1. Server-level: does agent have ANY permission on this MCP?
            # Recognized claims:
            #   "*"                       — global wildcard
            #   "mcp:*"                   — all MCPs (2-part)
            #   "mcp:*:*"                 — all MCPs (3-part, architect)
            #   "mcp:<server>:*"          — full access to this MCP
            #   "mcp:<server>:<tool>"     — any specific tool on this MCP
            # The literal 2-part vs 3-part mismatch (mcp:* vs mcp:*:*)
            # silently broke architect-role agents — both forms now valid.
            server_prefix = f"mcp:{mcp_server}:"
            perms = _permissions_for_server(agent.permissions, mcp_server)
            has_any = any(
                p == "*" or p == "mcp:*" or p == "mcp:*:*" or p.startswith(server_prefix)
                for p in perms
            )
            if not has_any:
                logger.warning(
                    "RBAC denied (server): agent=%s role=%s mcp:%s",
                    agent.name, agent.role, mcp_server,
                )
                return JSONResponse(
                    {
                        "error": f"Permission denied: agent '{agent.name}' (role '{agent.role}') "
                                 f"does not have access to mcp:{mcp_server}",
                        "agent": agent.name,
                        "role": agent.role,
                        "required": f"mcp:{mcp_server}:*",
                    },
                    status_code=403,
                )

            # 2. Tool-level: check specific tool from the body we already parsed. Mit Platzhalter
            # fuer den Server nur noch die Werkzeuge, die ein ausdrueckliches Recht verlangen (#4188).
            _platzhalter = any(_match_permission(p, f"mcp:{mcp_server}:*") for p in perms)
            if body_bytes and (not _platzhalter or any(w[0] == mcp_server for w in NUR_AUSDRUECKLICH_WERKZEUGE)):
                try:
                    body_json = _json.loads(body_bytes)
                    # Jeder Aufruf eines Stapels einzeln.
                    for tool_name in _aufgerufene_werkzeuge(body_json):
                        if _platzhalter and not nur_ausdruecklich(mcp_server, tool_name):
                            continue
                        required_perm = " | ".join(
                            [f"mcp:{mcp_server}:{tool_name}"]
                            + [f"mcp:{mcp_server}:{s}" for s in _stufen_fuer(mcp_server, tool_name)])
                        if not tool_name or not _werkzeug_erlaubt(perms, mcp_server, tool_name):
                            logger.warning(
                                "RBAC denied (tool): agent=%s role=%s perm=%s",
                                agent.name, agent.role, required_perm,
                            )
                            if not tool_name:       # Aufruf ohne Namen: keine Rollensperre, Fehler wie bisher
                                return JSONResponse(
                                    {
                                        "jsonrpc": "2.0",
                                        "id": body_json.get("id") if isinstance(body_json, dict) else None,
                                        "error": {
                                            "code": -32600,
                                            "message": f"Permission denied: agent '{agent.name}' "
                                                       f"(role '{agent.role}') cannot call {required_perm}",
                                        },
                                    },
                                    status_code=403,
                                )
                            # #4171: Sperre nach Rolle bei gueltigem Token, als Werkzeugergebnis
                            return _rolle_gesperrt(body_json, agent.role, f"mcp:{mcp_server}:{tool_name}",
                                                   f"noetig: {required_perm}" if " | " in required_perm else "",
                                                   ausdruecklich=nur_ausdruecklich(mcp_server, tool_name),
                                                   erlaubt=erlaubte_werkzeuge(perms, mcp_server, tool_name))
                except Exception:
                    # Fail-closed: wirft die Pruefung unerwartet, wird der Aufruf
                    # abgewiesen statt ungeprueft durchgelassen (vorher `pass`).
                    logger.exception(
                        "RBAC tool check failed, denied: agent=%s role=%s mcp:%s",
                        agent.name, agent.role, mcp_server,
                    )
                    return JSONResponse(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": f"Permission check failed for agent '{agent.name}' "
                                           f"on mcp:{mcp_server}; call denied",
                            },
                        },
                        status_code=403,
                    )

        # #3987: Fuer Server mit Wirkung zaehlen zusaetzlich die AKTUELLEN Rechte (nur einengend).
        if is_tool_call and mcp_server in LIVE_RECHTE_SERVER and claims.get("type") == "agent":
            _abweisung = await _live_pruefung(agent, mcp_server, token, body_bytes)
            if _abweisung is not None:
                return _abweisung

        # Erlaubt: Aufrufer, Server, Werkzeug und gegriffenes Recht zaehlen (#2806).
        # Nur Werkzeugaufrufe -- tools/list & Co. waeren sonst leere Zeilen.
        if is_tool_call:
            _aufrufe_vermerken(agent, mcp_server, body_bytes)


        try:
            return await call_next(request)
        finally:
            # Reset ContextVars after request — prevents JWT bleed between calls
            try:
                _current_jwt.reset(_jwt_token)
                _current_agent_name.reset(_name_token)
                _current_is_agent.reset(_is_agent_token)
                _current_is_superadmin.reset(_superadmin_token)
                _current_tenants.reset(_tenants_token)
                _current_home_tenant.reset(_home_tenant_token)
                _current_privat_claim.reset(_privat_token)
                _current_person.reset(_person_token)
                _current_besitzer.reset(_besitzer_token)
                _current_ki_analyse.reset(_ki_token)
                _current_permissions.reset(_perms_token)
            except (LookupError, NameError):
                pass


# ──────────────────────────────────────────────────────────────
# Context propagation headers
# ──────────────────────────────────────────────────────────────

def get_agent_headers(request: Request) -> dict[str, str]:
    """Extract agent context from request and return headers for backend API calls.

    Add these headers to _fetch_json calls so backend APIs know who's calling.
    """
    agent: AgentContext = getattr(request.state, "agent", None) or AgentContext()
    if not agent.authenticated:
        return {}
    from agent_identity_header import set_agent_name
    return set_agent_name({
        "X-Agent-Role": agent.role,
        "X-Agent-Department": agent.department,
        "X-Agent-Tenant": agent.tenant or "",
    }, agent.name)
