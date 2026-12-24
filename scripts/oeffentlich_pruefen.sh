#!/usr/bin/env bash
# #5168: Prueft das Gateway so, wie ein Agent es erreicht: ueber nginx und den oeffentlichen Namen.
#
# Health (localhost:8004) und mcp-werkzeuge-zaehlen fragen lokal und sehen die Host-Pruefung von
# mcp >= 1.24 nicht. Am 05.12.2026 war Health 200, waehrend jeder MCP-Aufruf ueber mcp.arkturian.com
# 421 "Invalid Host header" bekam (am Hub fehlte MCP_ALLOWED_HOSTS).
#
# Aufruf:  oeffentlich_pruefen.sh <URL eines MCP-Servers, z. B. https://mcp.arkturian.com/cloud/>
# Schickt einen anonymen JSON-RPC-ping. Exit 0 nur bei 2xx. Exit 1 bei 421, bei abgewiesenem Host oder
# Origin, bei jeder anderen Antwort und wenn der Name nicht erreichbar ist. Kein Wiederholen.
# Fuer die Pruefung von Hand. Der Deploy am Hub macht dieselbe selbst (MCP_PROBE in agentos-betrieb, #5382).
set -u
url="${1:?Aufruf: oeffentlich_pruefen.sh <URL>}"

antwort="$(curl -s --max-time 10 -w '\n%{http_code}' -X POST "$url" \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"ping"}')" || antwort=$'\n000'
code="${antwort##*$'\n'}"
rumpf="${antwort%$'\n'*}"

case "$rumpf" in
  *"Invalid Host header"*|*"Invalid Origin header"*)
    echo "oeffentlich_pruefen: $url abgewiesen ($code: ${rumpf:0:80}) -- MCP_ALLOWED_HOSTS am Dienst pruefen" >&2
    exit 1 ;;
esac
case "$code" in
  2??) echo "oeffentlich_pruefen: $url $code"; exit 0 ;;
  000) echo "oeffentlich_pruefen: $url nicht erreichbar" >&2; exit 1 ;;
  *)   echo "oeffentlich_pruefen: $url antwortet $code (erwartet 2xx)" >&2; exit 1 ;;
esac
