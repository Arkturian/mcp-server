"""/health auf Mandanten-Gateways (Steward/Cloud 02.10.): Davids Gateway mountet per
MCP_SERVERS nur seine Dienste, /health probte trotzdem oneal-storage ohne Schluessel.
_fetch_json warf RuntimeError, gefangen wurde nur httpx.HTTPError -> 500.
Erwartet: nur gemountete Dienste werden geprobt, jeder Probenfehler wird 'degraded'."""
from __future__ import annotations
import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "cloud")
import server  # noqa: E402
from fastapi import HTTPException  # noqa: E402

# comm und business gehören dazu, sobald ihr Schlüssel gesetzt ist. In der CI ist
# er gesetzt, ohne Attrappe fragte der Offline-Test dann live comm-api /health ab
# und wurde bei jedem Neustart von comm rot (06.12.2026). Der Test setzt die
# Schlüssel deshalb selbst und ersetzt alle Proben.
_PROBEN = ("storage_service_health", "storage_kg_probe", "oneal_service_ping", "oneal_storage_kg_stats",
           "artrack_service_health", "content_service_health", "tree_service_health",
           "business_service_health", "comm_service_health")


def _alle_gruen():
    return {n: AsyncMock(return_value={"ok": True}) for n in _PROBEN}


class HealthMountedOnlyTests(unittest.TestCase):
    def _lauf(self, enabled, mocks):
        with patch.object(server, "ENABLED_MCPS", enabled), \
             patch.object(server, "COMM_API_KEY", "test-schluessel"), \
             patch.object(server, "BUSINESS_API_KEYS", {"test": "test-schluessel"}), \
             patch.multiple(server, **mocks):
            return asyncio.run(server.health())

    def test_nicht_gemountete_dienste_werden_nicht_geprobt(self):
        mocks = _alle_gruen()
        mocks["oneal_storage_kg_stats"] = AsyncMock(side_effect=RuntimeError("Upstream 401: Invalid API key"))
        out = self._lauf({"cloud", "content", "storage", "tree"}, mocks)
        self.assertEqual(out["status"], "healthy")
        mocks["oneal_storage_kg_stats"].assert_not_awaited()
        mocks["artrack_service_health"].assert_not_awaited()
        self.assertEqual(set(out) - {"status"}, {"storage", "storage_kg", "content", "tree"})  # storage_kg: #4826
        # Kundeninstanz: kein Betreibername in den Pruefungen (Cloud 18.11., P3 hielt es fuer ein Leck)
        self.assertFalse([k for k in out if "arkturian" in k])

    def test_runtime_error_wird_degraded_statt_500(self):
        mocks = _alle_gruen()
        mocks["storage_service_health"] = AsyncMock(side_effect=RuntimeError("Upstream 401: Invalid API key"))
        with self.assertRaises(HTTPException) as ctx:
            self._lauf({"storage", "content"}, mocks)
        self.assertEqual(ctx.exception.status_code, 207)
        self.assertIn("Invalid API key", ctx.exception.detail["storage_error"])

    def test_ohne_filter_wird_alles_geprobt(self):
        mocks = _alle_gruen()
        out = self._lauf(None, mocks)
        self.assertEqual(out["status"], "healthy")
        for m in mocks.values():
            m.assert_awaited()


if __name__ == "__main__":
    unittest.main()
