"""#4763: storage calls carry X-Caller-Ki-Analyse: 1 only for callers allowed to
order paid AI analysis: the right storage:ki:analyse (also via a wildcard that
covers it) or a right on the whole storage server. Tool arguments or extra
headers can never set it; assets_fetch no longer analyzes by default.
"""
import inspect
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402


@pytest.mark.parametrize("perms,expected", [
    (["storage:ki:analyse"], True),
    (["storage:*"], True),
    (["*"], True),
    (["mcp:storage:*"], True),
    (["mcp:*:*"], True),
    (["mcp:*"], True),
    (["mcp:storage:assets_upload_ticket", "mcp:storage:assets_get"], False),
    (["mcp:content:*", "mcp:storage:assets_fetch"], False),
    (["storage:ki"], False),
    (["storage:ki:analyse:mehr"], False),
    (["mcp:storage"], False),
    ([], False),
    (None, False),
])
def test_right_from_permissions(perms, expected):
    assert auth.ki_analyse_aus_rechten(perms) is expected


@pytest.fixture
def ki():
    tokens = []

    def setze(value):
        tokens.append(auth._current_ki_analyse.set(value))
    yield setze
    for t in reversed(tokens):
        auth._current_ki_analyse.reset(t)


def test_header_only_with_the_right(ki):
    ki(True)
    assert server._storage_headers()["X-Caller-Ki-Analyse"] == "1"
    ki(False)
    assert "X-Caller-Ki-Analyse" not in server._storage_headers()


@pytest.mark.parametrize("name", ["X-Caller-Ki-Analyse", "x-caller-ki-analyse", "X-CALLER-KI-ANALYSE"])
def test_extra_headers_cannot_set_it(ki, name):
    ki(False)
    assert not any(k.lower() == "x-caller-ki-analyse" for k in server._storage_headers({name: "1"}))


def test_default_is_no_right():
    assert auth.current_caller_ki_analyse() is False


def test_assets_fetch_does_not_analyze_by_default():
    fn = getattr(server.storage_assets_fetch, "fn", server.storage_assets_fetch)
    assert inspect.signature(fn).parameters["analyze"].default is False
