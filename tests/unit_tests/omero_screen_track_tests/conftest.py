"""Shared fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _no_omero_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache folder depends on ``HOST`` (which CI sets); these need none."""
    monkeypatch.delenv("HOST", raising=False)
