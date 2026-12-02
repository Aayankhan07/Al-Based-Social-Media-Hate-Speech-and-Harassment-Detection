"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from hhd.testing import FakeScorer


@pytest.fixture(autouse=True)
def _no_reasoner_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry backoff is real time.sleep; tests should not wait on it."""
    monkeypatch.setenv("HHD_REASONER_BACKOFF_S", "0")


@pytest.fixture
def fake_scorer() -> FakeScorer:
    """Deterministic marker-driven scorer (see ``hhd.testing``)."""
    return FakeScorer()


@pytest.fixture
def tmp_dir():
    """A temporary directory as a Path (tempfile-based; works without pytest's tmp_path cache)."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        yield Path(d)
