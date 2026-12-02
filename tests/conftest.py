"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from hhd.testing import FakeScorer


@pytest.fixture
def fake_scorer() -> FakeScorer:
    """Deterministic marker-driven scorer (see ``hhd.testing``)."""
    return FakeScorer()
