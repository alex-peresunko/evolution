import pytest

from evolution.sim.curriculum import SCALED


@pytest.fixture(autouse=True)
def _restore_curriculum_rules(monkeypatch):
    """A curriculum overwrites module globals; undo that after every test."""
    for module, name in SCALED:
        monkeypatch.setattr(module, name, getattr(module, name))
