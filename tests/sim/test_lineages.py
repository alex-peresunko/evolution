from types import SimpleNamespace

import pytest

from evolution.config import LINEAGE_SAMPLE_INTERVAL
from evolution.sim import lineages as lineages_module
from evolution.species import CARNIVORE, HERBIVORE


def _world(herbivore_lineages, carnivore_lineages=()):
    pops = {
        HERBIVORE: [SimpleNamespace(lineage=lin, species=HERBIVORE) for lin in herbivore_lineages],
        CARNIVORE: [SimpleNamespace(lineage=lin, species=CARNIVORE) for lin in carnivore_lineages],
    }
    return SimpleNamespace(population=lambda species: pops[species])


@pytest.fixture
def two_slots(monkeypatch):
    monkeypatch.setattr(lineages_module, "LINEAGE_SLOTS", 2)


def test_largest_lineages_get_slots_and_shares_sum_to_one(two_slots):
    tracker = lineages_module.LineageTracker()
    tracker.sample(_world([1, 1, 1, 2, 2, 3]))
    assert set(tracker.slots[HERBIVORE].values()) == {0, 1}
    assert tracker.slots[HERBIVORE][1] == 0
    assert tracker.slot(SimpleNamespace(lineage=3, species=HERBIVORE)) is None
    herb = tracker.history[HERBIVORE][-1]
    assert herb == pytest.approx((0.5, 2 / 6, 1 / 6))
    assert tracker.history[CARNIVORE][-1] == (0.0, 0.0, 0.0)


def test_a_lineage_keeps_its_slot_while_in_the_top(two_slots):
    tracker = lineages_module.LineageTracker()
    tracker.sample(_world([1, 1, 2]))
    tracker.sample(_world([1, 2, 2, 2, 3]))
    assert tracker.slots[HERBIVORE][1] == 0
    assert tracker.slots[HERBIVORE][2] == 1


def test_freed_slot_is_reused_least_recently_freed_first(two_slots):
    tracker = lineages_module.LineageTracker()
    tracker.sample(_world([1, 1, 2]))
    tracker.sample(_world([2, 2, 3]))
    assert tracker.slots[HERBIVORE][3] == 0
    tracker.sample(_world([3, 3, 4]))
    assert tracker.slots[HERBIVORE][4] == 1


def test_deaths_processed_samples_on_the_interval(two_slots):
    tracker = lineages_module.LineageTracker()
    world = _world([1, 2])
    tracker.deaths_processed(SimpleNamespace(tick=LINEAGE_SAMPLE_INTERVAL - 1, world=world))
    assert len(tracker.history[HERBIVORE]) == 0
    tracker.deaths_processed(SimpleNamespace(tick=LINEAGE_SAMPLE_INTERVAL, world=world))
    assert len(tracker.history[HERBIVORE]) == 1
    assert len(tracker.history[CARNIVORE]) == 1


def test_history_is_bounded(monkeypatch, two_slots):
    monkeypatch.setattr(lineages_module, "LINEAGE_HISTORY", 3)
    tracker = lineages_module.LineageTracker()
    for _ in range(5):
        tracker.sample(_world([1]))
    assert len(tracker.history[HERBIVORE]) == 3
