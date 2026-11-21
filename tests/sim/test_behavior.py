import numpy as np
import pytest

from evolution import config
from evolution.brain.layout import INPUTS as IN
from evolution.sim.behavior import BEHAVIORS, behavior
from evolution.species import CARNIVORE, HERBIVORE
from evolution.world.creature import Creature

WORLD_BOUNDS = (config.WORLD_WIDTH, config.WORLD_HEIGHT)


def _row(**values):
    x = np.ones(config.BRAIN_INPUTS)
    for name in ("smell_strength", "carcass_smell_strength", "hurt", "touch_other", "thirst"):
        x[getattr(IN, name)] = 0.0
    for name, value in values.items():
        x[getattr(IN, name)] = value
    return x


def _creature(species, row, pace):
    c = Creature(species, WORLD_BOUNDS)
    c._brain_io = (row, None)
    c.max_speed = 2.0
    c.current_speed = 2.0 * pace
    return c


def _label(c):
    doing = behavior(c)
    assert doing in BEHAVIORS
    return doing


def test_before_the_first_tick_is_wandering():
    c = Creature(HERBIVORE, WORLD_BOUNDS)
    assert c.brain_inputs is None
    assert _label(c) == "wandering"


def test_stunned_wins_over_eating():
    c = _creature(HERBIVORE, _row(), 0.0)
    c.stunned_ticks = 5
    c.eating_ticks = 3
    assert _label(c) == "stunned"
    c.stunned_ticks = 0
    assert _label(c) == "eating"


@pytest.mark.parametrize(("pace", "expected"), [(0.8, "fleeing"), (0.3, "wandering")])
def test_hurt_herbivore_running_is_fleeing(pace, expected):
    c = _creature(HERBIVORE, _row(hurt=1.0), pace)
    assert _label(c) == expected


@pytest.mark.parametrize(("smell", "expected"), [(0.7, "fleeing"), (0.5, "wandering")])
def test_predator_smell_makes_a_running_herbivore_flee(smell, expected):
    c = _creature(HERBIVORE, _row(smell_strength=smell), 0.8)
    assert _label(c) == expected


@pytest.mark.parametrize(("pace", "expected"), [(0.8, "chasing"), (0.3, "stalking")])
def test_carnivore_with_prey_in_reach(pace, expected):
    c = _creature(CARNIVORE, _row(target_dist=0.4), pace)
    assert _label(c) == expected


def test_carnivore_tracks_smell_and_scavenges_carcasses():
    assert _label(_creature(CARNIVORE, _row(smell_strength=0.2), 0.3)) == "tracking"
    assert _label(_creature(CARNIVORE, _row(carcass_dist=0.5), 0.3)) == "scavenging"


def test_swimming():
    c = _creature(HERBIVORE, _row(), 0.5)
    c.in_water = True
    assert _label(c) == "swimming"


def test_seeking_water_when_thirsty():
    assert _label(_creature(HERBIVORE, _row(thirst=0.8, water_dist=0.5), 0.5)) == "seeking water"


def test_courting_when_steered_toward_a_mate():
    c = _creature(HERBIVORE, _row(), 0.5)
    c.mate_override = True
    assert _label(c) == "courting"


def test_foraging_on_food_in_reach():
    assert _label(_creature(HERBIVORE, _row(target_dist=0.5), 0.5)) == "foraging"


@pytest.mark.parametrize(("pace", "expected"), [(0.05, "resting"), (0.5, "wandering")])
def test_resting_and_wandering_by_pace(pace, expected):
    assert _label(_creature(HERBIVORE, _row(), pace)) == expected
