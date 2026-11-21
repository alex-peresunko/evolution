from types import SimpleNamespace

import pytest

from evolution import config
from evolution.sim.curriculum import Curriculum, factor
from evolution.species import ALL_SPECIES, CARNIVORE, HERBIVORE
from evolution.world import collision, creature


def _sim(tick=0):
    return SimpleNamespace(tick=tick, food_factor=1.0)


def _die(curriculum, species, age, times=1):
    for _ in range(times):
        curriculum.creature_retired(_sim(), SimpleNamespace(species=species, age=age), "starved")


def _every_species_dies(curriculum, age, times):
    for species in ALL_SPECIES:
        _die(curriculum, species, age, times)


def test_factor_runs_from_easy_to_exactly_one():
    assert factor(2.0, 0.0) == 2.0
    assert factor(0.25, 0.0) == 0.25
    assert factor(0.25, 1.0) == 1.0
    assert factor(2.0, 0.5) == 1.5


def test_apply_scales_the_rules():
    sim = _sim()
    Curriculum(0.0).apply(sim)
    assert sim.food_factor == config.CURRICULUM_EASY_FOOD
    assert creature.HEALTH_LOSS_PER_TICK == pytest.approx(
        config.HEALTH_LOSS_PER_TICK * config.CURRICULUM_EASY_UPKEEP)
    assert creature.THIRST_HEALTH_PENALTY == pytest.approx(
        config.THIRST_HEALTH_PENALTY * config.CURRICULUM_EASY_THIRST)
    assert collision.IMPACT_DAMAGE == pytest.approx(
        config.IMPACT_DAMAGE * config.CURRICULUM_EASY_IMPACT)

    Curriculum(1.0).apply(sim)
    assert creature.HEALTH_LOSS_PER_TICK == config.HEALTH_LOSS_PER_TICK
    assert creature.THIRST_HEALTH_PENALTY == config.THIRST_HEALTH_PENALTY
    assert collision.IMPACT_DAMAGE == config.IMPACT_DAMAGE
    assert sim.food_factor == 1.0


def test_moving_average_of_age_at_death():
    c = Curriculum()
    _die(c, HERBIVORE, 100)
    assert c.mean_age[HERBIVORE] == 100
    _die(c, HERBIVORE, 200)
    assert c.mean_age[HERBIVORE] == pytest.approx(100 + config.CURRICULUM_AGE_SMOOTHING * 100)
    assert c.deaths[HERBIVORE] == 2
    assert c.mean_age[CARNIVORE] is None


def test_raises_when_every_species_lives_long():
    c = Curriculum(0.5)
    _every_species_dies(c, config.CURRICULUM_TARGET_AGE, config.CURRICULUM_MIN_DEATHS)
    sim = _sim(tick=config.CURRICULUM_INTERVAL)
    c.deaths_processed(sim)
    assert c.difficulty == pytest.approx(0.5 + config.CURRICULUM_STEP)
    assert sim.food_factor == pytest.approx(factor(config.CURRICULUM_EASY_FOOD, c.difficulty))


def test_lowers_when_one_species_dies_young():
    c = Curriculum(0.5)
    _every_species_dies(c, config.CURRICULUM_TARGET_AGE, config.CURRICULUM_MIN_DEATHS)
    _die(c, CARNIVORE, config.CURRICULUM_TARGET_AGE * config.CURRICULUM_EASE_BELOW - 1,
         config.CURRICULUM_MIN_DEATHS * 50)
    c.deaths_processed(_sim(tick=config.CURRICULUM_INTERVAL))
    assert c.difficulty == pytest.approx(0.5 - config.CURRICULUM_STEP)


def test_holds_inside_the_band_off_interval_and_before_enough_deaths():
    sim = _sim(tick=config.CURRICULUM_INTERVAL)

    inside = Curriculum(0.5)
    _every_species_dies(inside, config.CURRICULUM_TARGET_AGE * 0.9, config.CURRICULUM_MIN_DEATHS)
    inside.deaths_processed(sim)
    assert inside.difficulty == 0.5

    off_interval = Curriculum(0.5)
    _every_species_dies(off_interval, config.CURRICULUM_TARGET_AGE, config.CURRICULUM_MIN_DEATHS)
    off_interval.deaths_processed(_sim(tick=config.CURRICULUM_INTERVAL + 1))
    assert off_interval.difficulty == 0.5

    too_few = Curriculum(0.5)
    _every_species_dies(too_few, config.CURRICULUM_TARGET_AGE, config.CURRICULUM_MIN_DEATHS - 1)
    too_few.deaths_processed(sim)
    assert too_few.difficulty == 0.5

    assert sim.food_factor == 1.0


def test_clamped_to_zero_and_one():
    high = Curriculum(1.0)
    _every_species_dies(high, config.CURRICULUM_TARGET_AGE * 10, config.CURRICULUM_MIN_DEATHS)
    high.deaths_processed(_sim(tick=config.CURRICULUM_INTERVAL))
    assert high.difficulty == 1.0

    low = Curriculum(0.0)
    _every_species_dies(low, 1, config.CURRICULUM_MIN_DEATHS)
    low.deaths_processed(_sim(tick=config.CURRICULUM_INTERVAL))
    assert low.difficulty == 0.0
