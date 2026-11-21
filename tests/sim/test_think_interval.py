import numpy as np

from evolution import config
from evolution.sim import act_kernel
from evolution.sim import simulation as simulation_module
from evolution.sim.simulation import Simulation
from evolution.species import CARNIVORE, HERBIVORE
from evolution.world.creature import Creature
from evolution.world.food import Food
from evolution.world.world import World

WORLD_BOUNDS = (config.WORLD_WIDTH, config.WORLD_HEIGHT)


def _make_sim():
    populations = {HERBIVORE: [Creature(HERBIVORE, WORLD_BOUNDS) for _ in range(3)],
                   CARNIVORE: [Creature(CARNIVORE, WORLD_BOUNDS)]}
    return Simulation(World(WORLD_BOUNDS, populations, [Food(WORLD_BOUNDS) for _ in range(5)]))


def _count_thinking(monkeypatch, sim):
    ticks = []
    perceive = sim.world.perceive

    def counting():
        ticks.append(sim.tick)
        return perceive()

    monkeypatch.setattr(sim.world, "perceive", counting)
    return ticks


def test_interval_one_thinks_every_tick(monkeypatch):
    monkeypatch.setattr(simulation_module, "THINK_INTERVAL", 1)
    sim = _make_sim()
    ticks = _count_thinking(monkeypatch, sim)
    for _ in range(4):
        sim.step()
    assert ticks == [1, 2, 3, 4]
    assert sim._last_outputs is None


def test_interval_two_thinks_on_the_first_and_even_ticks(monkeypatch):
    monkeypatch.setattr(simulation_module, "THINK_INTERVAL", 2)
    sim = _make_sim()
    ticks = _count_thinking(monkeypatch, sim)
    for _ in range(6):
        sim.step()
    assert ticks == [1, 2, 4, 6]


def test_recalled_tick_acts_on_the_last_outputs(monkeypatch):
    monkeypatch.setattr(simulation_module, "THINK_INTERVAL", 2)
    acted = []
    original = act_kernel.act_all

    def recording(world, creatures, outputs):
        acted.append(np.array(outputs))
        return original(world, creatures, outputs)

    monkeypatch.setattr(act_kernel, "act_all", recording)
    sim = _make_sim()
    for _ in range(3):
        sim.step()
    assert len(acted) == 3
    assert np.array_equal(acted[2], acted[1])


def test_a_creature_without_outputs_makes_the_tick_think(monkeypatch):
    monkeypatch.setattr(simulation_module, "THINK_INTERVAL", 2)
    sim = _make_sim()
    for _ in range(2):
        sim.step()
    sim.world.populations[HERBIVORE].append(Creature(HERBIVORE, WORLD_BOUNDS))
    ticks = _count_thinking(monkeypatch, sim)
    sim.step()
    assert ticks == [3]
