from evolution import config
from evolution.sim import chronicle as chronicle_module
from evolution.sim.chronicle import Chronicle
from evolution.sim.events import SimulationListener
from evolution.sim.simulation import Simulation
from evolution.species import CARNIVORE, HERBIVORE
from evolution.world.creature import Creature
from evolution.world.food import Food
from evolution.world.world import World

WORLD_BOUNDS = (config.WORLD_WIDTH, config.WORLD_HEIGHT)


def _make_sim(n_herbs=2, n_carns=1, n_food=5):
    populations = {HERBIVORE: [Creature(HERBIVORE, WORLD_BOUNDS) for _ in range(n_herbs)],
                   CARNIVORE: [Creature(CARNIVORE, WORLD_BOUNDS) for _ in range(n_carns)]}
    food = [Food(WORLD_BOUNDS) for _ in range(n_food)]
    return Simulation(World(WORLD_BOUNDS, populations, food))


def test_pack_kill_is_reported_with_the_last_biter_as_subject():
    sim = _make_sim(n_herbs=1, n_carns=2)
    chronicle = Chronicle()
    h = sim.world.herbivores[0]
    c1, c2 = sim.world.carnivores
    sim.world.tick = 500
    h.recent_biters = {c1: 490, c2: 495}
    chronicle.creature_retired(sim, h, "bitten")
    (event,) = chronicle.events
    assert event.kind == "pack_kill"
    assert "Pack of 2" in event.text
    assert event.subject is c2
    assert event.pos == (h.pos.x, h.pos.y)


def test_solo_bite_and_stale_biters_are_not_reported():
    sim = _make_sim(n_herbs=1, n_carns=2)
    chronicle = Chronicle()
    h = sim.world.herbivores[0]
    c1, c2 = sim.world.carnivores
    sim.world.tick = 500
    h.recent_biters = {c1: 495, c2: 100}
    chronicle.creature_retired(sim, h, "bitten")
    assert not chronicle.events


def test_mob_and_single_trample_kills():
    sim = _make_sim(n_herbs=2, n_carns=2)
    chronicle = Chronicle()
    h1, h2 = sim.world.herbivores
    c1, c2 = sim.world.carnivores
    sim.world.tick = 500
    c1.recent_tramplers = {h1: 490, h2: 495}
    c2.recent_tramplers = {h1: 490}
    chronicle.creature_retired(sim, c1, "trampled")
    chronicle.creature_retired(sim, c2, "trampled")
    mob, single = chronicle.events
    assert mob.kind == "mob_kill"
    assert single.kind == "trample_kill"


def test_longevity_record_needs_the_minimum():
    sim = _make_sim(n_herbs=1, n_carns=0)
    chronicle = Chronicle()
    h = sim.world.herbivores[0]
    sim.stats[HERBIVORE].max_age = 1000
    h.age = 5000
    chronicle.creature_retired(sim, h, "old_age")
    assert not chronicle.events

    sim.stats[HERBIVORE].max_age = 3000
    chronicle.creature_retired(sim, h, "old_age")
    (event,) = chronicle.events
    assert event.kind == "longevity"

    sim.stats[HERBIVORE].max_age = 3000
    h.age = 2500
    chronicle.creature_retired(sim, h, "old_age")
    assert len(chronicle.events) == 1


def test_lineage_lost_and_dominant(monkeypatch):
    monkeypatch.setattr(chronicle_module, "CHRONICLE_LINEAGE_MIN_PEAK", 2)
    monkeypatch.setattr(chronicle_module, "CHRONICLE_DOMINANT_MIN_POP", 2)
    sim = _make_sim(n_herbs=4, n_carns=0)
    chronicle = Chronicle()
    herbs = sim.world.herbivores

    for h, lineage in zip(herbs, [1, 1, 2, 3]):
        h.lineage = lineage
    chronicle.scan_lineages(sim)
    assert not chronicle.events

    for h, lineage in zip(herbs, [2, 2, 2, 3]):
        h.lineage = lineage
    chronicle.scan_lineages(sim)
    lost, dominant = chronicle.events
    assert lost.kind == "lineage_lost" and "#1" in lost.text
    assert dominant.kind == "lineage_dominant"
    assert dominant.subject.lineage == 2

    chronicle.scan_lineages(sim)
    assert len(chronicle.events) == 2


def test_extinction_and_generation_milestone():
    sim = _make_sim(n_herbs=1, n_carns=0)
    chronicle = Chronicle()
    sim.world.tick = 1

    chronicle.extinction(sim, CARNIVORE)
    (event,) = chronicle.events
    assert event.kind == "extinction"
    assert event.text.startswith("Carnivores went extinct")

    sim.generation = 150
    chronicle.deaths_processed(sim)
    assert len(chronicle.events) == 1

    sim.generation = 201
    chronicle.deaths_processed(sim)
    assert chronicle.events[-1].text == "Generation 201 reached"
    count = len(chronicle.events)

    chronicle.deaths_processed(sim)
    assert len(chronicle.events) == count


def test_simulation_notifies_creature_retired_before_stats():
    class Spy(SimulationListener):
        def __init__(self):
            self.seen = []

        def creature_retired(self, sim, c, cause):
            self.seen.append((cause, sim.stats[c.species].deaths[cause]))

    sim = _make_sim(n_herbs=1, n_carns=0)
    spy = Spy()
    sim.listeners.append(spy)
    h = sim.world.herbivores[0]
    cause = h.death_cause(sim.tick)
    h.health = 0
    sim._retire_the_dead()
    assert spy.seen == [(cause, 0)]
    assert sim.stats[HERBIVORE].deaths[cause] == 1


def test_record_set_is_rate_limited():
    sim = _make_sim(n_herbs=1, n_carns=0)
    chronicle = Chronicle()
    h = sim.world.herbivores[0]

    sim.world.tick = 2000
    chronicle.creature_retired(sim, h, "starved")
    chronicle.record_set(sim, HERBIVORE)
    (event,) = chronicle.events
    assert event.kind == "record"
    assert event.pos == (h.pos.x, h.pos.y)

    sim.world.tick = 2500
    chronicle.record_set(sim, HERBIVORE)
    assert len(chronicle.events) == 1

    sim.world.tick = 3100
    chronicle.record_set(sim, HERBIVORE)
    assert len(chronicle.events) == 2
