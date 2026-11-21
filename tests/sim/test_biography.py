from types import SimpleNamespace

from evolution import config
from evolution.sim import simulation as simulation_module
from evolution.sim.biography import BiographyBook, killer
from evolution.sim.chronicle import Chronicle
from evolution.sim.events import SimulationListener
from evolution.sim.names import creature_name
from evolution.sim.simulation import Simulation
from evolution.species import CARNIVORE, HERBIVORE
from evolution.world.creature import Creature
from evolution.world.food import Food
from evolution.world.world import World

BOUNDS = (1000, 1000)
WORLD_BOUNDS = (config.WORLD_WIDTH, config.WORLD_HEIGHT)


def _make_sim(n_herbs=2, n_carns=1, n_food=5):
    populations = {HERBIVORE: [Creature(HERBIVORE, WORLD_BOUNDS) for _ in range(n_herbs)],
                   CARNIVORE: [Creature(CARNIVORE, WORLD_BOUNDS) for _ in range(n_carns)]}
    food = [Food(WORLD_BOUNDS) for _ in range(n_food)]
    return Simulation(World(WORLD_BOUNDS, populations, food))


def test_killer_is_the_last_attacker():
    h = Creature(HERBIVORE, BOUNDS)
    c1, c2 = Creature(CARNIVORE, BOUNDS), Creature(CARNIVORE, BOUNDS)
    h.recent_biters = {c1: 490, c2: 495}
    assert killer(h, "bitten") is c2
    assert killer(h, "starved") is None
    h.recent_biters = {}
    assert killer(h, "bitten") is None


def test_kill_is_credited_and_the_dead_are_forgotten():
    sim = SimpleNamespace(tick=500)
    book = BiographyBook()
    h = Creature(HERBIVORE, BOUNDS)
    c1 = Creature(CARNIVORE, BOUNDS)
    h.recent_biters = {c1: 495}
    book.creature_retired(sim, h, "bitten")
    assert book.of(c1)["kills"] == 1

    book.creature_retired(sim, c1, "starved")
    assert c1.id not in book.kills


def test_children_counted_for_both_parents():
    sim = SimpleNamespace(tick=500)
    book = BiographyBook()
    p1, p2, p3 = (Creature(HERBIVORE, BOUNDS) for _ in range(3))
    child = Creature(HERBIVORE, BOUNDS)
    child.parent_ids = (p1.id, p2.id)
    child2 = Creature(HERBIVORE, BOUNDS)
    child2.parent_ids = (p1.id, p3.id)
    book.creatures_born(sim, [child, child2])
    assert book.of(p1)["children"] == 2
    assert book.of(p2)["children"] == 1
    assert book.of(p3)["children"] == 1


def test_notable_death_gets_an_obituary():
    sim = SimpleNamespace(tick=500)
    chronicle = Chronicle()
    book = BiographyBook(chronicle)
    c = Creature(HERBIVORE, BOUNDS)
    book.kills[c.id] = config.BIO_NOTABLE_KILLS
    book.creature_retired(sim, c, "old_age")
    (event,) = chronicle.events
    assert event.kind == "obituary"
    assert event.text.startswith(creature_name(c))
    assert "old age" in event.text

    other = Creature(HERBIVORE, BOUNDS)
    book.creature_retired(sim, other, "old_age")
    assert len(chronicle.events) == 1


def test_simulation_notifies_creatures_born(monkeypatch):
    class Spy(SimulationListener):
        def __init__(self):
            self.seen = []

        def creatures_born(self, sim, offspring):
            self.seen.append(offspring)

    sim = _make_sim(n_herbs=0, n_carns=0)
    spy = Spy()
    sim.listeners.append(spy)
    child = Creature(HERBIVORE, WORLD_BOUNDS)

    monkeypatch.setattr(simulation_module, "breed", lambda world: [child])
    sim._breed()
    assert spy.seen == [[child]]

    monkeypatch.setattr(simulation_module, "breed", lambda world: [])
    sim._breed()
    assert spy.seen == [[child]]
