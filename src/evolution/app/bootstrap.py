"""Building a ready-to-run Simulation, the same way for every entry script."""
from ..config import (
    CURRICULUM_ENABLED,
    CURRICULUM_FRESH_DIFFICULTY,
    NUM_FOOD,
    WORLD_HEIGHT,
    WORLD_WIDTH,
)
from ..persistence.brain_history import archive_after_start
from ..persistence.brain_store import (
    SAVE_DIR,
    brain_from_data,
    load_brain,
    read_brain_data,
    read_saved_history,
    read_saved_score,
)
from ..sim.curriculum import Curriculum
from ..sim.populations import founders
from ..sim.records import Record
from ..sim.simulation import Simulation
from ..species import ALL_SPECIES
from ..world.geometry import HEADLESS
from ..world.world import World
from ..world.worldgen import generate_lakes, generate_obstacles

WORLD_BOUNDS = (WORLD_WIDTH, WORLD_HEIGHT)


def read_progenitor(species, source):
    """The species' saved best brain in folder `source` as a Record (score unset), or None when
    source is None or holds no brain for it."""
    if source is None:
        return None
    try:
        brain, generation, genes = load_brain(species.brain_file, save_dir=source)
    except FileNotFoundError:
        return None
    return Record(score=None, brain=brain, genes=genes, generation=generation)


def load_progenitor(species, source):
    """read_progenitor, announcing which population it starts."""
    progenitor = read_progenitor(species, source)
    if progenitor is None:
        print(f"No saved brain found for {species.plural}. Creating a new random population.")
    else:
        print(f"Loading initial {species.name} population from {species.brain_file} "
              f"(Gen {progenitor.generation}).")
    return progenitor


def start_populations(source, world_bounds=WORLD_BOUNDS, *, geometry=HEADLESS):
    """({species: population}, generation) from the brain files in `source`, or random
    populations when it is None. Each loaded population starts with the unmutated progenitor."""
    populations, generations = {}, []
    for species in ALL_SPECIES:
        progenitor = load_progenitor(species, source)
        populations[species] = founders(species, world_bounds, progenitor=progenitor,
                                        geometry=geometry)
        generations.append(progenitor.generation if progenitor else 1)
    return populations, max(generations)


def build_world(populations, world_bounds=WORLD_BOUNDS, *, geometry=HEADLESS):
    obstacles = generate_obstacles(world_bounds, geometry)
    world = World(world_bounds, populations, [], obstacles,
                  generate_lakes(world_bounds, obstacles), geometry=geometry)
    world.food = [world.spawn_food(anywhere=True) for _ in range(NUM_FOOD)]
    return world


def restore_progress(sim, species, progenitor, source=SAVE_DIR):
    """Continue where a saved run left off: seed the Hall of Fame with the file's score (so new
    chart samples don't drop to 0) and restore its chart histories. `progenitor` (a Creature or
    Record) is the brain loaded from that file."""
    filename = species.brain_file
    _continue_from(sim, species, progenitor, read_saved_score(filename, save_dir=source),
                   read_saved_history(filename, save_dir=source))


def _continue_from(sim, species, progenitor, score, history):
    if score is not None:
        sim.hall_of_fame[species].seed(Record(score, progenitor.brain.copy(),
                                              dict(progenitor.genes or {}),
                                              progenitor.generation))
    sim.stats.restore(species, history or {})


def start_simulation(source, *, geometry=HEADLESS, listeners=(), world_bounds=WORLD_BOUNDS):
    """A Simulation started from the brain files in `source` (None: random brains)."""
    populations, generation = start_populations(source, world_bounds, geometry=geometry)
    sim = Simulation(build_world(populations, world_bounds, geometry=geometry), generation,
                     listeners)
    restored = 0
    if source is not None:
        for species in ALL_SPECIES:
            population = sim.world.population(species)
            # population[0] is the unmutated progenitor founders() puts first.
            if population and read_saved_score(species.brain_file, save_dir=source) is not None:
                restore_progress(sim, species, population[0], source)
                restored += 1
    if CURRICULUM_ENABLED:
        sim.curriculum = Curriculum(1.0 if restored == len(ALL_SPECIES)
                                    else CURRICULUM_FRESH_DIFFICULTY)
        sim.listeners.append(sim.curriculum)
        sim.curriculum.apply(sim)
    return sim


def reload_population(sim, species, source=SAVE_DIR, data=None):
    """Replace the species with founders from its brain file in `source` (or from `data`, that
    file already parsed) and continue that file's progress. Returns the progenitor Record, or
    None (nothing changed) without a file."""
    if data is None:
        data = read_brain_data(species.brain_file, source)
        if data is None:
            return None
    brain, generation, genes = brain_from_data(data)
    progenitor = Record(score=None, brain=brain, genes=genes, generation=generation)
    world = sim.world
    world.populations[species] = founders(species, world.bounds, progenitor=progenitor,
                                          geometry=world.geometry)
    _continue_from(sim, species, progenitor, data.get("score"), data.get("history"))
    return progenitor


def adopt_population(sim, species, data):
    """Give every creature of the species an exact copy of the brain and genes in `data` (a
    parsed brain file) and continue that file's progress; the creatures keep their place and
    life state. Falls back to reload_population when the species has no creatures. Returns
    the progenitor Record."""
    population = sim.world.population(species)
    if not population:
        return reload_population(sim, species, data=data)
    brain, generation, genes = brain_from_data(data)
    progenitor = Record(score=None, brain=brain, genes=genes, generation=generation)
    for c in population:
        c.adopt(brain.copy(), dict(genes or {}))
        c.generation = generation
    _continue_from(sim, species, progenitor, data.get("score"), data.get("history"))
    return progenitor


def archive_previous_best(source, new, save_dir=SAVE_DIR):
    snapshot = archive_after_start(source, new, save_dir)
    if snapshot:
        print(f"Previous best brains kept in {snapshot}")
