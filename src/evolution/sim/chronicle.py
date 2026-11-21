"""Notable moments of a run, newest last, for game.py's event ticker."""
from collections import Counter, deque
from dataclasses import dataclass

from ..config import (
    CHRONICLE_DOMINANT_MIN_POP,
    CHRONICLE_DOMINANT_SHARE,
    CHRONICLE_GENERATION_STEP,
    CHRONICLE_LINEAGE_MIN_PEAK,
    CHRONICLE_LONGEVITY_MIN,
    CHRONICLE_MAX_EVENTS,
    CHRONICLE_RECORD_COOLDOWN,
    CHRONICLE_SCAN_INTERVAL,
    MOB_WINDOW_TICKS,
    PACK_WINDOW_TICKS,
)
from ..species import ALL_SPECIES
from .events import SimulationListener
from .names import creature_name


@dataclass
class ChronicleEvent:
    tick: int
    kind: str
    text: str
    pos: tuple | None = None    # world (x, y) to jump to
    subject: object = None      # creature to select on a click; it may have died since


class Chronicle(SimulationListener):
    def __init__(self):
        self.events = deque(maxlen=CHRONICLE_MAX_EVENTS)
        self._peaks = {s: {} for s in ALL_SPECIES}      # lineage -> most members seen
        self._dominant = dict.fromkeys(ALL_SPECIES)     # last lineage reported dominant
        self._last_record_tick = dict.fromkeys(ALL_SPECIES, -CHRONICLE_RECORD_COOLDOWN)
        self._next_generation = None
        self._scanned = False
        self._retiring = None       # the creature being retired, for record_set's position

    def add(self, tick, kind, text, pos=None, subject=None):
        self.events.append(ChronicleEvent(tick, kind, text, pos, subject))

    # --- SimulationListener --------------------------------------------------------------------

    def creature_retired(self, sim, c, cause):
        self._retiring = c
        where = (c.pos.x, c.pos.y)
        if cause == "bitten":
            self._kill(sim, c, c.recent_biters, PACK_WINDOW_TICKS, where)
        elif cause == "trampled":
            self._kill(sim, c, c.recent_tramplers, MOB_WINDOW_TICKS, where)
        previous = sim.stats[c.species].max_age
        if c.age > previous >= CHRONICLE_LONGEVITY_MIN:
            self.add(sim.tick, "longevity",
                     f"Oldest {c.species.name} ever died at age {c.age}", where)

    def record_set(self, sim, species):
        if sim.tick - self._last_record_tick[species] < CHRONICLE_RECORD_COOLDOWN:
            return
        self._last_record_tick[species] = sim.tick
        best = sim.hall_of_fame[species].best
        c = self._retiring
        where = (c.pos.x, c.pos.y) if c is not None and c.species is species else None
        self.add(sim.tick, "record", f"New {species.name} record: score {best.score:.1f}, "
                 f"generation {best.generation}", where)

    def extinction(self, sim, species):
        self._peaks[species].clear()    # the repopulated species starts new lineages
        self.add(sim.tick, "extinction", f"{species.plural.capitalize()} went extinct "
                 f"(extinction #{sim.extinctions + 1})")

    def deaths_processed(self, sim):
        self._retiring = None
        if self._next_generation is None:
            self._next_generation = self._generation_after(sim.generation)
        if sim.generation >= self._next_generation:
            self.add(sim.tick, "generation", f"Generation {sim.generation} reached")
            self._next_generation = self._generation_after(sim.generation)
        if sim.tick % CHRONICLE_SCAN_INTERVAL == 0:
            self.scan_lineages(sim)

    # --- details -------------------------------------------------------------------------------

    @staticmethod
    def _generation_after(generation):
        return (generation // CHRONICLE_GENERATION_STEP + 1) * CHRONICLE_GENERATION_STEP

    def _kill(self, sim, victim, attackers, window, where):
        recent = {a: t for a, t in attackers.items() if t >= sim.tick - window}
        if not recent:
            return
        killer = max(recent, key=recent.get)
        subject = killer if killer.is_alive() else None
        n, plural = len(recent), killer.species.plural
        prey = f"{victim.species.name} {creature_name(victim)}"
        if killer.species.is_predator:
            if n >= 2:
                self.add(sim.tick, "pack_kill", f"Pack of {n} {plural} brought down {prey}",
                         where, subject)
        elif n >= 2:
            self.add(sim.tick, "mob_kill", f"Herd of {n} {plural} trampled {prey} to death",
                     where, subject)
        else:
            self.add(sim.tick, "trample_kill",
                     f"A {killer.species.name} trampled {prey} to death", where, subject)

    def scan_lineages(self, sim):
        for species in ALL_SPECIES:
            population = sim.world.population(species)
            counts = Counter(c.lineage for c in population)
            peaks = self._peaks[species]
            for lineage in [lin for lin in peaks if lin not in counts]:
                peak = peaks.pop(lineage)
                if peak >= CHRONICLE_LINEAGE_MIN_PEAK:
                    self.add(sim.tick, "lineage_lost",
                             f"{species.title} lineage #{lineage} died out (peak {peak})")
            for lineage, n in counts.items():
                peaks[lineage] = max(n, peaks.get(lineage, 0))
            self._check_dominant(sim, species, population, counts)
        self._scanned = True

    def _check_dominant(self, sim, species, population, counts):
        if len(population) < CHRONICLE_DOMINANT_MIN_POP:
            return
        lineage, n = counts.most_common(1)[0]
        if n / len(population) < CHRONICLE_DOMINANT_SHARE or lineage == self._dominant[species]:
            return
        self._dominant[species] = lineage
        if not self._scanned:       # already dominant when the chronicle started
            return
        leader = max((c for c in population if c.lineage == lineage), key=lambda c: c.score)
        self.add(sim.tick, "lineage_dominant",
                 f"{species.title} lineage #{lineage} now makes up "
                 f"{round(100 * n / len(population))}% of {species.plural}",
                 (leader.pos.x, leader.pos.y), leader)
