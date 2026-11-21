"""Each species' largest lineages, with stable colour slots, and their shares over time."""
from collections import Counter, deque

from ..config import LINEAGE_HISTORY, LINEAGE_SAMPLE_INTERVAL, LINEAGE_SLOTS
from ..species import ALL_SPECIES
from .events import SimulationListener


class LineageTracker(SimulationListener):
    def __init__(self):
        self.slots = {s: {} for s in ALL_SPECIES}       # lineage -> slot, 0..LINEAGE_SLOTS-1
        # One sample per entry: the share of each slot, then the share of all other lineages.
        self.history = {s: deque(maxlen=LINEAGE_HISTORY) for s in ALL_SPECIES}
        self._free = {s: deque(range(LINEAGE_SLOTS)) for s in ALL_SPECIES}  # freed longest ago first

    def deaths_processed(self, sim):
        if sim.tick % LINEAGE_SAMPLE_INTERVAL == 0:
            self.sample(sim.world)

    def sample(self, world):
        for species in ALL_SPECIES:
            population = world.population(species)
            counts = Counter(c.lineage for c in population)
            self._assign(species, counts)
            shares = [0.0] * LINEAGE_SLOTS
            total = len(population)
            if total:
                for lineage, slot in self.slots[species].items():
                    shares[slot] = counts[lineage] / total
            other = max(0.0, 1.0 - sum(shares)) if total else 0.0
            self.history[species].append((*shares, other))

    def slot(self, c):
        """The colour slot of the creature's lineage, or None."""
        return self.slots[c.species].get(c.lineage)

    def _assign(self, species, counts):
        slots, free = self.slots[species], self._free[species]
        top = [lineage for lineage, _ in counts.most_common(LINEAGE_SLOTS)]
        for lineage in [lin for lin in slots if lin not in top]:
            free.append(slots.pop(lineage))
        for lineage in top:
            if lineage not in slots:
                slots[lineage] = free.popleft()
