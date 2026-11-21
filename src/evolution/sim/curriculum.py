"""One global difficulty that follows how long the creatures live, and the rules it scales."""
from .. import config
from ..config import (
    CURRICULUM_AGE_SMOOTHING,
    CURRICULUM_EASE_BELOW,
    CURRICULUM_EASY_FOOD,
    CURRICULUM_EASY_IMPACT,
    CURRICULUM_EASY_THIRST,
    CURRICULUM_EASY_UPKEEP,
    CURRICULUM_INTERVAL,
    CURRICULUM_MIN_DEATHS,
    CURRICULUM_STEP,
    CURRICULUM_TARGET_AGE,
)
from ..species import ALL_SPECIES
from ..world import collision as collision_module
from ..world import creature as creature_module
from .events import SimulationListener

# (module, global) pairs the curriculum overwrites: the Python code and the compiled kernels
# both read these module globals, so one assignment changes the rule everywhere. Process-wide:
# the last Curriculum to apply wins.
SCALED = ((creature_module, "HEALTH_LOSS_PER_TICK"), (creature_module, "THIRST_HEALTH_PENALTY"),
          (collision_module, "IMPACT_DAMAGE"))
_EASY = {"HEALTH_LOSS_PER_TICK": CURRICULUM_EASY_UPKEEP,
         "THIRST_HEALTH_PENALTY": CURRICULUM_EASY_THIRST, "IMPACT_DAMAGE": CURRICULUM_EASY_IMPACT}


def factor(easy, difficulty):
    """`easy` at difficulty 0, exactly 1.0 at difficulty 1."""
    return 1 + (easy - 1) * (1 - difficulty)


class Curriculum(SimulationListener):
    def __init__(self, difficulty=1.0):
        self.difficulty = difficulty
        self.mean_age = dict.fromkeys(ALL_SPECIES)     # moving average age at death, or None
        self.deaths = dict.fromkeys(ALL_SPECIES, 0)

    def apply(self, sim):
        """Set the scaled rules for the current difficulty."""
        for module, name in SCALED:
            setattr(module, name, getattr(config, name) * factor(_EASY[name], self.difficulty))
        sim.food_factor = factor(CURRICULUM_EASY_FOOD, self.difficulty)

    def creature_retired(self, sim, c, cause):
        mean = self.mean_age[c.species]
        self.mean_age[c.species] = (c.age if mean is None
                                    else mean + CURRICULUM_AGE_SMOOTHING * (c.age - mean))
        self.deaths[c.species] += 1

    def deaths_processed(self, sim):
        if sim.tick % CURRICULUM_INTERVAL or min(self.deaths.values()) < CURRICULUM_MIN_DEATHS:
            return
        weakest = min(self.mean_age.values())
        if weakest >= CURRICULUM_TARGET_AGE:
            difficulty = min(1.0, self.difficulty + CURRICULUM_STEP)
        elif weakest < CURRICULUM_TARGET_AGE * CURRICULUM_EASE_BELOW:
            difficulty = max(0.0, self.difficulty - CURRICULUM_STEP)
        else:
            return
        if difficulty != self.difficulty:
            self.difficulty = difficulty
            self.apply(sim)
