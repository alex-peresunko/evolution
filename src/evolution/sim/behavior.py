"""What a creature is doing, read from its last perception row and its state."""
from ..brain.layout import INPUTS as IN
from ..config import (
    BEHAVIOR_FAST,
    BEHAVIOR_FLEE_SMELL,
    BEHAVIOR_REST_SPEED,
    BEHAVIOR_THIRSTY,
    SIGNAL_RENDER_THRESHOLD,
)

BEHAVIORS = ("stunned", "eating", "fleeing", "swimming", "chasing", "stalking", "tracking",
             "scavenging", "seeking water", "courting", "foraging", "calling", "resting",
             "wandering")


def behavior(c):
    """One of BEHAVIORS; the first that applies, in that order."""
    if c.stunned_ticks > 0:
        return "stunned"
    if c.eating_ticks > 0:
        return "eating"
    x = c.brain_inputs
    if x is None:               # before its first tick
        return "wandering"
    predator = c.species.is_predator
    pace = c.current_speed / c.max_speed if c.max_speed > 0 else 0.0
    if (not predator and pace >= BEHAVIOR_FAST
            and (x[IN.hurt] > 0 or x[IN.touch_other] > 0
                 or x[IN.smell_strength] > BEHAVIOR_FLEE_SMELL)):
        return "fleeing"
    if c.in_water:
        return "swimming"
    # Distance inputs are 1 when nothing is sensed.
    if predator:
        if x[IN.target_dist] < 1:
            return "chasing" if pace >= BEHAVIOR_FAST else "stalking"
        if x[IN.smell_strength] > 0:
            return "tracking"
        if x[IN.carcass_dist] < 1 or x[IN.carcass_smell_strength] > 0:
            return "scavenging"
    if x[IN.thirst] > BEHAVIOR_THIRSTY and x[IN.water_dist] < 1:
        return "seeking water"
    if c.mate_override:
        return "courting"
    if not predator and x[IN.target_dist] < 1:
        return "foraging"
    if c.signal > SIGNAL_RENDER_THRESHOLD:
        return "calling"
    if pace < BEHAVIOR_REST_SPEED:
        return "resting"
    return "wandering"
