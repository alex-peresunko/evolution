"""Kills and children of the living creatures; notable deaths go to the chronicle."""
from ..config import BIO_NOTABLE_CHILDREN, BIO_NOTABLE_KILLS
from .events import SimulationListener
from .names import creature_name


def killer(c, cause):
    """The creature that landed the killing blow, or None."""
    attackers = {"bitten": c.recent_biters, "trampled": c.recent_tramplers}.get(cause)
    if not attackers:
        return None
    return max(attackers, key=attackers.get)


class BiographyBook(SimulationListener):
    def __init__(self, chronicle=None):
        self.kills = {}         # creature id -> kills, while it lives
        self.children = {}      # creature id -> children, while it lives
        self.chronicle = chronicle

    def of(self, c):
        return {"kills": self.kills.get(c.id, 0), "children": self.children.get(c.id, 0)}

    def creature_retired(self, sim, c, cause):
        k = killer(c, cause)
        if k is not None:
            self.kills[k.id] = self.kills.get(k.id, 0) + 1
        kills, children = self.kills.pop(c.id, 0), self.children.pop(c.id, 0)
        if self.chronicle is not None and (kills >= BIO_NOTABLE_KILLS
                                           or children >= BIO_NOTABLE_CHILDREN):
            self.chronicle.add(sim.tick, "obituary",
                               f"{creature_name(c)} died ({cause.replace('_', ' ')}) at age "
                               f"{c.age}: {kills} kills, {children} children",
                               (c.pos.x, c.pos.y))

    def creatures_born(self, sim, offspring):
        for child in offspring:
            for parent_id in child.parent_ids:
                self.children[parent_id] = self.children.get(parent_id, 0) + 1
