class SimulationListener:
    """Hooks a Simulation calls at fixed points of its tick; override the ones you need."""

    def creature_retired(self, sim, c, cause):
        """A dead creature is about to enter the statistics and the Hall of Fame, so sim.stats
        still holds the records it may break. cause is its death_cause."""

    def record_set(self, sim, species):
        """A retired creature just became the species' new Hall of Fame best."""

    def deaths_processed(self, sim):
        """This tick's dead were removed and retired."""

    def creatures_born(self, sim, offspring):
        """This tick's newborn (a non-empty list), just added to the populations."""

    def extinction(self, sim, species):
        """The species died out; it is repopulated right after this call."""
