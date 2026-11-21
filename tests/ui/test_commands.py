from types import SimpleNamespace

import pytest

pytest.importorskip("pygame")

import pygame  # noqa: E402

from evolution import config  # noqa: E402
from evolution.app import bootstrap  # noqa: E402
from evolution.brain.network import NeuralNetwork  # noqa: E402
from evolution.sim.chronicle import ChronicleEvent  # noqa: E402
from evolution.species import HERBIVORE  # noqa: E402
from evolution.ui import commands  # noqa: E402
from evolution.ui.view_state import ViewState  # noqa: E402


def _herbivore_data(generation):
    data = NeuralNetwork(config.BRAIN_TOPOLOGY).to_data()
    data["generation"] = generation
    return data


def test_reloading_one_species_keeps_the_deeper_generation():
    sim = bootstrap.start_simulation(None, world_bounds=(400, 300))
    sim.generation = 900
    app = SimpleNamespace(sim=sim)
    commands.reload_species(app, [HERBIVORE], {HERBIVORE: _herbivore_data(610)})
    assert sim.generation == 900
    commands.reload_species(app, [HERBIVORE], {HERBIVORE: _herbivore_data(950)})
    assert sim.generation == 950


def test_read_only_keys_cannot_write_saved_brains():
    writers = {commands.save_living_best, commands.toggle_background_mode}
    assert writers <= set(commands.KEY_COMMANDS.values())
    assert not writers & set(commands.READ_ONLY_KEY_COMMANDS.values())
    assert set(commands.READ_ONLY_KEY_COMMANDS.values()) == (
        set(commands.KEY_COMMANDS.values()) - writers)


def test_watch_adopts_new_brains_without_repopulating():
    sim = bootstrap.start_simulation(None, world_bounds=(400, 300))
    sim.generation = 3
    ids = [c.id for c in sim.world.herbivores]
    commands.adopt_species(SimpleNamespace(sim=sim), {HERBIVORE: _herbivore_data(40)})
    assert [c.id for c in sim.world.herbivores] == ids
    assert sim.generation == 40


def test_clicking_a_ticker_row_selects_the_living_subject_or_centres():
    sim = bootstrap.start_simulation(None, world_bounds=(400, 300))
    view = ViewState()
    app = SimpleNamespace(sim=sim, view=view)
    subject = sim.world.herbivores[0]
    event = ChronicleEvent(1, "pack_kill", "x", pos=(123, 45), subject=subject)
    view.ticker_hits = [(pygame.Rect(0, 0, 100, 20), event)]
    commands.click(app, (5, 5))
    assert view.selected is subject

    subject.health = 0
    commands.click(app, (5, 5))
    assert view.selected is None
    expected = ViewState()
    expected.center_on(123, 45)
    assert (view.cam_x, view.cam_y) == (expected.cam_x, expected.cam_y)


def test_c_toggles_lineage_colouring():
    app = SimpleNamespace(view=ViewState())
    commands.KEY_COMMANDS[pygame.K_c](app)
    assert app.view.color_lineages is True
    commands.KEY_COMMANDS[pygame.K_c](app)
    assert app.view.color_lineages is False
