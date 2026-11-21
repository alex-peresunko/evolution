"""What each key and mouse action does. KEY_COMMANDS is the whole keyboard map;
READ_ONLY_KEY_COMMANDS is the watch-mode subset that never writes saved_brains/."""
import pygame

from ..app.bootstrap import adopt_population, reload_population
from ..persistence.brain_store import save_brain
from ..species import ALL_SPECIES
from ..world.food import Food
from .hud import minimap


def save_living_best(app):
    """Save each species' best living creature over its best_brain file."""
    sim = app.sim
    for species in ALL_SPECIES:
        best = max(sim.world.population(species), key=lambda c: c.score, default=None)
        if best:
            save_brain(best.brain, species.brain_file, generation=sim.generation,
                       genes=best.genes, score=best.score,
                       uptime_seconds=app.metrics.uptime_seconds(),
                       history=sim.stats[species].saved_history())


def reload_species(app, species_list, data_by_species=None):
    """Restart the given species from their best_brain files, logging each one.
    data_by_species: {species: parsed file} to load instead of re-reading those files."""
    data_by_species = data_by_species or {}
    generations = []
    for species in species_list:
        progenitor = reload_population(app.sim, species, data=data_by_species.get(species))
        if progenitor is None:
            print(f"No {species.name} brain file found to load.")
        else:
            generations.append(progenitor.generation)
            print(f"Loaded new {species.name} population from generation "
                  f"{progenitor.generation}.")
    _update_generation(app.sim, species_list, generations)


def adopt_species(app, data_by_species):
    """Watch mode: swap the brain and genes of each {species: parsed file} into its living
    creatures, which keep their place (bootstrap.adopt_population)."""
    generations = []
    for species, data in data_by_species.items():
        count = len(app.sim.world.population(species))
        progenitor = adopt_population(app.sim, species, data)
        generations.append(progenitor.generation)
        if count:
            print(f"Swapped in the new {species.name} brain and genes for {count} creatures "
                  f"(generation {progenitor.generation}).")
        else:
            print(f"Loaded new {species.name} population from generation "
                  f"{progenitor.generation}.")
    _update_generation(app.sim, list(data_by_species), generations)


def _update_generation(sim, species_list, generations):
    if generations:
        # The species not reloaded keep their creatures, so the deepest generation stays.
        if set(species_list) != set(ALL_SPECIES):
            generations.append(sim.generation)
        sim.generation = max(generations)


def reload_best(app):
    """Restart each species from its best_brain file."""
    reload_species(app, ALL_SPECIES)


def toggle_pause(app):
    app.view.paused = not app.view.paused


def faster(app):
    app.view.change_speed(1)


def slower(app):
    app.view.change_speed(-1)


def grow_charts(app):
    app.view.scale_charts(1)


def shrink_charts(app):
    app.view.scale_charts(-1)


def more_opaque_hud(app):
    app.view.fade_hud(1)


def more_transparent_hud(app):
    app.view.fade_hud(-1)


def toggle_fps_limit(app):
    app.view.fps_limited = not app.view.fps_limited
    print(f"FPS Limiting {'Enabled' if app.view.fps_limited else 'Disabled'}")


def toggle_genes(app):
    app.view.show_genes = not app.view.show_genes


def toggle_brain(app):
    app.view.show_brain = not app.view.show_brain


def toggle_scent(app):
    app.view.show_scent = not app.view.show_scent


def toggle_events(app):
    app.view.show_events = not app.view.show_events


def jump_to_event(app, event):
    """Select the event's creature while it lives in the world, else centre on the event."""
    view, world = app.view, app.sim.world
    subject = event.subject
    if (subject is not None and subject.is_alive()
            and any(c is subject for c in world.population(subject.species))):
        view.selected = subject
    elif event.pos is not None:
        view.selected = None
        view.center_on(*event.pos)


def toggle_labels(app):
    app.view.show_labels = not app.view.show_labels


def toggle_lineages(app):
    app.view.color_lineages = not app.view.color_lineages


def toggle_drawing(app):
    app.view.drawing_enabled = not app.view.drawing_enabled
    print(f"Drawing {'Enabled' if app.view.drawing_enabled else 'Disabled'}")


def toggle_background_mode(app):
    if app.workers.running:
        app.workers.stop()
        print("--- Island Workers Stopped ---")
    else:
        app.workers.start()
        print("--- ISLAND WORKERS ENGAGED ---")


KEY_COMMANDS = {
    pygame.K_s: save_living_best,
    pygame.K_l: reload_best,
    pygame.K_SPACE: toggle_pause,
    pygame.K_EQUALS: faster,
    pygame.K_PLUS: faster,
    pygame.K_KP_PLUS: faster,
    pygame.K_MINUS: slower,
    pygame.K_KP_MINUS: slower,
    pygame.K_PERIOD: grow_charts,
    pygame.K_COMMA: shrink_charts,
    pygame.K_LEFTBRACKET: more_opaque_hud,
    pygame.K_RIGHTBRACKET: more_transparent_hud,
    pygame.K_RETURN: toggle_fps_limit,
    pygame.K_g: toggle_genes,
    pygame.K_n: toggle_brain,
    pygame.K_d: toggle_drawing,
    pygame.K_t: toggle_scent,
    pygame.K_e: toggle_events,
    pygame.K_v: toggle_labels,
    pygame.K_c: toggle_lineages,
    pygame.K_b: toggle_background_mode,
}

READ_ONLY_KEY_COMMANDS = {key: command for key, command in KEY_COMMANDS.items()
                          if command not in (save_living_best, toggle_background_mode)}


def click(app, pos):
    """On the event ticker: jump to that event. On the minimap: pan there (and stop following).
    In the world: select or deselect the creature under the cursor, or else drop food there."""
    view, world = app.view, app.sim.world
    for rect, event in view.ticker_hits:
        if rect.collidepoint(pos):
            jump_to_event(app, event)
            return
    if minimap.contains(pos):
        view.minimap_dragging = True
        view.selected = None
        view.center_on(*minimap.to_world(pos))
        return
    wx, wy = view.screen_to_world(pos)
    for c in world.creatures():
        if c.pos.distance_to((wx, wy)) < c.size:
            view.selected = c if view.selected is not c else None
            return
    view.selected = None
    food = Food(world.bounds, geometry=world.geometry)  # draws a random position, as spawns do
    food.pos = world.geometry.vec2(wx, wy)
    world.food.append(food)


def handle_events(app):
    view = app.view
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            view.running = False
        elif event.type == pygame.VIDEORESIZE:
            app.screen = pygame.display.get_surface()
            view.resize(app.screen.get_size())
        elif event.type == pygame.KEYDOWN:
            command = app.key_commands.get(event.key)
            if command:
                command(app)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            click(app, event.pos)
        elif event.type == pygame.MOUSEMOTION and view.minimap_dragging:
            view.center_on(*minimap.to_world(event.pos))
        elif event.type == pygame.MOUSEWHEEL and event.y:
            view.zoom_by(event.y, pygame.mouse.get_pos())
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            view.minimap_dragging = False
