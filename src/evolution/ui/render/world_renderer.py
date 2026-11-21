"""Draws the camera's view of the world: background, food, carcasses, creatures, tree crowns,
night and the selected creature's senses."""
import math
import time

import numpy as np
import pygame
import pygame.gfxdraw

from ... import config
from ...sim.behavior import behavior
from ...world.terrain import Tree
from .sprite_cache import SpriteCache
from .style import (
    BEHAVIOR_COLORS,
    BG_CACHE_MARGIN,
    CALL_COLORS,
    CARCASS_FADE_BELOW,
    CARCASS_LEVELS,
    CROWN_GHOST_ALPHA,
    FOOD_DRAW_RADIUS,
    FOOD_LEVELS,
    FOOD_VARIANTS,
    HEALTH_LEVELS,
    HIT_FLASH_TICKS,
    NIGHT_COLOR,
    PULSE_LEVELS,
    SCENT_COLORS,
    SCENT_MAX_ALPHA,
    WALK_FRAMES,
    color_bucket,
)
from .terrain_art import build_background


class WorldRenderer:
    def __init__(self, world_w, world_h, obstacles, lakes=()):
        self.background = build_background(world_w, world_h, obstacles, lakes)
        self.minimap_bg = pygame.transform.smoothscale(
            self.background, (config.MINIMAP_WIDTH, config.MINIMAP_HEIGHT))
        self.frame = 0
        self.trees = [o for o in obstacles if isinstance(o, Tree)]
        self.sprites = SpriteCache(len(self.trees))
        self._phase = {}        # creature id -> walk animation phase
        self._night = None
        self._bg_cache = None   # (zoom, world rect, scaled background of that rect)
        self._label_font = None
        self._labels = {}       # behaviour -> rendered text

    def _draw_background(self, screen, cam_x, cam_y, zoom):
        """Blit the background under the camera. When zoomed, a scaled copy of the view
        plus a margin is cached and only rebuilt when the camera leaves it or the zoom
        changes, so a frame doesn't pay for a full-screen smoothscale."""
        sw, sh = screen.get_size()
        if zoom == 1.0:
            screen.blit(self.background, (0, 0), (int(cam_x), int(cam_y), sw, sh))
            return
        vw, vh = sw / zoom, sh / zoom
        world = self.background.get_rect()
        view = pygame.Rect(int(cam_x), int(cam_y), math.ceil(vw) + 1, math.ceil(vh) + 1)
        cache = self._bg_cache
        if cache is None or cache[0] != zoom or not cache[1].contains(view.clip(world)):
            mx, my = vw * BG_CACHE_MARGIN, vh * BG_CACHE_MARGIN
            rect = pygame.Rect(int(cam_x - mx), int(cam_y - my),
                               math.ceil(vw + 2 * mx) + 1, math.ceil(vh + 2 * my) + 1)
            rect = rect.clip(world)
            scaled = pygame.transform.smoothscale(
                self.background.subsurface(rect),
                (round(rect.width * zoom), round(rect.height * zoom)))
            cache = self._bg_cache = (zoom, rect, scaled)
        _, rect, scaled = cache
        screen.blit(scaled, (0, 0), (round((cam_x - rect.x) * zoom),
                                     round((cam_y - rect.y) * zoom), sw, sh))

    def draw(self, screen, world, view, lineages=None):
        """Draw the camera's view at view.zoom: positions and sprite sizes are scaled, and
        sprites are built (and cached) at their on-screen size, so zooming stays sharp.
        lineages: a LineageTracker, for the discs of view.color_lineages."""
        self.frame += 1
        cache = self.sprites
        cam_x, cam_y = view.cam_x, view.cam_y
        z = view.zoom
        sw, sh = screen.get_size()
        self._draw_background(screen, cam_x, cam_y, z)
        if view.show_scent:
            self._draw_scent(screen, world.scent, cam_x, cam_y, z)

        food_r = max(2, round(FOOD_DRAW_RADIUS * z))
        food_sprites = cache.food(food_r)
        fo = food_r + 1
        lifetime_scale = FOOD_LEVELS / config.FOOD_MAX_LIFETIME
        food_blits = []
        for f in world.food:
            x, y = (f.pos.x - cam_x) * z, (f.pos.y - cam_y) * z
            if -fo <= x <= sw + fo and -fo <= y <= sh + fo:
                lvl = min(FOOD_LEVELS - 1, int(f.lifetime * lifetime_scale))
                food_blits.append((food_sprites[f.id % FOOD_VARIANTS][lvl], (x - fo, y - fo)))
        screen.blits(food_blits, doreturn=False)

        steps = config.SPRITE_ANGLE_STEPS
        angle_scale = steps / (2 * math.pi)
        carcass_blits, fading = [], []
        for cc in world.carcasses:
            x, y = (cc.pos.x - cam_x) * z, (cc.pos.y - cam_y) * z
            r = (cc.radius * 2.6 + 3) * z
            if -r <= x <= sw + r and -r <= y <= sh + r:
                left = max(0.0, cc.meat / cc.max_meat)
                lvl = min(CARCASS_LEVELS - 1, int((1 - left) * CARCASS_LEVELS))
                spr, ox, oy = cache.carcass(cc.species.is_predator,
                                            max(2, int(cc.radius * z + 0.5)), lvl,
                                            color_bucket(cc.color),
                                            int(cc.angle * angle_scale + 0.5) % steps)
                if left < CARCASS_FADE_BELOW:
                    fading.append((spr, (x + ox, y + oy), int(255 * left / CARCASS_FADE_BELOW)))
                else:
                    carcass_blits.append((spr, (x + ox, y + oy)))
        screen.blits(carcass_blits, doreturn=False)
        for spr, pos, alpha in fading:
            spr.set_alpha(alpha)
            screen.blit(spr, pos)
            spr.set_alpha(255)

        creatures = world.creatures()
        poses = view.poses
        visible = []
        for c in creatures:
            pose = poses.get(c.id) if poses else None
            if pose is None:
                wx, wy, angle = c.pos.x, c.pos.y, c.angle
            else:
                wx, wy, angle = pose
            x, y = (wx - cam_x) * z, (wy - cam_y) * z
            r = (c.size * 2.2 + 8) * z
            if -r <= x <= sw + r and -r <= y <= sh + r:
                visible.append((c, x, y, angle))

        now = time.time()
        pulse = int((math.sin(self.frame * 0.08) + 1) * 0.5 * (PULSE_LEVELS - 0.01))
        rit = config.RESPAWN_IMMUNITY_TICKS
        tick = world.tick
        rotated, phases = cache.rotated, self._phase
        slow_motion = view.ticks_per_frame < 1
        sprites, bubbles, signallers = [], [], []
        for c, x, y, angle in visible:
            sb = int(c.size * z + 0.5)
            if sb < 2:
                sb = 2
            hl = int(c.health / c.max_health * HEALTH_LEVELS) if c.max_health else 0
            hl = 0 if hl < 0 else HEALTH_LEVELS - 1 if hl >= HEALTH_LEVELS else hl

            frame = 0
            if sb > 3:
                phase = phases.get(c.id, 0.0)
                if c.current_speed > 0.3:
                    stride = c.current_speed / (c.size * 0.5 + 2) * 0.1 * WALK_FRAMES
                    phase += stride * view.ticks_per_frame if slow_motion else stride
                    phases[c.id] = phase
                frame = int(phase) % WALK_FRAMES

            predator = c.species.is_predator
            key = (predator, sb, hl, frame, color_bucket(c.genes["color"]),
                   int(angle * angle_scale + 0.5) % steps)
            entry = rotated.get(key)
            if entry is None:
                entry = cache.creature(*key)
            spr, ox, oy = entry

            glow_color = None
            if c.last_hit_tick is not None and tick - c.last_hit_tick < HIT_FLASH_TICKS:
                glow_color = config.COLOR_HIT
            elif c.is_best:
                glow_color = config.COLOR_BEST_CREATURE
            elif c.birth_time and now - c.birth_time < 3:
                glow_color = config.COLOR_BIRTH
            if glow_color:
                g = cache.glow(sb, glow_color, pulse)
                gw = g.get_width() / 2
                screen.blit(g, (x - gw, y - gw), special_flags=pygame.BLEND_RGB_ADD)

            sprites.append((spr, (x + ox, y + oy)))
            if c.signal > config.SIGNAL_RENDER_THRESHOLD:
                signallers.append((c, x, y))

            if c.respawn_immunity_ticks > 0 and predator:
                lvl = min(PULSE_LEVELS - 1, int(c.respawn_immunity_ticks / rit * PULSE_LEVELS))
                b = cache.bubble(sb, lvl)
                bw = b.get_width() / 2
                bubbles.append((b, (x - bw, y - bw)))
        if view.color_lineages and lineages is not None:
            self._draw_lineage_discs(screen, visible, lineages, z)
        screen.blits(sprites, doreturn=False)
        screen.blits(bubbles, doreturn=False)
        for c, x, y in signallers:
            for channel, loudness in enumerate(c.calls):
                if loudness > config.SIGNAL_RENDER_THRESHOLD:
                    t = ((self.frame + c.id * 7 + channel * 10) % 30) / 30
                    pygame.gfxdraw.aacircle(
                        screen, int(x), int(y), int((c.size * 1.3 + 4 + t * 16) * z),
                        (*CALL_COLORS[channel % len(CALL_COLORS)],
                         int(220 * (1 - t) * min(1.0, loudness))))

        self._draw_crowns(screen, cam_x, cam_y, z)
        for (c, _, _, _), (spr, pos) in zip(visible, sprites):
            if self._under_crown(c):
                spr.set_alpha(CROWN_GHOST_ALPHA)
                screen.blit(spr, pos)
                spr.set_alpha(255)
        self._draw_night(screen, world.light, food_blits, fo, z)

        for c, x, y, angle in visible:
            if c is view.selected:
                self._draw_selection(screen, c, x, y, angle, z)
            elif c.is_best:
                self._draw_whiskers(screen, c, x, y, angle, z)
            if view.show_labels or c is view.selected:
                self._draw_label(screen, c, x, y, z)

        if self.frame % 600 == 0:
            alive = {c.id for c in creatures}
            self._phase = {k: v for k, v in self._phase.items() if k in alive}

    def _draw_scent(self, screen, scent, cam_x, cam_y, z):
        """The scent marks in view, one colour per species, as translucent grid cells."""
        sw, sh = screen.get_size()
        cell = scent.cell_size
        c0, r0 = max(0, int(cam_x // cell)), max(0, int(cam_y // cell))
        c1 = min(scent.cols, int((cam_x + sw / z) // cell) + 1)
        r1 = min(scent.rows, int((cam_y + sh / z) // cell) + 1)
        if c1 <= c0 or r1 <= r0:
            return
        level = np.tanh(scent.marks[:, r0:r1, c0:c1] / config.SCENT_NORM)
        total = level.sum(axis=0)
        rgba = np.zeros((r1 - r0, c1 - c0, 4), dtype=np.uint8)
        colors = np.array(SCENT_COLORS[:len(level)], dtype=np.float64)
        rgba[..., :3] = np.einsum("srw,sc->rwc", level, colors) / np.maximum(total, 1e-9)[..., None]
        rgba[..., 3] = level.max(axis=0) * SCENT_MAX_ALPHA
        cells = pygame.image.frombuffer(rgba.tobytes(), (c1 - c0, r1 - r0), "RGBA")
        size = (round((c1 - c0) * cell * z), round((r1 - r0) * cell * z))
        screen.blit(pygame.transform.scale(cells, size),
                    ((c0 * cell - cam_x) * z, (r0 * cell - cam_y) * z))

    def _under_crown(self, c):
        x, y = c.pos.x, c.pos.y
        for t in self.trees:
            dx, dy, r = x - t.x, y - t.y, t.crown_radius + c.size
            if dx * dx + dy * dy < r * r:
                return True
        return False

    def _draw_crowns(self, screen, cam_x, cam_y, z):
        self.sprites.trim_crowns()
        sw, sh = screen.get_size()
        blits = []
        for i, t in enumerate(self.trees):
            x, y = (t.x - cam_x) * z, (t.y - cam_y) * z
            r = max(2, round(t.crown_radius * z))
            m = r * 1.2
            if -m <= x <= sw + m and -m <= y <= sh + m:
                spr, half = self.sprites.crown(i, r)
                blits.append((spr, (x - half, y - half)))
        screen.blits(blits, doreturn=False)

    def _draw_night(self, screen, light, food_blits, fo, z):
        """Darken the world, then let food glow faintly through the dark."""
        darkness = 1 - light
        alpha = int(darkness * config.NIGHT_MAX_ALPHA)
        if alpha < 4:
            return
        if self._night is None or self._night.get_size() != screen.get_size():
            self._night = pygame.Surface(screen.get_size()).convert()
            self._night.fill(NIGHT_COLOR)
        self._night.set_alpha(alpha)
        screen.blit(self._night, (0, 0))
        level = int(darkness * PULSE_LEVELS)
        if level >= 2:
            g = self.sprites.glow(max(2, round(2 * z)), (40, 130, 60),
                                  min(PULSE_LEVELS - 1, level))
            gw = g.get_width() / 2
            add = pygame.BLEND_RGB_ADD
            screen.blits([(g, (x + fo - gw, y + fo - gw), None, add) for _, (x, y) in food_blits],
                         doreturn=False)

    def _draw_whiskers(self, screen, c, x, y, angle, z):
        color = (config.COLOR_CARNIVORE_WHISKER if c.species.is_predator
                 else config.COLOR_WHISKER)
        for i, a in enumerate(c.whisker_angles):
            ex = x + math.cos(angle + a) * c.whiskers[i] * z
            ey = y + math.sin(angle + a) * c.whiskers[i] * z
            pygame.draw.aaline(screen, color, (x, y), (ex, ey))
            pygame.draw.circle(screen, color, (ex, ey), 2)
            seen = c.target_whiskers[i]
            if seen is not None:  # food / prey on this ray
                seen *= z
                tx, ty = x + math.cos(angle + a) * seen, y + math.sin(angle + a) * seen
                pygame.draw.circle(screen, config.COLOR_TARGET_WHISKER, (tx, ty), 3)

    def _draw_selection(self, screen, c, x, y, angle, z):
        """Sight cone, whiskers and a rotating dashed ring."""
        sd, sa = (c.effective_sight or c.sight_distance) * z, c.sight_angle
        n = max(8, int(sa * 10))
        arc = [(int(x + math.cos(angle - sa / 2 + sa * i / n) * sd),
                int(y + math.sin(angle - sa / 2 + sa * i / n) * sd)) for i in range(n + 1)]
        pts = arc if sa >= 2 * math.pi - 1e-3 else [(int(x), int(y))] + arc
        pygame.gfxdraw.filled_polygon(screen, pts, (255, 255, 255, 18))
        pygame.gfxdraw.aapolygon(screen, pts, (255, 255, 255, 70))
        self._draw_whiskers(screen, c, x, y, angle, z)
        r = (c.size * 1.6 + 7) * z
        rect = pygame.Rect(0, 0, r * 2, r * 2)
        rect.center = (int(x), int(y))
        dashes = 10
        for k in range(dashes):
            a0 = self.frame * 0.04 + k * 2 * math.pi / dashes
            pygame.draw.arc(screen, (255, 255, 255), rect, a0, a0 + 0.35, 2)

    def _draw_label(self, screen, c, x, y, z):
        """The creature's behaviour, centred above its selection ring."""
        doing = behavior(c)
        text = self._labels.get(doing)
        if text is None:
            if self._label_font is None:
                self._label_font = pygame.font.Font(None, config.BEHAVIOR_FONT_SIZE)
            text = self._labels[doing] = self._label_font.render(
                doing, True, BEHAVIOR_COLORS.get(doing, config.COLOR_TEXT))
        top = y - (c.size * 1.6 + 7) * z - text.get_height() - 2
        screen.blit(text, (x - text.get_width() / 2, top))

    @staticmethod
    def _draw_lineage_discs(screen, visible, lineages, z):
        for c, x, y, _ in visible:
            slot = lineages.slot(c)
            if slot is not None:
                pygame.gfxdraw.filled_circle(
                    screen, int(x), int(y), max(2, int((c.size * 1.3 + 3) * z)),
                    (*config.LINEAGE_COLORS[slot], config.LINEAGE_DISC_ALPHA))
