"""The event ticker: the Chronicle's newest events, newest on top."""
import pygame

from ... import config
from .panels import draw_faded, draw_panel, font

KIND_COLORS = {
    "pack_kill": (255, 120, 120),
    "mob_kill": (140, 255, 140),
    "trample_kill": (140, 255, 140),
    "record": config.COLOR_BEST_CREATURE,
    "longevity": (150, 200, 255),
    "extinction": (255, 60, 60),
    "lineage_lost": (120, 220, 220),
    "lineage_dominant": (120, 220, 220),
    "generation": config.COLOR_TEXT,
    "obituary": (200, 200, 255),
}


def draw_ticker(screen, chronicle, alpha):
    """Returns [(screen rect, event)] of the drawn rows, for click hit-testing."""
    events = list(chronicle.events)[-config.TICKER_LINES:][::-1]
    if not events:
        return []
    f = font(config.TICKER_FONT_SIZE)
    line_h, pad = f.get_linesize(), 6
    rect = pygame.Rect((screen.get_width() - config.TICKER_WIDTH) // 2, config.TICKER_Y,
                       config.TICKER_WIDTH, line_h * len(events) + pad * 2)
    hits = [(pygame.Rect(rect.x, rect.y + pad + i * line_h, rect.width, line_h), event)
            for i, event in enumerate(events)]

    def paint(surface):
        draw_panel(surface, rect)
        for row, event in hits:
            color = KIND_COLORS.get(event.kind, config.COLOR_TEXT)
            surface.blit(f.render(f"{event.tick:>8}  {event.text}", True, color),
                         (row.x + pad, row.y))

    draw_faded(screen, rect, alpha, paint)
    return hits
