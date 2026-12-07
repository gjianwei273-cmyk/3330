"""Shared wall-clock stimuli and software frame pacing.

These helpers describe software composition and deadlines. Display flip timing
does not measure optical stimulus frequency or photon onset.
"""
from collections import OrderedDict
import math
import time


TARGETS = ((7., 'UP'), (8., 'LEFT'), (9., 'RIGHT'))


def stimulus_rects(pg, width, height):
    """Return the common top/left/right square layout in display coordinates."""
    unit = min(width, height)
    size = round(.32*unit)
    centers = [(width//2, round(.22*height)),
               (round(width/2-.28*unit), round(.22*height+.44*unit)),
               (round(width/2+.28*unit), round(.22*height+.44*unit))]
    rects = [pg.Rect(0, 0, size, size) for _ in centers]
    for rect, center in zip(rects, centers):
        rect.center = center
    return rects


def luminances(elapsed, enabled=True):
    """Sample 7/8/9 Hz sine luminance at elapsed wall-clock seconds."""
    if not enabled:
        return (65, 65, 65)
    return tuple(round(127.5*(1+math.sin(2*math.pi*hz*elapsed)))
                 for hz, _ in TARGETS)


class TextCache:
    """Bounded LRU of antialiased text surfaces, including font/color identity."""

    def __init__(self, max_entries=256):
        if not isinstance(max_entries, int) or max_entries <= 0:
            raise ValueError('max_entries must be a positive integer')
        self.max_entries = max_entries
        self._surfaces = OrderedDict()

    @property
    def size(self):
        return len(self._surfaces)

    def render(self, font, text, color):
        key = (font, text, tuple(color))
        if key in self._surfaces:
            self._surfaces.move_to_end(key)
            return self._surfaces[key]
        surface = font.render(text, True, color)
        self._surfaces[key] = surface
        if len(self._surfaces) > self.max_entries:
            self._surfaces.popitem(last=False)
        return surface

    def clear(self):
        self._surfaces.clear()


class TargetRenderer:
    """Draw targets only; the caller owns screen clearing and other prompts.

    ``active`` is presentation state supplied by the caller: a control decision
    in the controller, or a cue in the collector. It performs no decoding.
    ``labels`` optionally supplies three strings in UP/LEFT/RIGHT order.
    Omit ``label_font`` to draw just targets/borders using caller-owned labels.
    """

    def __init__(self, pg, screen, rects=None, border_width=5, inactive_color=None):
        self.pg = pg
        self.screen = screen
        self.rects = stimulus_rects(pg, *screen.get_size()) if rects is None else rects
        self.border_width = border_width
        self.inactive_color = inactive_color
        self.text_cache = TextCache()
        self.labels = tuple(f'{direction} {hz:g} Hz' for hz, direction in TARGETS)

    def draw(self, elapsed, enabled=True, active='STOP', active_color=(0, 255, 100),
             label_font=None, labels=None):
        grays = luminances(elapsed, enabled)
        labels = self.labels if labels is None else labels
        for (_, direction), rect, gray, label in zip(TARGETS, self.rects, grays, labels):
            self.pg.draw.rect(self.screen, (gray,)*3, rect)
            selected = active == direction
            border_color = active_color if selected else self.inactive_color
            if border_color is not None:
                self.pg.draw.rect(self.screen, border_color, rect.inflate(12, 12),
                                  width=self.border_width)
            if label_font is not None:
                color = active_color if selected else (225,)*3
                image = self.text_cache.render(label_font, label, color)
                self.screen.blit(image, image.get_rect(midbottom=(rect.centerx, rect.top-8)))
        return grays


class DeadlinePacer:
    """One sleep at most per frame, accounting for time spent in display.flip.

    Construct before the first frame. Call ``wait`` after its flip. Each call
    consumes the current absolute deadline, skipping all deadlines already
    passed; a late flip therefore does not add a second whole-frame delay.
    """

    def __init__(self, refresh_hz, clock=time.perf_counter, sleep=time.sleep):
        if not math.isfinite(refresh_hz) or refresh_hz <= 0:
            raise ValueError('refresh_hz must be finite and positive')
        self.period = 1/refresh_hz
        self.clock = clock
        self.sleep = sleep
        self._origin = clock()
        self._frame = 1

    def wait(self):
        deadline = self._origin + self._frame*self.period
        now = self.clock()
        if now < deadline:
            self.sleep(deadline-now)
            now = self.clock()
        self._frame = max(self._frame+1, math.floor((now-self._origin)/self.period)+1)
