"""Drawing primitives shared by the dashboard: palette, fonts, Spanish number formatting,
cached line charts (with small-multiple panels) and sparklines. Pure pygame drawing.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
import pygame

Color = tuple[int, int, int]

# ---------------------------------------------------------------------------
# Palette (dark theme; series slots are the validated dark categorical palette)
# ---------------------------------------------------------------------------
BG: Color = (5, 6, 14)
PANEL: Color = (14, 17, 32)
PANEL_EDGE: Color = (36, 42, 76)
GRID: Color = (32, 36, 56)
AXIS: Color = (62, 68, 96)
INK: Color = (240, 239, 236)
INK2: Color = (195, 194, 183)
MUTED: Color = (137, 135, 129)
YELLOW: Color = (255, 214, 10)  # Pac-Man / title accent
SERIES: tuple[Color, ...] = (
    (57, 135, 229),  # 1 blue    #3987e5
    (217, 89, 38),  # 2 orange  #d95926
    (25, 158, 112),  # 3 aqua    #199e70
    (201, 133, 0),  # 4 yellow  #c98500
    (213, 81, 129),  # 5 magenta #d55181
)
GOOD: Color = (12, 163, 12)
WARNING: Color = (250, 178, 25)
SERIOUS: Color = (236, 131, 90)
CRITICAL: Color = (208, 59, 59)
CENSORED: Color = (108, 107, 104)  # episode stats biased low (all games restarted recently)

NNBSP = " "  # narrow no-break space: thousands separator


def mix(a: Color, b: Color, t: float) -> Color:
    """Linear blend a -> b (t=0 gives a)."""
    return (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t), int(a[2] + (b[2] - a[2]) * t))


# ---------------------------------------------------------------------------
# Fonts and text
# ---------------------------------------------------------------------------
_FONT_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/usr/share/fonts/TTF")
_FONT_FILES = {"regular": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf", "mono": "DejaVuSansMono.ttf"}


def _find_font(kind: str) -> Optional[str]:
    for d in _FONT_DIRS:
        path = os.path.join(d, _FONT_FILES[kind])
        if os.path.isfile(path):
            return path
    try:
        name = {"regular": "dejavusans", "bold": "dejavusansbold", "mono": "dejavusansmono"}[kind]
        return pygame.font.match_font(name, bold=(kind == "bold"))
    except Exception:  # noqa: BLE001 - fontconfig may be missing; use pygame's default font
        return None


def one_line(text: object, limit: int = 240) -> str:
    """Collapses all whitespace (newlines, tabs) to single spaces and caps the length.

    pygame draws control characters as missing-glyph boxes, and free-form trainer messages
    (tracebacks, XLA OOM reports) can be kilobytes long."""
    return " ".join(str(text).split())[: max(0, int(limit))]


class FontBook:
    """Font cache keyed by (kind, pixel size) plus LRU caches of rendered and fitted text."""

    def __init__(self, text_cache_size: int = 768, fit_cache_size: int = 512):
        if not pygame.font.get_init():
            pygame.font.init()
        self._paths = {kind: _find_font(kind) for kind in _FONT_FILES}
        self._fonts: dict[tuple[str, int], pygame.font.Font] = {}
        self._text: OrderedDict = OrderedDict()
        self._text_cache_size = text_cache_size
        self._fit: OrderedDict = OrderedDict()  # (text, size, max_width, kind, min_size) -> (text, size)
        self._fit_cache_size = fit_cache_size

    def font(self, size: int, kind: str = "regular") -> pygame.font.Font:
        size = max(8, int(size))
        key = (kind, size)
        f = self._fonts.get(key)
        if f is None:
            path = self._paths.get(kind)
            try:
                f = pygame.font.Font(path, size)
            except (OSError, TypeError, pygame.error):
                f = pygame.font.Font(None, int(size * 1.25))
                f.set_bold(kind == "bold")
            self._fonts[key] = f
        return f

    def text(self, text: str, size: int, color: Color, kind: str = "regular") -> pygame.Surface:
        key = (text, int(size), kind, color)
        surf = self._text.get(key)
        if surf is not None:
            self._text.move_to_end(key)
            return surf
        surf = self.font(size, kind).render(text, True, color)
        self._text[key] = surf
        if len(self._text) > self._text_cache_size:
            self._text.popitem(last=False)
        return surf

    def fit(self, text: str, size: int, color: Color, max_width: int, kind: str = "regular",
            min_size: int = 10) -> pygame.Surface:
        """Renders text shrinking the font (then ellipsizing) until it fits max_width.

        Header lines are re-fitted every frame, so the layout decision is memoised; a miss
        costs O(log n) measurements of bounded length even for a multi-KB message."""
        key = (text, int(size), int(max_width), kind, int(min_size))
        hit = self._fit.get(key)
        if hit is not None:
            self._fit.move_to_end(key)
        else:
            hit = self._fit[key] = self._fit_layout(text, int(size), int(max_width), kind, int(min_size))
            if len(self._fit) > self._fit_cache_size:
                self._fit.popitem(last=False)
        return self.text(hit[0], hit[1], color, kind)

    def _fit_layout(self, text: str, size: int, max_width: int, kind: str, min_size: int) -> tuple[str, int]:
        # No glyph is narrower than ~2 px even at the smallest font size, so characters past
        # max_width / 2 can never be visible: cap first so every measurement below is bounded.
        cap = max(16, max_width // 2)
        clipped = len(text) > cap
        if clipped:
            text = text[:cap]
        s = size
        while s > min_size and self.font(s, kind).size(text)[0] > max_width:
            s = max(min_size, int(s * 0.92))
        f = self.font(s, kind)
        if clipped or f.size(text)[0] > max_width:
            lo, hi = 1, len(text)  # longest prefix that still fits together with the ellipsis
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if f.size(text[:mid] + "…")[0] <= max_width:
                    lo = mid
                else:
                    hi = mid - 1
            text = text[:lo].rstrip() + "…"
        return text, s


def render_parts(fonts: "FontBook", parts: list[tuple[str, bool]], size: int, unit_size: int, color: Color,
                 unit_color: Color, max_width: int, kind: str = "bold") -> pygame.Surface:
    """Big numbers with smaller unit labels on a shared baseline, shrunk to fit max_width."""
    while True:
        f_num, f_unit = fonts.font(size, kind), fonts.font(unit_size, "regular")
        width = sum((f_unit if unit else f_num).size(text)[0] for text, unit in parts)
        if width <= max_width or size <= 12:
            break
        size, unit_size = int(size * 0.92), max(10, int(unit_size * 0.92))
    asc = f_num.get_ascent()
    out = pygame.Surface((max(1, width), f_num.get_height()), pygame.SRCALPHA)
    x = 0
    for text, unit in parts:
        img = fonts.text(text, unit_size if unit else size, unit_color if unit else color, "regular" if unit else kind)
        y = asc - (f_unit.get_ascent() if unit else asc)
        out.blit(img, (x, y))
        x += img.get_width()
    return out


def blit_anchored(dst: pygame.Surface, src: pygame.Surface, pos: tuple[float, float], anchor: str = "topleft") -> pygame.Rect:
    rect = src.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
    dst.blit(src, rect)
    return rect


def panel(surface: pygame.Surface, rect: pygame.Rect, radius: int, fill: Color = PANEL, edge: Color = PANEL_EDGE) -> None:
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, edge, rect, width=1, border_radius=radius)


def thick_aalines(surface: pygame.Surface, color: Color, points: Sequence[tuple[float, float]], width: int) -> None:
    """Anti-aliased polyline of approx. `width` px (stacked offset aalines)."""
    if len(points) < 2:
        return
    if width <= 1:
        pygame.draw.aalines(surface, color, False, points)
        return
    r = (width - 1) / 2.0
    offsets = [(0.0, 0.0)]
    steps = max(1, int(math.ceil(r)))
    for i in range(1, steps + 1):
        d = min(r, float(i))
        offsets += [(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)]
        if d > 1:
            k = d * 0.7071
            offsets += [(k, k), (-k, k), (k, -k), (-k, -k)]
    for dx, dy in offsets:
        pygame.draw.aalines(surface, color, False, [(x + dx, y + dy) for x, y in points])


# ---------------------------------------------------------------------------
# Number formatting (Spanish: decimal comma, narrow-space thousands)
# ---------------------------------------------------------------------------
def fmt_int(value: Optional[float]) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    s = f"{int(round(value)):,}".replace(",", NNBSP)
    return s.replace("-", "−")


def fmt_float(value: Optional[float], digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    s = f"{value:,.{digits}f}"
    s = s.replace(",", "\x00").replace(".", ",").replace("\x00", NNBSP)
    return s.replace("-", "−")


def fmt_compact(value: Optional[float], digits: int = 3) -> str:
    """Short human number: 987, 12 345, 123,4 k, 48,2 M, 1,23 G."""
    if value is None or not math.isfinite(value):
        return "—"
    a = abs(value)
    if a < 10:
        return fmt_float(value, 2) if a % 1 else fmt_int(value)
    if a < 100_000:
        return fmt_int(value) if a >= 100 or a % 1 == 0 else fmt_float(value, 1)
    for div, suffix in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if a >= div:
            v = value / div
            dec = max(0, digits - len(str(int(abs(v)))))
            return f"{fmt_float(v, dec)} {suffix}"
    return fmt_int(value)


def fmt_axis(value: float, step: float) -> str:
    """Tick label with just enough decimals for the tick step."""
    if abs(value) >= 100_000:
        return fmt_compact(value, 3)
    if step >= 1 or step <= 0:
        return fmt_int(value)
    dec = min(4, max(0, int(math.ceil(-math.log10(step)))))
    return fmt_float(value, dec)


def fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "—"
    s = int(seconds)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    if s < 86400:
        return f"{s // 3600} h {(s % 3600) // 60:02d} min"
    return f"{s // 86400} d {(s % 86400) // 3600:02d} h"


def duration_parts(seconds: Optional[float]) -> list[tuple[str, bool]]:
    """fmt_duration split into (text, is_unit) parts for big-number/small-unit rendering."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return [("—", False)]
    s = int(seconds)
    if s < 60:
        return [(str(s), False), (" s", True)]
    if s < 3600:
        return [(str(s // 60), False), (" min ", True), (f"{s % 60:02d}", False), (" s", True)]
    if s < 86400:
        return [(str(s // 3600), False), (" h ", True), (f"{(s % 3600) // 60:02d}", False), (" min", True)]
    return [(str(s // 86400), False), (" d ", True), (f"{(s % 86400) // 3600:02d}", False), (" h", True)]


def unit_parts(text: str) -> list[tuple[str, bool]]:
    """"48,2 M" -> [("48,2", False), (" M", True)]; text without a unit stays one part."""
    head, sep, tail = text.rpartition(" ")
    if sep and tail and not any(ch.isdigit() for ch in tail):
        return [(head, False), (" " + tail, True)]
    return [(text, False)]


def fmt_tick(value: float) -> str:
    """Compact axis label without trailing zeros: 500, 12 000, 250 k, 2 M, 2,5 M."""
    a = abs(value)
    for div, suffix in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if a >= div and (div > 1e3 or a >= 1e5):
            text = f"{value / div:.2f}".rstrip("0").rstrip(".").replace(".", ",").replace("-", "−")
            return f"{text} {suffix}"
    return fmt_int(value)


def fmt_ago(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds):
        return ""
    if seconds < 1.5:
        return "ahora"
    return "hace " + fmt_duration(seconds)


def nice_step(span: float, target_ticks: int) -> float:
    if span <= 0 or not math.isfinite(span):
        return 1.0
    raw = span / max(1, target_ticks)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            return m * mag
    return 10 * mag


def nice_range(lo: float, hi: float, target_ticks: int, integer: bool = False) -> tuple[float, float, float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        lo, hi = 0.0, 1.0
    if hi - lo < 1e-9:
        pad = max(abs(hi) * 0.1, 1.0 if integer else 1e-3)
        lo, hi = lo - pad, hi + pad
    step = nice_step(hi - lo, target_ticks)
    if integer:
        step = max(1.0, round(step))
    return math.floor(lo / step + 1e-9) * step, math.ceil(hi / step - 1e-9) * step, step


def fit_range(lo: float, hi: float, target_ticks: int, max_intervals: int,
              integer: bool = False) -> tuple[float, float, float]:
    """nice_range with at most `max_intervals` tick intervals, so a short panel's labels never
    touch: a coarser nice step, or (integer axes such as the level) evenly spaced integers from
    the data's own floor, e.g. 1 and 7 instead of 0, 2, 4, 6 crowded into one text line."""
    max_intervals = max(1, int(max_intervals))
    y0, y1, step = nice_range(lo, hi, target_ticks, integer)
    if (y1 - y0) / step <= max_intervals + 1e-9:
        return y0, y1, step
    if integer:
        base = math.floor(lo + 1e-9)
        span = max(1, math.ceil(hi - 1e-9) - base)
        step = math.ceil(span / max_intervals)
        return float(base), float(base + step * math.ceil(span / step)), float(step)
    y0, y1, step = nice_range(lo, hi, max_intervals)
    return y0, y1, (step if (y1 - y0) / step <= max_intervals + 1e-9 else y1 - y0)


def tick_values(lo: float, hi: float, step: float, limit: int = 64) -> list[float]:
    """lo, lo + step, ... up to hi (half-step tolerance). Index-based, so it always ends, even
    at magnitudes where `v += step` no longer changes v."""
    if not (step > 0 and math.isfinite(lo) and math.isfinite(hi)):
        return [lo] if math.isfinite(lo) else []
    n = (hi - lo) / step + 0.5
    n = 0 if math.isnan(n) else int(min(max(n, 0.0), float(limit)))
    return [lo + j * step for j in range(n + 1)]


def _ema_loop(y: np.ndarray, weight: float) -> np.ndarray:
    out = np.empty(y.size, np.float64)
    last = 0.0
    w = float(weight)
    for i, v in enumerate(y.tolist()):
        last = last * w + (1.0 - w) * v
        out[i] = last / (1.0 - w ** (i + 1))
    return out


def ema_smooth(y: np.ndarray, weight: float, max_points: int = 1500) -> np.ndarray:
    """TensorBoard-style debiased exponential moving average.

    Long series are block-averaged first (EMA over blocks with weight**block, interpolated
    back), keeping chart redraws O(n) numpy instead of an O(n) Python loop."""
    n = y.size
    if weight <= 0 or n == 0:
        return y
    if n <= max_points:
        return _ema_loop(y, weight)
    b = int(math.ceil(n / max_points))
    m = (n + b - 1) // b
    padded = np.concatenate([y, np.repeat(y[-1], m * b - n)])
    blocks = _ema_loop(padded.reshape(m, b).mean(axis=1), weight ** b)
    centers = np.arange(m) * b + (b - 1) / 2.0
    return np.interp(np.arange(n), centers, blocks)


# ---------------------------------------------------------------------------
# Line charts
# ---------------------------------------------------------------------------
@dataclass
class Series:
    key: str
    label: str
    color: Color
    smooth: float = 0.0  # EMA weight; >0 draws a bold smoothed line over a faint raw band
    step: bool = False  # draw as a step line (monotonic "best so far" style)
    width: float = 1.0  # relative line width
    fmt: Callable[[Optional[float]], str] = fmt_compact
    # Rows where this metric is true are drawn as grey dots, outside the smoothed line (episode
    # stats biased low because every game restarted recently: "ep_censored").
    censor_key: Optional[str] = None


@dataclass
class Panel:
    series: list[Series]
    weight: float = 1.0  # relative height
    y_zero: bool = True  # include 0 in the y range when data is non-negative
    integer: bool = False
    caption: str = ""  # small label drawn inside the panel (small multiples)
    min_span: float = 0.0  # minimum y span (avoids magnifying noise on flat curves)


@dataclass
class ChartStyle:
    scale: float
    fonts: FontBook

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.scale)))


class LineChart:
    """A titled chart card with one or more stacked panels sharing the x axis."""

    def __init__(self, title: str, panels: list[Panel], x_key: str = "env_steps", x_label: str = "pasos de entorno"):
        self.title = title
        self.panels = panels
        self.x_key = x_key
        self.x_label = x_label

    def render(self, size: tuple[int, int], store, style: ChartStyle) -> pygame.Surface:
        w, h = size
        surf = pygame.Surface((w, h))
        surf.fill(BG)
        px = style.px
        fonts = style.fonts
        panel(surf, surf.get_rect(), px(14))
        pad = px(20)
        f_title, f_legend, f_tick = px(30), px(23), px(20)

        title = fonts.text(self.title, f_title, INK, "bold")
        surf.blit(title, (pad, pad - px(4)))
        top = pad + title.get_height() + px(4)

        # Legend row (colored chip + label + latest value), wraps under the title if needed.
        items = []
        for pnl in self.panels:
            for s in pnl.series:
                items.append((s, fonts.text(s.label, f_legend, INK2), fonts.text(s.fmt(store.last(s.key)), f_legend, INK, "bold")))
        chip_w, gap = px(26), px(10)
        legend_w = sum(chip_w + gap + a.get_width() + px(8) + b.get_width() for _, a, b in items) + gap * 2 * max(0, len(items) - 1)
        if pad + title.get_width() + px(40) + legend_w <= w - pad:
            lx, ly = w - pad - legend_w, pad + (title.get_height() - items[0][1].get_height()) // 2 if items else pad
        else:
            lx, ly = pad, top
            top += (items[0][1].get_height() if items else 0) + px(6)
        for s, label, value in items:
            cy = ly + label.get_height() // 2
            pygame.draw.line(surf, s.color, (lx, cy), (lx + chip_w, cy), px(4))
            lx += chip_w + gap
            surf.blit(label, (lx, ly))
            lx += label.get_width() + px(8)
            surf.blit(value, (lx, ly))
            lx += value.get_width() + gap * 2

        x_all = store.column(self.x_key) if len(store) else np.zeros(0)
        tick_h = fonts.font(f_tick).get_height()
        plot_top = top + px(10)
        plot_bottom = h - pad - tick_h - px(6)
        if len(store) == 0 or not np.isfinite(x_all).any():
            msg = fonts.text("Sin datos todavía", px(26), MUTED)
            blit_anchored(surf, msg, (w / 2, (plot_top + plot_bottom) / 2), "center")
            return surf

        # Data per panel (x must be finite; points sorted by x).
        finite_x = np.isfinite(x_all)
        order = np.argsort(np.where(finite_x, x_all, np.inf), kind="stable")[: int(finite_x.sum())]
        xs = x_all[order]
        x_lo, x_hi = float(xs[0]), float(xs[-1])
        if x_hi - x_lo < 1e-9:
            x_lo, x_hi = x_lo - 1, x_hi + 1
        y_label_w = 0
        panel_data = []
        total_weight = sum(p.weight for p in self.panels)
        # Stacked panels: room for a tick label (or caption) plus clear space, so the lower
        # panel's top tick never reads as a continuation of the upper panel's axis.
        gap_y = tick_h + px(26)
        avail_h = max(20, plot_bottom - plot_top - gap_y * (len(self.panels) - 1))
        tick_pitch = max(tick_h + px(6), px(40))  # minimum vertical distance between y ticks
        any_censored = False
        for pnl in self.panels:
            lines = []
            lo, hi = math.inf, -math.inf
            for s in pnl.series:
                y = store.column(s.key)[order]
                ok = np.isfinite(y)
                cens, breaks = None, np.zeros(0, np.int64)
                if s.censor_key:
                    flagged = ok & (store.column(s.censor_key)[order] > 0.5)
                    if flagged.any():
                        cens = (xs[flagged], y[flagged])
                        ok &= ~flagged
                        lo, hi = min(lo, float(cens[1].min())), max(hi, float(cens[1].max()))
                        any_censored = True
                if not ok.any():
                    lines.append((s, None, None, None, cens, breaks))
                    continue
                sx, sy = xs[ok], y[ok]
                sm = ema_smooth(sy, s.smooth) if s.smooth > 0 else sy
                if cens is not None:  # no line bridging the censored rows (the EMA runs on)
                    pos, before = np.flatnonzero(ok), np.cumsum(flagged)
                    breaks = np.flatnonzero(before[pos[1:]] > before[pos[:-1]]) + 1
                lines.append((s, sx, sy, sm, cens, breaks))
                lo, hi = min(lo, float(sy.min()), float(sm.min())), max(hi, float(sy.max()), float(sm.max()))
            if not math.isfinite(lo):
                lo, hi = 0.0, 1.0
            if pnl.y_zero and lo >= 0:
                lo = 0.0
            if hi - lo < pnl.min_span:
                hi = lo + pnl.min_span
            ph = int(avail_h * pnl.weight / total_weight)
            n_ticks = max(2, min(5, ph // tick_pitch))
            # Never more intervals than text lines fit (the short level panel reaches level 6+).
            y0, y1, ystep = fit_range(lo, hi, n_ticks, ph // (tick_h + px(6)), pnl.integer)
            ticks = []
            for v in tick_values(y0, y1, ystep):
                label = fonts.text(fmt_axis(v, ystep), f_tick, MUTED)
                ticks.append((v, label))
                y_label_w = max(y_label_w, label.get_width())
            panel_data.append((pnl, lines, y0, y1, ticks))

        plot_left = pad + y_label_w + px(10)
        plot_right = w - pad - px(8)
        plot_w = max(10, plot_right - plot_left)

        def to_px(xv: np.ndarray) -> np.ndarray:
            return plot_left + (xv - x_lo) / (x_hi - x_lo) * plot_w

        y_cursor = plot_top
        for k, (pnl, lines, y0, y1, ticks) in enumerate(panel_data):
            ph = int(avail_h * pnl.weight / total_weight)
            ptop, pbot = y_cursor, y_cursor + ph
            y_cursor = pbot + gap_y
            stacked_above = k < len(panel_data) - 1  # another panel follows below this one

            def to_py(yv, ptop=ptop, pbot=pbot, y0=y0, y1=y1):
                return pbot - (yv - y0) / (y1 - y0) * (pbot - ptop)

            for v, label in ticks:
                yy = int(round(to_py(v)))
                pygame.draw.line(surf, GRID if v != y0 else AXIS, (plot_left, yy), (plot_right, yy), 1)
                if stacked_above and v == y0 == 0:
                    continue  # the AXIS-coloured baseline already reads as 0; keeps panels apart
                blit_anchored(surf, label, (plot_left - px(10), yy), "midright")
            cap_right = plot_left
            if pnl.caption:
                cap = fonts.text(pnl.caption, f_tick, INK2)
                if k > 0:  # lower panels: caption sits in the gap above, clear of the data
                    blit_anchored(surf, cap, (plot_left + px(8), ptop - px(4)), "bottomleft")
                else:
                    surf.blit(cap, (plot_left + px(8), ptop - px(2)))
                    cap_right = plot_left + px(8) + cap.get_width()
            if k == 0 and any_censored:  # top-left: early (low) data, so normally empty
                note = fonts.fit("censurado tras reinicio", f_tick, CENSORED, plot_w // 2)
                cx, cy = cap_right + px(12), ptop - px(2) + note.get_height() // 2
                pygame.draw.circle(surf, CENSORED, (cx, cy), max(2, px(4)))
                blit_anchored(surf, note, (cx + px(10), cy), "midleft")

            clip = surf.get_clip()
            surf.set_clip(pygame.Rect(plot_left - px(6), ptop - px(6), plot_w + px(12), ph + px(12)))
            r = max(2, px(3))
            for s, sx, sy, sm, cens, breaks in lines:
                if cens is not None:
                    for cx, cy in zip(to_px(cens[0]).tolist(), to_py(cens[1]).tolist()):
                        pygame.draw.circle(surf, CENSORED, (int(cx), int(cy)), r)
            for s, sx, sy, sm, cens, breaks in lines:
                if sx is None:
                    continue
                parts = np.split(np.arange(sx.size), breaks)
                for j, idx in enumerate(parts):
                    self._draw_series(surf, s, to_px(sx[idx]), sy[idx], sm[idx], to_py, plot_w, px,
                                      end_dot=j == len(parts) - 1)
            surf.set_clip(clip)

        # Shared x axis: title at the right end, tick labels where they do not collide.
        xl = fonts.text(self.x_label, f_tick, MUTED)
        xl_rect = xl.get_rect(topright=(plot_right, plot_bottom + px(6)))
        if xl.get_width() < plot_w // 2:
            surf.blit(xl, xl_rect)
        else:
            xl_rect = pygame.Rect(plot_right, 0, 0, 0)
        x0, x1, xstep = nice_range(x_lo, x_hi, max(2, plot_w // px(130)))
        last_right = -1e9
        for v in tick_values(x0, x1, xstep):
            if x_lo - 1e-9 <= v <= x_hi + 1e-9:
                xx = float(to_px(np.array([v]))[0])
                label = fonts.text(fmt_tick(v), f_tick, MUTED)
                rect = label.get_rect(midtop=(int(xx), plot_bottom + px(6)))
                if rect.left < plot_left - px(4):
                    rect.left = plot_left - px(4)
                pygame.draw.line(surf, AXIS, (int(xx), plot_bottom - px(2)), (int(xx), plot_bottom + px(3)), 1)
                if rect.left > last_right + px(14) and rect.right < xl_rect.left - px(14):
                    surf.blit(label, rect)
                    last_right = rect.right
        return surf

    @staticmethod
    def _draw_series(surf, s: Series, x: np.ndarray, raw: np.ndarray, smooth: np.ndarray, to_py, plot_w: int, px,
                     end_dot: bool = True) -> None:
        width = max(1, int(round(px(3) * s.width)))
        n = x.size
        buckets = None
        if n > plot_w:  # aggregate to one point per pixel column
            col = np.clip((x - x[0]).astype(np.int64), 0, None)
            starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
            counts = np.diff(np.r_[starts, n])
            buckets = (starts, counts)
            xb = x[starts]
            raw_lo = np.minimum.reduceat(raw, starts)
            raw_hi = np.maximum.reduceat(raw, starts)
            sm_b = np.add.reduceat(smooth, starts) / counts
        if s.smooth > 0:
            faint = mix(s.color, PANEL, 0.62)
            if buckets is not None:
                top = list(zip(xb.tolist(), to_py(raw_hi).tolist()))
                bot = list(zip(xb.tolist(), to_py(raw_lo).tolist()))
                if len(top) >= 2:
                    pygame.draw.polygon(surf, faint, top + bot[::-1])
                pts = list(zip(xb.tolist(), to_py(sm_b).tolist()))
            else:
                pts_raw = list(zip(x.tolist(), to_py(raw).tolist()))
                if len(pts_raw) >= 2:
                    pygame.draw.aalines(surf, faint, False, pts_raw)
                pts = list(zip(x.tolist(), to_py(smooth).tolist()))
        else:
            if buckets is not None:
                yv = to_py(raw_hi if s.step else sm_b)
                pts = list(zip(xb.tolist(), yv.tolist()))
            else:
                pts = list(zip(x.tolist(), to_py(raw).tolist()))
        if s.step and len(pts) >= 2:
            stepped = [pts[0]]
            for (xa, ya), (xb_, yb) in zip(pts, pts[1:]):
                stepped += [(xb_, ya), (xb_, yb)]
            pts = stepped
        if len(pts) >= 2:
            thick_aalines(surf, s.color, pts, width)
        if pts and end_dot:
            ex, ey = pts[-1]
            r = max(3, px(6))
            pygame.draw.circle(surf, PANEL, (int(ex), int(ey)), r + max(1, px(2)))
            pygame.draw.circle(surf, s.color, (int(ex), int(ey)), r)


def draw_sparkline(surf: pygame.Surface, rect: pygame.Rect, values: Sequence[float], color: Color,
                   width: int = 2, y_zero: bool = True) -> None:
    vals = np.asarray([v for v in values if v is not None and math.isfinite(v)], np.float64)
    if vals.size < 2 or rect.width < 4 or rect.height < 4:
        return
    lo, hi = (0.0 if y_zero and vals.min() >= 0 else float(vals.min())), float(vals.max())
    if hi - lo < 1e-9:
        hi = lo + 1.0
    xs = np.linspace(rect.left, rect.right - 1, vals.size)
    ys = rect.bottom - 1 - (vals - lo) / (hi - lo) * (rect.height - 2)
    pts = list(zip(xs.tolist(), ys.tolist()))
    fill = mix(color, PANEL, 0.78)
    pygame.draw.polygon(surf, fill, pts + [(rect.right - 1, rect.bottom), (rect.left, rect.bottom)])
    thick_aalines(surf, color, pts, width)


def draw_meter(surf: pygame.Surface, rect: pygame.Rect, frac: Optional[float], color: Color,
               track: Color = (30, 34, 54)) -> None:
    """Horizontal rounded progress bar (frac in [0, 1]; None draws only the track)."""
    radius = rect.height // 2
    pygame.draw.rect(surf, track, rect, border_radius=radius)
    if frac is None or not math.isfinite(frac):
        return
    f = max(0.0, min(1.0, frac))
    if f <= 0:
        return
    fill = pygame.Rect(rect.left, rect.top, max(rect.height, int(rect.width * f)), rect.height)
    pygame.draw.rect(surf, color, fill, border_radius=radius)
