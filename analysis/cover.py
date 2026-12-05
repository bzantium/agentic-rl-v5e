"""The post's cover candidates (1600 x 900, no title, one message), from the run's own numbers.

    .venv/bin/python analysis/cover.py --one   # the post's cover: docs/figures/cover.png (H2a)
    .venv/bin/python analysis/cover.py         # first-round candidates; other rounds: --v2, --mem,
                                               # --one-v5e, --patched, --ideas, --takeoff, --h2-surfaces
"""
import json
import os
import sys

import plotkit as pk
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post_figs as pf  # noqa: E402
import post_numbers as pn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")
TITLE = "Poor Man's Agentic RL: Gemma 4 on One 16 GB TPU Chip"


def box(ax, x, y, w, h, color, r=1.2, z=2, **kw):
  ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                              facecolor=color, lw=0, zorder=z, **kw))


def ruler():
  """Two memory budgets at true scale against one chip's line."""
  m = pf.probe_numbers(); hbm = pf.HBM
  fig, ax, s = pk.cover_canvas("paper")
  x0, unit = 10, 140 / 55
  ax.plot([x0, x0 + 55 * unit], [22, 22], color=s.ink, lw=1.2, zorder=3)
  for v in range(0, 56, 5):
    ax.plot([x0 + v * unit] * 2, [22, 22 + (3.5 if v % 10 == 0 else 2)], color=s.ink, lw=1, zorder=3)
    if v % 10 == 0:
      pk.cover_label(ax, s, x0 + v * unit, 16, f"{v} GiB" if v == 50 else f"{v}", size=10, ha="center",
                     color=s.ink2)
  box(ax, x0, 52, m["fp32_adam"] * unit, 10, s.ink2)
  pk.cover_label(ax, s, x0 + hbm * unit + 3, 65.5, "the recipe: full fine-tune, fp32 + Adam", size=11,
                 color=s.ink)
  box(ax, x0, 34, m["peak"] * unit, 10, s.accent)
  pk.cover_label(ax, s, x0 + hbm * unit + 3, 39, "this run: LoRA, one shared copy", size=11,
                 color=s.ink, va="center")
  xc = x0 + hbm * unit
  ax.plot([xc, xc], [26, 70], color=s.ink, lw=1.4, ls=(0, (2, 2)), zorder=4)
  pk.cover_label(ax, s, xc + 1.5, 71, "one v5e chip", size=10, color=s.ink)
  pk.cover_message(ax, s, 150, 82, f"{m['fp32_adam']:.0f} GiB of recipe, {m['peak']:.1f} GiB used", ha="right")
  return fig


def chips():
  """Eight chips' worth of recipe, one chip lit."""
  fig, ax, s = pk.cover_canvas("night", glow=(118, 45))
  # left: the reference host, eight chips in a 2 x 4 block, drawn as outlines
  for i in range(8):
    cx, cy = 14 + (i % 4) * 15, 30 + (i // 4) * 17
    ax.add_patch(Rectangle((cx, cy), 12, 12, facecolor="none", edgecolor=s.line, lw=1.2, zorder=2))
  pk.cover_label(ax, s, 14, 22, "v6e-8: 8 chips x 32 GB", size=10, color=s.ink2)
  ax.annotate("", xy=(92, 45), xytext=(76, 45),
              arrowprops=dict(arrowstyle="-|>", color=s.ink2, lw=1.4), zorder=3)
  # right: one chip, filled to the measured peak
  hbm = pf.HBM; peak = pf.probe_numbers()["peak"]
  x, y, w, h = 104, 22, 28, 46
  ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=s.ink, lw=1.6, zorder=3))
  ax.add_patch(Rectangle((x, y), w, h * peak / hbm, facecolor=s.accent, lw=0, zorder=2))
  pk.cover_label(ax, s, x, 15, f"v5e: 1 chip, {peak:.1f} of {hbm:.2f} GiB", size=10, color=s.ink2)
  pk.cover_message(ax, s, 10, 80, "still learns: 28% to 91%\non held-out games")
  return fig


def board():
  """The game itself: a 6 x 6 board, the plane found, the strikes it took."""
  fig, ax, s = pk.cover_canvas("mint")
  # an example board: a real plane layout from the recipe's generator; the miss positions are
  # illustrative, not from a logged game (games.jsonl has no cell positions)
  import layouts  # the recipe's generator; the first training board's layout, as (row, col)
  plane = {(c, r) for r, c in layouts.board(43_000_000)}
  misses = {(3, 1), (4, 3), (2, 0), (5, 5), (3, 4), (0, 0), (4, 1), (2, 3)}
  x0, y0, c = 52, 10, 11.5
  for i in range(6):
    for j in range(6):
      x, y = x0 + i * c, y0 + (5 - j) * c
      ax.add_patch(Rectangle((x, y), c - 1.2, c - 1.2, facecolor=s.line, lw=0, zorder=1, alpha=0.55))
      if (i, j) in plane:
        ax.add_patch(Rectangle((x, y), c - 1.2, c - 1.2, facecolor=s.accent, lw=0, zorder=2))
      elif (i, j) in misses:
        ax.add_patch(Circle((x + (c - 1.2) / 2, y + (c - 1.2) / 2), 1.3, color=s.ink2, lw=0, zorder=2))
  _, res, _ = pn.e5()
  k, n, _, _ = res["e5_final"]
  pk.cover_message(ax, s, 10, 80, f"{k} of {n} held-out\ngames won")
  pk.cover_label(ax, s, x0, 4, "example board", size=9, color=s.ink2)
  return fig


def chip_map():
  """One chip's HBM as a treemap at true area: the frozen weights, the rollout engine, and the
  sliver that learns."""
  m = pf.probe_numbers(); hbm = pf.HBM
  ev = pn.jl(os.path.join(pn.RAW, "e3ap_v2", "events.jsonl"))
  before = next(e for e in ev if e["event"] == "before_rl_engine")["hbm_GiB"]
  ready = next(e for e in ev if e["event"] == "rl_engine_ready")["hbm_GiB"]
  weights, engine, lora = m["weights"], ready - before, 0.14  # 0.14: adapter + Adam state (inventory)
  work = m["peak"] - weights - engine - lora
  free = hbm - m["peak"]
  fig, ax, s = pk.cover_canvas("ink")
  x0, y0, W, H, g = 8, 16, 144, 58, 1.0
  def tile(x, y, w, h, color, edge=None, dash=False):
    ax.add_patch(FancyBboxPatch((x + g / 2, y + g / 2), w - g, h - g, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=color, edgecolor=edge or "none", lw=1.3 if edge else 0,
                                ls=(0, (3, 2)) if dash else "-", zorder=2))
  area = W * H / hbm  # units^2 per GiB
  ww = weights * area / H
  tile(x0, y0, ww, H, pk.shade(s.line, 0.15))
  pk.cover_label(ax, s, x0 + 4, y0 + H - 6, "frozen Gemma 4 weights", size=12, color=s.ink)
  rest_w = W - ww
  eh = engine * area / rest_w
  tile(x0 + ww, y0 + H - eh, rest_w, eh, pk.shade(s.line, -0.05))
  pk.cover_label(ax, s, x0 + ww + 4, y0 + H - 6, "rollout engine and its cache", size=12, color=s.ink)
  low = H - eh  # what is left below the engine: working memory, the adapter, the headroom
  fw = free * area / low
  tile(x0 + W - fw, y0, fw, low, "none", edge=s.ink2, dash=True)
  pk.cover_label(ax, s, x0 + W - 3, y0 + low / 2, "free", size=10, color=s.ink2, ha="right", va="center")
  lw_ = lora * area / low
  wk = work * area / low
  tile(x0 + ww, y0, wk, low, pk.shade(s.line, -0.2))
  tile(x0 + ww + wk, y0, max(lw_, 1.6), low, s.accent)
  pk.cover_message(ax, s, 10, 84, "a sliver of the chip does the learning", size=17)
  ax_ = x0 + ww + wk + max(lw_, 1.6) / 2
  ax.plot([ax_, ax_], [y0 - 0.2, y0 - 3.5], color=s.accent, lw=1.2, zorder=3)
  pk.cover_label(ax, s, ax_, y0 - 7.5, "LoRA adapter", size=11, color=s.accent, ha="center", va="center")
  return fig


def copies():
  """Three copies of the weights the recipe would hold, two removed."""
  fig, ax, s = pk.cover_canvas("night", glow=(80, 40))
  w, h, gap = 38, 50, 9
  xs = [80 - 1.5 * w - gap + k * (w + gap) for k in range(3)]
  names = ["the trainer's copy", "the step's output", "the engine's copy"]
  for k, (x, name) in enumerate(zip(xs, names)):
    kept = k == 0
    ax.add_patch(FancyBboxPatch((x, 18), w, h, boxstyle="round,pad=0,rounding_size=2",
                                facecolor=s.accent if kept else "none", edgecolor="none" if kept else s.ink2,
                                lw=1.6, ls="-" if kept else (0, (4, 3)), zorder=2))
    for r in range(9):  # the layers of the model, as rows
      ax.add_patch(Rectangle((x + 4, 22 + r * 5), w - 8, 3, facecolor=pk.shade(s.accent, -0.25) if kept else "none",
                             edgecolor="none" if kept else s.line, lw=1.0, zorder=3))
    pk.cover_label(ax, s, x + w / 2, 12, name, size=11, color=s.ink if kept else s.ink2, ha="center")
    pk.cover_label(ax, s, x + w / 2, 70.5, "kept" if kept else "removed", size=10, ha="center",
                   color=s.ink if kept else s.ink2)
  pk.cover_message(ax, s, 10, 83, "one set of weights trains and plays", size=17)
  return fig


def games():
  """128 held-out games before and after training, one square per game."""
  _, res, _ = pn.e5()
  kb, n, _, _ = res["e5_base"]; kf, _, _, _ = res["e5_final"]
  fig, ax, s = pk.cover_canvas("paper")
  cols, rows, c = 16, 8, 4.2
  for k_, (x0, label, won) in enumerate([(10, "base model", kb), (82.8, "after training", kf)]):
    for i in range(n):
      cx, cy = x0 + (i % cols) * c, 24 + (rows - 1 - i // cols) * c
      on = i < won
      ax.add_patch(FancyBboxPatch((cx + 0.35, cy + 0.35), c - 0.7, c - 0.7, boxstyle="round,pad=0,rounding_size=0.6",
                                  facecolor=(s.accent if k_ else s.ink2) if on else "none",
                                  edgecolor="none" if on else s.line, lw=0.9, zorder=2))
    pk.cover_label(ax, s, x0, 16, f"{label}: games won", size=12, color=s.ink)
  pk.cover_message(ax, s, 10, 80, "the same unseen games, before and after", size=17)
  return fig


def _v5e_chip(ax, s, x, y, w, label=True):
  """One v5e chip at (x, y), w wide: package with pins, a die with the game board, two memory stacks.
  Drawn for w = 40; other widths scale every length and line."""
  import layouts
  k = w / 40
  for i in range(7):
    t = x + 6 * k + i * (w - 12 * k) / 6
    ax.plot([t, t], [y - 3 * k, y], color=s.ink2, lw=2 * k, zorder=2, solid_capstyle="round")
    ax.plot([t, t], [y + w, y + w + 3 * k], color=s.ink2, lw=2 * k, zorder=2, solid_capstyle="round")
    u = y + 6 * k + i * (w - 12 * k) / 6
    ax.plot([x - 3 * k, x], [u, u], color=s.ink2, lw=2 * k, zorder=2, solid_capstyle="round")
    ax.plot([x + w, x + w + 3 * k], [u, u], color=s.ink2, lw=2 * k, zorder=2, solid_capstyle="round")
  ax.add_patch(FancyBboxPatch((x, y), w, w, boxstyle=f"round,pad=0,rounding_size={2.5 * k}",
                              facecolor=pk.shade(s.bg, 0.25), edgecolor=s.ink2, lw=1.5 * k, zorder=3))
  for hy in (y + 8 * k, y + w - 18 * k):
    ax.add_patch(FancyBboxPatch((x + w - 13 * k, hy), 7 * k, 10 * k, boxstyle=f"round,pad=0,rounding_size={k}",
                                facecolor=pk.shade(s.bg, 0.45), lw=0, zorder=4))
  d, dx, dy = w - 21 * k, x + 5 * k, y + 10 * k
  ax.add_patch(FancyBboxPatch((dx, dy), d, d, boxstyle=f"round,pad=0,rounding_size={1.5 * k}",
                              facecolor=pk.shade(s.bg, -0.45), lw=0, zorder=4))
  plane = {(c, r) for r, c in layouts.board(43_000_000)}
  c = (d - 4 * k) / 6
  for i in range(6):
    for j in range(6):
      on = (i, j) in plane
      ax.add_patch(Rectangle((dx + 2 * k + i * c + 0.4 * k, dy + 2 * k + (5 - j) * c + 0.4 * k), c - 0.8 * k, c - 0.8 * k,
                             facecolor=s.accent if on else pk.shade(s.bg, -0.2), lw=0, zorder=5))
  if label:
    pk.cover_label(ax, s, x + 5 * k, y + 4 * k, "the game it learns", size=9, color=s.ink)


def one_chip(mem=None):
  """The title's picture as the move itself: v6e-8 (eight faint chips) to v5e-1 (one chip with the
  game on its die), the names set large."""
  fig, ax, s = pk.cover_canvas("indigo", glow=(112, 44))
  # v6e-8: eight chips, faint, dashed
  for i in range(8):
    cx, cy = 12 + (i % 4) * 14, 20 + (1 - i // 4) * 16
    ax.add_patch(FancyBboxPatch((cx, cy), 11, 11, boxstyle="round,pad=0,rounding_size=1",
                                facecolor="none", edgecolor=s.ink2, lw=1.2, ls=(0, (3, 2)), alpha=0.6, zorder=2))
  left, right = {"replace": ("256 GB", "16 GB"), "mult": ("8 × 32 GB", "1 × 16 GB"), "times": ("v6e × 8", "v5e × 1")}.get(mem, ("v6e-8", "v5e-1"))
  size = 34 if mem == "mult" else 46
  centered = mem in ("sub", "times")
  t_left = ax.text(12 + (3 * 14 + 11) / 2 if centered else 12, 60.5 if centered else 58, left, fontsize=size, weight="bold", color=s.ink2, fontfamily=pk.SANS, ha="center" if centered else "left", va="bottom", alpha=0.75)
  ax.annotate("", xy=(88, 32), xytext=(72, 32), arrowprops=dict(arrowstyle="-|>", color=s.ink, lw=2.2, mutation_scale=22), zorder=3)
  _v5e_chip(ax, s, 100, 12, 40)
  x, y, w = 100, 12, 40
  t_right = ax.text(x + w / 2 if centered else x - 3, 60.5 if centered else 58, right, fontsize=size, weight="bold", color=s.ink, fontfamily=pk.SANS, ha="center" if centered else "left", va="bottom")
  if mem in ("sub", "times"):
    r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    for t, label, color, alpha in ((t_left, "256 GB", s.ink2, 0.75), (t_right, "16 GB", s.ink, 1.0)):
      bb = t.get_window_extent(r); (x0, _), (x1, _) = inv.transform([(bb.x0, 0), (bb.x1, 0)])
      ax.text((x0 + x1) / 2, 63.6, label, fontsize=20, color=color, fontfamily=pk.SANS, ha="center", va="top", alpha=alpha)
  pk.cover_message(ax, s, 10, 79, "same game, same reward, and it still learns", size=17)
  return fig


def _bandaid(ax, s, cx, cy, angle, length, width=5.0, z=8):
  """A band-aid centered at (cx, cy), turned by angle degrees: a pale strip, a darker pad, air holes."""
  import math
  from matplotlib.transforms import Affine2D
  tr = Affine2D().rotate_deg(angle).translate(cx, cy) + ax.transData
  tape, pad = pk.shade(s.ink2, 0.35), pk.shade(s.ink2, -0.12)
  ax.add_patch(FancyBboxPatch((-length / 2, -width / 2), length, width, boxstyle=f"round,pad=0,rounding_size={width / 2}",
                              facecolor=tape, edgecolor=pk.shade(s.bg, -0.3), lw=0.8, zorder=z, transform=tr))
  ax.add_patch(FancyBboxPatch((-length * 0.17, -width * 0.36), length * 0.34, width * 0.72,
                              boxstyle=f"round,pad=0,rounding_size={width * 0.12}", facecolor=pad, lw=0, zorder=z + 0.1,
                              transform=tr))
  a = math.radians(angle)
  for side in (-1, 1):
    for u in (0.27, 0.36):
      for v in (-0.2, 0.2):
        px, py = side * u * length, v * width
        ax.add_patch(Circle((cx + px * math.cos(a) - py * math.sin(a), cy + px * math.sin(a) + py * math.cos(a)),
                            0.22 * width / 5, facecolor=pk.shade(s.ink2, -0.2), lw=0, zorder=z + 0.1))


def _patch_chip(ax, s, x, y, w, label=True):
  """The v5e chip with three band-aids on its package, clear of the die and the board on it."""
  _v5e_chip(ax, s, x, y, w, label=label)
  k = w / 40
  for cx, cy, a, L in ((2.6, 37.6, 45, 17), (40.2, 23.0, 78, 15), (38.6, 1.8, 38, 16)):
    _bandaid(ax, s, x + cx * k, y + cy * k, a, L * k, 5 * k)


def patched(variant="a"):
  """The one_chip cover with the chip held together by band-aids (the patches that made it fit).
  a: the current cover plus band-aids. b: the v6e-8 side as a ghost behind glass, names only.
  c: an eight-socket tray, seven sockets empty, the patched v5e chip in one."""
  if variant == "c":
    return _tray()
  fig, ax, s = pk.cover_canvas("indigo", glow=(112, 44))
  ghost = variant == "b"
  for i in range(8):
    cx, cy = 12 + (i % 4) * 14, 20 + (1 - i // 4) * 16
    ax.add_patch(FancyBboxPatch((cx, cy), 11, 11, boxstyle="round,pad=0,rounding_size=1", facecolor="none",
                                edgecolor=s.ink2, lw=1.0 if ghost else 1.2, ls=(0, (3, 2)),
                                alpha=0.3 if ghost else 0.6, zorder=2))
  if ghost:  # a shop window over the chips: a pale pane and two sheen streaks, clipped to it
    pane = FancyBboxPatch((7, 14), 63, 39, boxstyle="round,pad=0,rounding_size=2", facecolor=s.ink, alpha=0.07,
                          edgecolor="none", zorder=3)
    ax.add_patch(pane)
    ax.add_patch(FancyBboxPatch((7, 14), 63, 39, boxstyle="round,pad=0,rounding_size=2", facecolor="none",
                                edgecolor=s.ink2, alpha=0.35, lw=1.0, zorder=3))
    for x0, wd in ((20, 7), (31, 2.5)):
      streak = ax.fill([x0, x0 + wd, x0 + wd + 22, x0 + 22], [14, 14, 53, 53], color=s.ink, alpha=0.08, lw=0, zorder=3)[0]
      streak.set_clip_path(pane)
  cxl = 12 + (3 * 14 + 11) / 2
  ax.annotate("", xy=(88, 32), xytext=(72, 32), arrowprops=dict(arrowstyle="-|>", color=s.ink, lw=2.2, mutation_scale=22), zorder=3)
  x, y, w = 100, 12, 40
  _patch_chip(ax, s, x, y, w)
  if ghost:
    ax.text(cxl, 58, "v6e-8", fontsize=38, weight="bold", color=s.ink2, fontfamily=pk.SANS, ha="center",
            va="bottom", alpha=0.4)
    ax.text(x + w / 2, 58, "v5e-1", fontsize=46, weight="bold", color=s.ink, fontfamily=pk.SANS, ha="center",
            va="bottom")
  else:
    t_left = ax.text(cxl, 60.5, "v6e-8", fontsize=46, weight="bold", color=s.ink2, fontfamily=pk.SANS, ha="center",
                     va="bottom", alpha=0.75)
    t_right = ax.text(x + w / 2, 60.5, "v5e-1", fontsize=46, weight="bold", color=s.ink, fontfamily=pk.SANS,
                      ha="center", va="bottom")
    r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    for t, label, color, alpha in ((t_left, "256 GB", s.ink2, 0.75), (t_right, "16 GB", s.ink, 1.0)):
      bb = t.get_window_extent(r); (x0, _), (x1, _) = inv.transform([(bb.x0, 0), (bb.x1, 0)])
      ax.text((x0 + x1) / 2, 63.6, label, fontsize=20, color=color, fontfamily=pk.SANS, ha="center", va="top", alpha=alpha)
  pk.cover_message(ax, s, 10, 79, "same game, same reward, and it still learns", size=17)
  return fig


def _tray():
  """Eight sockets on one board, seven empty, the patched v5e chip in the eighth."""
  fig, ax, s = pk.cover_canvas("indigo", glow=(96, 52))
  sw, gap, m = 26, 5, 6
  bw, bh = 4 * sw + 3 * gap + 2 * m, 2 * sw + gap + 2 * m
  bx, by = 80 - bw / 2, 5.5
  ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=2.5",
                              facecolor=pk.shade(s.bg, -0.18), edgecolor=s.line, lw=1.2, zorder=1))
  for hx, hy in ((bx + 2.5, by + 2.5), (bx + bw - 2.5, by + 2.5), (bx + 2.5, by + bh - 2.5), (bx + bw - 2.5, by + bh - 2.5)):
    ax.add_patch(Circle((hx, hy), 0.9, facecolor=pk.shade(s.bg, -0.4), edgecolor=s.line, lw=0.8, zorder=2))
  occupied = (2, 0)  # (column, row from the top)
  for i in range(4):
    for j in range(2):
      sx, sy = bx + m + i * (sw + gap), by + m + (1 - j) * (sw + gap)
      if (i, j) == occupied:
        cw = sw - 5
        _patch_chip(ax, s, sx + 2.5, sy + 2.5, cw, label=False)
        continue
      ax.add_patch(FancyBboxPatch((sx, sy), sw, sw, boxstyle="round,pad=0,rounding_size=1.2", facecolor="none",
                                  edgecolor=s.ink2, lw=1.1, ls=(0, (3, 2)), alpha=0.5, zorder=2))
      for a in range(5):  # the socket's contact pads
        for b in range(5):
          ax.add_patch(Circle((sx + 6 + a * (sw - 12) / 4, sy + 6 + b * (sw - 12) / 4), 0.45,
                              facecolor=s.ink2, alpha=0.22, lw=0, zorder=2))
      ax.fill([sx + 1.5, sx + 4.5, sx + 1.5], [sy + sw - 1.5, sy + sw - 1.5, sy + sw - 4.5], color=s.ink2, alpha=0.35,
              lw=0, zorder=2)
  pk.cover_label(ax, s, bx + m, by + 2.9, "v6e-8 board", size=10, color=s.ink2, va="center")
  pk.cover_message(ax, s, 10, 82, "same game, same reward, and it still learns", size=17)
  return fig


# ---- round 3: four ideas with no chip-vs-chip comparison ------------------------------------------

def _plane(o, r, c):
  """The recipe's 8-cell plane (the rule in layouts.board): a cross of five plus a three-cell tail,
  orientation o around center (r, c). Cells are (row, col), row 0 at the top."""
  tail = {0: [(r, c - 2), (r - 1, c - 2), (r + 1, c - 2)], 1: [(r + 2, c), (r + 2, c + 1), (r + 2, c - 1)],
          2: [(r, c + 2), (r - 1, c + 2), (r + 1, c + 2)], 3: [(r - 2, c), (r - 2, c + 1), (r - 2, c - 1)]}[o]
  return frozenset(tail + [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])


def _sketch(artist, scale=1.0, length=60, randomness=12):
  artist.set_sketch_params(scale, length, randomness)
  return artist


def _rot(pts, angle, cx, cy):
  import math
  a = math.radians(angle)
  return [(cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)) for x, y in pts]


def _poly(ax, pts, z=4, **kw):
  from matplotlib.patches import Polygon
  p = Polygon(pts, closed=True, zorder=z, **kw)
  ax.add_patch(p)
  return p


def _paper_airplane(ax, s, cx, cy, L, ang, z=5):
  """A folded paper airplane in the accent color, tail at (cx, cy), L long, nose turned ang degrees up."""
  k = L / 40
  N, B = (L, 0), (0, 0)
  wing_up, wing_lo, keel = (2 * k, 15 * k), (6 * k, -9 * k), (5 * k, -5 * k)
  edge = dict(edgecolor=pk.shade(s.accent, -0.45), lw=1.4, joinstyle="round")
  _poly(ax, _rot([N, B, wing_lo], ang, cx, cy), z=z, facecolor=pk.shade(s.accent, -0.15), **edge)
  _poly(ax, _rot([N, B, keel], ang, cx, cy), z=z + 1, facecolor=pk.shade(s.accent, -0.35), **edge)
  _poly(ax, _rot([N, B, wing_up], ang, cx, cy), z=z + 2, facecolor=pk.shade(s.accent, 0.2), **edge)
  _poly(ax, _rot([N, (0, 3.2 * k), (L * 0.9, 0.25 * k)], ang, cx, cy), z=z + 2.5, facecolor=pk.shade(s.accent, 0.05),
        lw=0)


def _notebook(ax, s, step=4.5):
  import numpy as np
  for v in np.arange(0, 161, step):
    ax.plot([v, v], [0, 90], color=s.line, lw=0.6, alpha=0.7, zorder=0)
  for v in np.arange(0, 91, step):
    ax.plot([0, 160], [v, v], color=s.line, lw=0.6, alpha=0.7, zorder=0)


def paper_plane():
  """D: the game's plane as a homemade paper airplane, gliding off a board drawn on squared paper."""
  import numpy as np
  fig, ax, s = pk.cover_canvas("paper")
  for v in np.arange(0, 161, 4.5):  # the notebook's squares
    ax.plot([v, v], [0, 90], color=s.line, lw=0.6, alpha=0.7, zorder=0)
  for v in np.arange(0, 91, 4.5):
    ax.plot([0, 160], [v, v], color=s.line, lw=0.6, alpha=0.7, zorder=0)
  c, x0, y0 = 9.0, 13.5, 13.5  # the board: 6 x 6 of two notebook squares each
  for k in range(7):
    _sketch(ax.plot([x0 + k * c] * 2, [y0, y0 + 6 * c], color=s.ink2, lw=1.4, zorder=2)[0])
    _sketch(ax.plot([x0, x0 + 6 * c], [y0 + k * c] * 2, color=s.ink2, lw=1.4, zorder=2)[0])
  plane = _plane(1, 2, 3)
  hits = {(1, 3), (2, 2), (2, 3), (3, 3), (4, 3)}
  misses = {(0, 0), (1, 1), (3, 5), (5, 1), (2, 0), (0, 4)}
  assert hits <= plane and not misses & plane
  for (r, q) in hits:
    _sketch(ax.add_patch(Rectangle((x0 + q * c + 1.2, y0 + (5 - r) * c + 1.2), c - 2.4, c - 2.4,
                                   facecolor=s.accent, edgecolor=pk.shade(s.accent, -0.25), lw=1.0, zorder=3)), 0.8)
  for (r, q) in misses:
    cx, cy, h = x0 + q * c + c / 2, y0 + (5 - r) * c + c / 2, 2.2
    for d in (1, -1):
      _sketch(ax.plot([cx - h, cx + h], [cy - d * h, cy + d * h], color=s.ink, lw=1.6, zorder=3,
                      solid_capstyle="round")[0], 0.6)
  # the flight: a pencil dash from the board up to the plane
  t = np.linspace(0, 1, 80)
  px = (1 - t) ** 3 * 69 + 3 * (1 - t) ** 2 * t * 88 + 3 * (1 - t) * t ** 2 * 70 + t ** 3 * 104
  py = (1 - t) ** 3 * 42 + 3 * (1 - t) ** 2 * t * 50 + 3 * (1 - t) * t ** 2 * 76 + t ** 3 * 62
  _sketch(ax.plot(px, py, color=s.ink2, lw=1.4, ls=(0, (4, 3)), zorder=3)[0], 0.5)
  _paper_airplane(ax, s, 104, 56, 40, 18)
  return fig


def carry_on():
  """E: a chip-sized carry-on, bulging, zipped over far more than it was made for."""
  from matplotlib.path import Path
  from matplotlib.patches import PathPatch
  fig, ax, s = pk.cover_canvas("indigo", glow=(80, 46))
  body = pk.shade(s.bg, 0.25)
  x0, x1, y0, y1, bulge = 50, 110, 10, 52, 5
  # what does not fit, behind the lid: a board corner, a stack of model layers, a wrench
  bx, by, cc = 80, 47, 4.2
  plane = _plane(1, 1, 2)
  for i in range(6):
    for j in range(6):
      pts = _rot([(i * cc + .4, (5 - j) * cc + .4), (i * cc + cc - .4, (5 - j) * cc + .4),
                  (i * cc + cc - .4, (5 - j) * cc + cc - .4), (i * cc + .4, (5 - j) * cc + cc - .4)], -14, bx, by)
      _poly(ax, pts, z=1.6, facecolor=s.accent if (j, i) in plane else pk.shade(s.bg, -0.45), lw=0)
  _poly(ax, _rot([(-1, -1), (6 * cc + 1, -1), (6 * cc + 1, 6 * cc + 1), (-1, 6 * cc + 1)], -14, bx, by), z=1.5,
        facecolor=pk.shade(s.bg, -0.25), lw=0)
  for k in range(4):  # model layers, fanned out of the gap
    pts = _rot([(0, 0), (30, 0), (30, 4.2), (0, 4.2)], 16, 58 + k * 1.2, 47 + k * 5.4)
    _poly(ax, pts, z=1.4 + k * 0.01, facecolor=pk.shade(s.ink2, -0.05 - 0.08 * k), edgecolor=s.bg, lw=1.2)
  for w in (_rot([(0, -1.1), (22, -1.1), (22, 1.1), (0, 1.1)], 62, 76, 48),):  # the wrench
    _poly(ax, w, z=1.7, facecolor=s.ink, lw=0)
  wx, wy = _rot([(23, 0)], 62, 76, 48)[0]
  ax.add_patch(Circle((wx, wy), 3.4, facecolor=s.ink, lw=0, zorder=1.7))
  _poly(ax, _rot([(23.2, -1.3), (28, -1.3), (28, 1.3), (23.2, 1.3)], 62, 76, 48), z=1.75,
        facecolor=pk.shade(s.bg, 0.05), lw=0)
  # the bag: a bulging body with chip pins down its sides
  P = [(x0, y0 + 3), (x0 - bulge, (y0 + y1) / 2), (x0, y1 - 3), (x0, y1), ((x0 + x1) / 2, y1 + 4), (x1, y1),
       (x1, y1 - 3), (x1 + bulge, (y0 + y1) / 2), (x1, y0 + 3), (x1, y0), ((x0 + x1) / 2, y0 - 2.5), (x0, y0),
       (x0, y0 + 3)]
  codes = [Path.MOVETO] + [Path.CURVE3, Path.CURVE3, Path.LINETO] + [Path.CURVE3, Path.CURVE3] + [Path.LINETO] + \
      [Path.CURVE3, Path.CURVE3] + [Path.LINETO] + [Path.CURVE3, Path.CURVE3, Path.LINETO]
  ax.add_patch(PathPatch(Path(P, codes), facecolor=body, edgecolor=s.ink2, lw=1.6, zorder=3))
  for k in range(6):
    u = y0 + 7 + k * 6
    off = bulge * (1 - ((u - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2)
    for side, xs in ((-1, x0), (1, x1)):
      xe = xs + side * off * 0.5
      ax.plot([xe, xe + side * 3], [u, u], color=s.ink2, lw=2, zorder=2, solid_capstyle="round")
  # the zipper across the top, straining; the pull tab where it stopped
  zy = y1 - 5
  ax.plot([x0 + 3, x1 - 3], [zy, zy], color=pk.shade(s.bg, -0.3), lw=2.2, zorder=4)
  for k in range(40):
    zx = x0 + 4 + k * (x1 - x0 - 8) / 39
    ax.plot([zx, zx], [zy - 0.9, zy + 0.9], color=pk.shade(s.bg, -0.3), lw=1.0, zorder=4)
  box(ax, 90, zy - 7, 3.4, 7, s.ink, r=1.2, z=5)
  # the handle and one strap, taped where its buckle gave up
  ax.add_patch(FancyBboxPatch((72, y1 + 2.5), 16, 6, boxstyle="round,pad=0,rounding_size=3", facecolor="none",
                              edgecolor=s.ink2, lw=3, zorder=2))
  box(ax, 62, y0 - 2, 5, y1 - y0 + 5, pk.shade(s.bg, -0.2), r=0.8, z=3.5)
  _bandaid(ax, s, 64.5, 28, 82, 13, 5, z=6)
  for wx_ in (56, 104):
    ax.add_patch(Circle((wx_, y0 - 3.5), 2.6, facecolor=pk.shade(s.bg, -0.45), edgecolor=s.ink2, lw=1.4, zorder=2))
  for sx, sy, d in ((x0 - bulge - 4, 31, -1), (x1 + bulge + 4, 31, 1)):  # strain marks
    for dy in (-6, 0, 6):
      ax.plot([sx, sx + d * 3], [sy + dy, sy + dy * 1.25], color=s.ink2, lw=1.6, zorder=2, solid_capstyle="round")
  return fig


def learning():
  """F: three games from early to late training on boards the recipe generates; strikes left under each."""
  fig, ax, s = pk.cover_canvas("night", glow=(122, 40))
  games = [  # (plane, hits, misses): a lost game of 23 strikes, a win in 18, a win in 10
    (_plane(1, 2, 3), {(2, 2), (4, 4), (3, 3)},
     {(0, 0), (0, 2), (0, 5), (1, 0), (1, 4), (2, 0), (2, 5), (3, 1), (3, 4), (4, 0), (5, 0), (5, 2), (5, 3), (5, 5),
      (1, 2), (3, 0), (4, 5), (0, 3), (3, 5), (1, 5)}),
    (_plane(0, 2, 3), {(1, 1), (1, 3), (2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 3)},
     {(0, 0), (4, 4), (1, 2), (3, 2), (2, 5), (0, 3), (4, 2), (5, 1), (1, 4), (3, 4)}),
    (_plane(3, 3, 3), {(1, 2), (1, 3), (1, 4), (2, 3), (3, 2), (3, 3), (3, 4), (4, 3)}, {(2, 2), (4, 4)}),
  ]
  c, gap = 6.2, 11
  bw = 6 * c
  xs = [80 - 1.5 * bw - gap + k * (bw + gap) for k in range(3)]
  y0 = 22
  for k, (x0, (plane, hits, misses)) in enumerate(zip(xs, games)):
    assert hits <= plane and not misses & plane
    for i in range(6):
      for j in range(6):
        x, y = x0 + i * c, y0 + (5 - j) * c
        hit, miss = (j, i) in hits, (j, i) in misses
        ax.add_patch(FancyBboxPatch((x + 0.4, y + 0.4), c - 0.8, c - 0.8, boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor=s.accent if hit else s.line, lw=0, zorder=2))
        if miss:
          ax.add_patch(Circle((x + c / 2, y + c / 2), 0.9, facecolor=s.ink2, lw=0, zorder=3))
    n = len(hits) + len(misses)  # strikes used, out of the 23 a game allows
    sw = bw / 23
    for t in range(23):
      ax.add_patch(Rectangle((x0 + t * sw + 0.25, y0 - 6), sw - 0.5, 2.2, facecolor=s.ink2 if t < n else s.line,
                             lw=0, zorder=2))
    if k < 2:
      ax.annotate("", xy=(x0 + bw + gap - 3, y0 + 3 * c), xytext=(x0 + bw + 3, y0 + 3 * c),
                  arrowprops=dict(arrowstyle="-|>", color=s.ink2, lw=1.6, mutation_scale=16), zorder=3)
  pk.cover_message(ax, s, 10, 79, "same game, same reward, and it still learns", size=17)
  return fig


def _cardboard_chip(ax, s, cx, cy, w, ang=-5):
  """A TPU made at the kitchen table, centered at (cx, cy), w wide: cardboard with a corrugated cut
  edge, wire pins, "TPU" and the board in marker, a taped coin for a heat sink. Drawn for w = 56;
  other widths scale. Returns the center of one hit cell (where a plane takes off)."""
  import numpy as np
  f = w / 56
  card, card_d, marker = "#c9a16b", "#a67c47", "#1d1a17"
  tape = "#efe6c8"
  R = lambda pts: _rot(pts, ang, cx, cy)
  sq = lambda x, y, ww, hh: R([(x, y), (x + ww, y), (x + ww, y + hh), (x, y + hh)])
  for i in range(7):  # pins: bent wire, wobbly
    t = -w / 2 + 7 * f + i * (w - 14 * f) / 6
    for a, b in (((t, w / 2), (t, w / 2 + 5 * f)), ((t, -w / 2 - 5 * f), (t, -w / 2)),
                 ((w / 2, t), (w / 2 + 5 * f, t)), ((-w / 2 - 5 * f, t), (-w / 2, t))):
      (p, q) = R([a, b])
      _sketch(ax.plot([p[0], q[0]], [p[1], q[1]], color=s.ink2, lw=2.2 * f, zorder=2, solid_capstyle="round")[0], 0.7)
  # the cut edge shows its corrugation, then the face
  _poly(ax, sq(-w / 2 + 1.2 * f, -w / 2 - 2.2 * f, w, w), z=3, facecolor=card_d, lw=0)
  _poly(ax, sq(-w / 2, -w / 2, w, w), z=4, facecolor=card, lw=0)
  xx = np.linspace(-w / 2 + 1.2 * f, w / 2 + 1.2 * f, 60)
  ax.plot(*zip(*R(list(zip(xx, -w / 2 - 1.1 * f + 0.7 * f * np.sin(xx / f * 2.2))))), color=pk.shade(card_d, -0.25),
          lw=1.0, zorder=3.5)
  # the marker: "TPU" and the board doodled under it
  tx, ty = R([(-w / 2 + 6 * f, w / 2 - 12 * f)])[0]
  ax.text(tx, ty, "TPU", fontsize=40 * f, weight="bold", color=marker, fontfamily="Ubuntu", rotation=ang + 2,
          ha="left", va="center", zorder=6)
  c, bx, by = 5.4 * f, -w / 2 + 6 * f, -w / 2 + 6 * f
  plane = _plane(1, 2, 2)
  for (r, q) in plane:
    _sketch(_poly(ax, sq(bx + q * c + 0.6 * f, by + (5 - r) * c + 0.6 * f, c - 1.2 * f, c - 1.2 * f), z=5,
                  facecolor=s.accent, alpha=0.9, lw=0), 1.2)
  for i in range(7):
    for a, b in (((bx + i * c, by), (bx + i * c, by + 6 * c)), ((bx, by + i * c), (bx + 6 * c, by + i * c))):
      (p, q) = R([a, b])
      _sketch(ax.plot([p[0], q[0]], [p[1], q[1]], color=marker, lw=1.5 * f, zorder=5.5, solid_capstyle="round")[0], 1.0)
  for (r, q) in {(0, 0), (1, 4), (3, 0), (5, 5), (0, 3)}:
    assert (r, q) not in plane
    mx, my, h = bx + q * c + c / 2, by + (5 - r) * c + c / 2, 1.5 * f
    for d in (1, -1):
      (p, q2) = R([(mx - h, my - d * h), (mx + h, my + d * h)])
      _sketch(ax.plot([p[0], q2[0]], [p[1], q2[1]], color=marker, lw=1.6 * f, zorder=5.5)[0], 0.6)
  # a coin for a heat sink, taped down; masking tape on two corners
  ccx, ccy = R([(w / 2 - 10 * f, -w / 2 + 11 * f)])[0]
  ax.add_patch(Circle((ccx, ccy), 7 * f, facecolor="#cfd3da", edgecolor="#9aa0aa", lw=1.6, zorder=6))
  ax.add_patch(Circle((ccx, ccy), 5.4 * f, facecolor="none", edgecolor="#aeb3bc", lw=1.0, zorder=6))
  def strip(x, y, a, L, wd=5.5 * f, z=7):
    j = 0.6 * f
    pts = [(-L / 2, -wd / 2)] + [(L / 2 + (j if i % 2 else 0), -wd / 2 + i * wd / 6) for i in range(7)] + \
          [(-L / 2 - (j if i % 2 else 0), wd / 2 - i * wd / 6) for i in range(7)]
    _poly(ax, _rot(pts, a, x, y), z=z, facecolor=tape, alpha=0.88, lw=0)
  strip(ccx, ccy, ang + 30, 22 * f)
  for (u, v, a) in ((-w / 2, w / 2, ang - 45), (w / 2, w / 2, ang + 45)):
    strip(*R([(u, v)])[0], a, 16 * f)
  return R([(bx + 3.5 * c, by + 3.5 * c)])[0]  # center of the right-wing hit, row 2 col 3


def _takeoff(ax, s, start, tail, color, z=6.5):
  """The flight: a dashed rising curve from start to the plane's tail, flat at first, then lifting."""
  import numpy as np
  (x0, y0), (x1, y1) = start, tail
  t = np.linspace(0, 1, 90)
  c1, c2 = (x0 + (x1 - x0) * 0.45, y0 + (y1 - y0) * 0.02), (x0 + (x1 - x0) * 0.7, y0 + (y1 - y0) * 0.75)
  px = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * c1[0] + 3 * (1 - t) * t ** 2 * c2[0] + t ** 3 * x1
  py = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * c1[1] + 3 * (1 - t) * t ** 2 * c2[1] + t ** 3 * y1
  _sketch(ax.plot(px, py, color=color, lw=2.0, ls=(0, (4, 3)), zorder=z, solid_capstyle="round")[0], 0.5)
  ax.add_patch(Circle((x0, y0), 1.0, facecolor=color, lw=0, zorder=z))


def takeoff(variant="1"):
  """H: G's cardboard TPU with D's paper airplane taking off from the board doodled on it.
  1: on the blueprint surface. 2: on squared paper, the chip smaller and the plane bigger."""
  if variant == "1":
    fig, ax, s = pk.cover_canvas("blueprint")
    start = _cardboard_chip(ax, s, 52, 42, 52)
    tail, L, ang = (104, 60), 36, 28
  else:
    fig, ax, s = pk.cover_canvas("paper")
    _notebook(ax, s)
    start = _cardboard_chip(ax, s, 46, 40, 46)
    tail, L, ang = (98, 56), 46, 28
  _takeoff(ax, s, start, tail, s.ink)
  _paper_airplane(ax, s, *tail, L, ang, z=8)
  return fig


def cardboard():
  """G: a TPU made at the kitchen table: cardboard, tape, marker, a coin for a heat sink."""
  fig, ax, s = pk.cover_canvas("blueprint")
  _cardboard_chip(ax, s, 80, 44, 56)
  return fig


# ---- H2 surfaces: the 12/6 post's cover sits next to this one on cream with orange, so H2 moves off
# cream. Each surface keeps the plotkit Surface roles; the plane's orange moves off the 12/6 orange.

SURF_H2 = {
  "a": pk.Surface("cutting mat", bg="#2f5e4e", ink="#f3f1ea", ink2="#cfe2d8", line="#4f7d6c",
                  accent="#ff9a5c", accent2="#cfe2d8", glow="", note="green self-healing craft mat"),
  "b": pk.Surface("drafting pad", bg="#eef4fb", ink="#14243c", ink2="#4a6489", line="#c3d7ef",
                  accent="#f08537", accent2="#4a6489", glow="", note="pale blue engineering pad"),
  "c": pk.Surface("slate", bg="#262b31", ink="#eeeeea", ink2="#a9aeb5", line="#353b43",
                  accent="#ffb36b", accent2="#a9aeb5", glow="", note="dark slate desk"),
}


def _mat(ax, s):
  """A self-healing cutting mat: a fine grid, a brighter line every five squares, a 45 degree guide,
  and a ruler along the bottom edge."""
  import numpy as np
  step = 4.5
  for v in np.arange(0, 161, step):
    major = round(v / step) % 5 == 0
    ax.plot([v, v], [0, 90], color=pk.shade(s.line, 0.25) if major else s.line, lw=0.9 if major else 0.6, zorder=0)
  for v in np.arange(0, 91, step):
    major = round(v / step) % 5 == 0
    ax.plot([0, 160], [v, v], color=pk.shade(s.line, 0.25) if major else s.line, lw=0.9 if major else 0.6, zorder=0)
  ax.plot([92, 160], [0, 68], color=pk.shade(s.line, 0.25), lw=0.8, zorder=0)
  ax.plot([110, 160], [0, 50], color=pk.shade(s.line, 0.25), lw=0.8, ls=(0, (6, 4)), zorder=0)
  for i, v in enumerate(np.arange(step, 160, step)):  # the ruler: ticks up from the bottom, numbers every five
    major = (i + 1) % 5 == 0
    ax.plot([v, v], [0, 3.2 if major else 1.8], color=s.ink2, lw=1.0, zorder=0.5)
    if major and 8 <= v <= 152:
      ax.text(v, 4.4, str((i + 1) // 5 * 5), fontsize=8, color=s.ink2, fontfamily=pk.MONO, ha="center", va="bottom",
              zorder=0.5)


def takeoff_surface(kind="a"):
  """H2 on another surface. a: green cutting mat. b: pale blue drafting pad. c: dark slate."""
  s = SURF_H2[kind]
  fig, ax, s = pk.cover_canvas(s)
  if kind == "a":
    _mat(ax, s)
  elif kind == "b":
    _notebook(ax, s)
  else:  # slate: a soft pool of light where the chip sits
    from matplotlib.patches import Ellipse
    for r in range(80, 10, -3):
      ax.add_patch(Ellipse((58, 44), 2 * r, 1.4 * r, facecolor="#ffffff", alpha=0.008, lw=0, zorder=0))
  start = _cardboard_chip(ax, s, 46, 40, 46)
  tail = (98, 56)
  _takeoff(ax, s, start, tail, s.ink)
  _paper_airplane(ax, s, *tail, 46, 28, z=8)
  return fig


def _beside_previous(paths, prev, out, titles):
  """The home page's Recent Posts as it would look: this post's card above the 12/6 card, cover beside
  the title, one column per candidate."""
  import matplotlib.pyplot as plt
  from matplotlib.image import imread
  fig = plt.figure(figsize=(16.72, 4.6), dpi=100)
  fig.patch.set_facecolor("#808080")
  im_prev = imread(prev)
  for k, p in enumerate(paths):
    for row, (img, title) in enumerate(((imread(p), titles[0]), (im_prev, titles[1]))):
      x, y = 0.015 + k * 0.33, 0.5 - row * 0.47
      card = fig.add_axes((x, y, 0.315, 0.43)); card.set_xticks([]); card.set_yticks([])
      card.set_facecolor("#ffffff")
      for sp in card.spines.values():
        sp.set_visible(False)
      th = fig.add_axes((x + 0.006, y + 0.03, 0.135, 0.37)); th.imshow(img); th.axis("off")
      card.text(0.47, 0.5, title, fontsize=9.5, weight="bold", color="#16161a", fontfamily=pk.SANS, va="center",
                ha="left", wrap=True, transform=card.transAxes)
    fig.text(0.015 + k * 0.33 + 0.005, 0.99, "H2" + "abc"[k], fontsize=10, weight="bold", color="#ffffff",
             fontfamily=pk.SANS, va="top")
  fig.savefig(out, dpi=100, facecolor=fig.get_facecolor())
  plt.close(fig)
  return out

if __name__ == "__main__" and "--mem" in sys.argv:
  a = pk.save_cover(one_chip(), os.path.join(FIG, "cover_one_chip.png"))
  b = pk.save_cover(one_chip("sub"), os.path.join(FIG, "cover_one_chip_mem_sub.png"))
  c = pk.save_cover(one_chip("replace"), os.path.join(FIG, "cover_one_chip_mem.png"))
  d = pk.save_cover(one_chip("mult"), os.path.join(FIG, "cover_one_chip_mult.png"))
  e = pk.save_cover(one_chip("times"), os.path.join(FIG, "cover_one_chip_times.png"))
  print(pk.contact_sheet([b, e], os.path.join(FIG, "cover_mem_sheet.png"), cols=2, title=["B v6e-8, v5e-1", "E v6e x 8, v5e x 1"]))

if __name__ == "__main__" and "--patched" in sys.argv:
  paths = [pk.save_cover(patched(v), os.path.join(FIG, f"cover_patched_{v}.png")) for v in "abc"]
  print(pk.contact_sheet(paths, os.path.join(FIG, "cover_patched_sheet.png"), title=TITLE))
  sys.exit(0)

if __name__ == "__main__" and "--ideas" in sys.argv:
  fns = (("d", paper_plane), ("e", carry_on), ("f", learning), ("g", cardboard))
  paths = [pk.save_cover(f(), os.path.join(FIG, f"cover_idea_{k}_{f.__name__}.png")) for k, f in fns]
  # this round continues the lettering after A to C: contact_sheet letters with chr(65 + i), so shift
  # chr in its module for this one call
  import builtins
  mod = sys.modules[pk.contact_sheet.__module__]
  mod.chr = lambda n: builtins.chr(n + 3)
  try:
    print(pk.contact_sheet(paths, os.path.join(FIG, "cover_ideas_sheet.png"), title=TITLE))
  finally:
    del mod.chr
  sys.exit(0)

if __name__ == "__main__" and "--takeoff" in sys.argv:
  paths = [pk.save_cover(takeoff(v), os.path.join(FIG, f"cover_takeoff_h{v}.png")) for v in "12"]
  print(pk.contact_sheet(paths, os.path.join(FIG, "cover_takeoff_sheet.png"), title=TITLE, letters=False))
  sys.exit(0)

if __name__ == "__main__" and "--h2-surfaces" in sys.argv:
  import textwrap
  from PIL import Image
  paths = [pk.save_cover(takeoff_surface(k), os.path.join(FIG, f"cover_h2{k}.png")) for k in "abc"]
  sheet = pk.contact_sheet(paths, os.path.join(FIG, "cover_h2_surfaces_sheet.png"), title=TITLE, letters=False)
  blog = os.path.expanduser("~/project/bzantium.github.io/img/posts/20261206/cover-dials.png")
  prev_title = "A Steadier, Cheaper Judge: Gemini Decision 1 on Human Preference Pairs"
  wrap = lambda t: "\n".join(textwrap.wrap(t, 26))
  row = _beside_previous(paths, blog, os.path.join(FIG, "cover_h2_beside_prev.png"), [wrap(TITLE), wrap(prev_title)])
  a, b = Image.open(sheet).convert("RGB"), Image.open(row).convert("RGB")
  both = Image.new("RGB", (max(a.width, b.width), a.height + b.height), (128, 128, 128))
  both.paste(a, (0, 0)); both.paste(b, (0, a.height)); both.save(sheet)
  print(sheet)
  sys.exit(0)

if __name__ == "__main__" and "--one-v5e" in sys.argv:  # the cover before 2026-12-05: v6e-8 to v5e-1
  print(pk.save_cover(one_chip("sub"), os.path.join(FIG, "cover_one_chip.png")))
  sys.exit(0)

if __name__ == "__main__" and "--one" in sys.argv:  # the post's cover (owner pick 2026-12-05: H2a)
  print(pk.save_cover(takeoff_surface("a"), os.path.join(FIG, "cover.png")))
  sys.exit(0)

if __name__ == "__main__" and "--v2" in sys.argv:
  paths = [pk.save_cover(f(), os.path.join(FIG, f"cover_{f.__name__}.png")) for f in (chip_map, copies, games)]
  print("wrote", pk.contact_sheet(paths, os.path.join(FIG, "covers_v2.png"), title=TITLE))
  sys.exit(0)


if __name__ == "__main__":
  paths = [pk.save_cover(f(), os.path.join(FIG, f"cover_{f.__name__}.png")) for f in (ruler, chips, board)]
  print("wrote", pk.contact_sheet(paths, os.path.join(FIG, "covers.png"), title=TITLE))
