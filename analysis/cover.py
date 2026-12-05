"""The post's cover candidates (1600 x 900, no title, one message), from the run's own numbers.

    .venv/bin/python analysis/cover.py      # docs/figures/cover_<name>.png and docs/figures/covers.png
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

if __name__ == "__main__" and "--one" in sys.argv:
  print(pk.save_cover(one_chip("sub"), os.path.join(FIG, "cover_one_chip.png")))
  sys.exit(0)

if __name__ == "__main__" and "--v2" in sys.argv:
  paths = [pk.save_cover(f(), os.path.join(FIG, f"cover_{f.__name__}.png")) for f in (chip_map, copies, games)]
  print("wrote", pk.contact_sheet(paths, os.path.join(FIG, "covers_v2.png"), title=TITLE))
  sys.exit(0)


if __name__ == "__main__":
  paths = [pk.save_cover(f(), os.path.join(FIG, f"cover_{f.__name__}.png")) for f in (ruler, chips, board)]
  print("wrote", pk.contact_sheet(paths, os.path.join(FIG, "covers.png"), title=TITLE))
