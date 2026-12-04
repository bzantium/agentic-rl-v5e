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


if __name__ == "__main__":
  paths = [pk.save_cover(f(), os.path.join(FIG, f"cover_{f.__name__}.png")) for f in (ruler, chips, board)]
  print("wrote", pk.contact_sheet(paths, os.path.join(FIG, "covers.png"), title=TITLE))
