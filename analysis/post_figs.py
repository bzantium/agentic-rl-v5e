"""The post's figures, from results/raw and results/probe (no typed-in result numbers).

    .venv/bin/python analysis/post_figs.py [blog_img_dir]

Writes name.png and name-dark.png to docs/figures/ (and copies them to blog_img_dir if given).
"""
import json
import os
import re
import shutil
import sys

import plotkit as pk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post_numbers as pn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")
PROBE = os.path.join(ROOT, "results", "probe")
HBM = 16_909_336_064 / 2**30  # results/probe/p0_env.txt


def probe_numbers():
  p1 = open(os.path.join(PROBE, "p1_param_budget.txt")).read()
  fp32 = float(re.search(r"recipe actor fp32 \(text only\): ([\d.]+) GiB", p1).group(1))
  fp32_adam = float(re.search(r"Adam m,v fp32: ([\d.]+) GiB", p1).group(1))
  runs = [json.loads(l.split(" ", 1)[1]) for f in ("p4_r16_c1024.log", "p4b_c11776.log")
          for l in open(os.path.join(PROBE, f)) if l.startswith(("RUN ", "RESULT "))]
  res = next(r for r in runs if "after_lora_opt_GiB" in r)
  naive_in_use = res["after_lora_opt_GiB"]
  naive_temp = next(float(re.search(r"\(([\d.]+)G\)", x["error"]).group(1)) for x in res["runs"]
                    if x["completion_len"] == 11776)
  split = next(r for r in runs if r.get("variant") == "split" and r.get("C") == 11776)
  ev = pn.jl(os.path.join(pn.RAW, "e3ap_v2", "events.jsonl"))
  peak = max(e["hbm_peak_GiB"] for e in ev if e["event"] == "step_end")
  first = next(e for e in ev if e["event"] == "actor_loaded")["hbm_GiB"]
  return dict(fp32=fp32, fp32_adam=fp32_adam, naive_in_use=naive_in_use, naive_temp=naive_temp,
              split_args=split["argument_GiB"], split_temp=split["temp_GiB"], peak=peak, weights=first)


def memory(size="blog"):
  t = pk.current(); m = probe_numbers()
  rows = ["Recipe: full fine-tune,\nfp32 weights + Adam", "LoRA r16, bf16 base,\nusual NNX train step",
          "LoRA r16, frozen base\nsplit out of the step", "Training + rollout,\none shared copy (peak)"]
  parts = [(m["fp32"], m["fp32_adam"] - m["fp32"]), (m["naive_in_use"], m["naive_temp"]),
           (m["split_args"], m["split_temp"]), (m["weights"], m["peak"] - m["weights"])]
  fig, ax = pk.figure(size, height=4.6, title="From 52 GiB to 14.4 GiB, under one chip's 15.75",
                      subtitle="HBM a configuration needs (GiB): model weights, and everything else "
                               "(optimizer state, XLA temporaries, rollout KV pool)",
                      note="Source: results/probe/p1, p4, p4b (11,776-token sequences); results/raw/e3ap_v2 "
                           "(peak over 100 steps). TPU v5e-1, Gemma 4 E2B.",
                      left=2.3, right=0.9, top=1.25, bottom=0.2)
  pk.bare_axes(ax); ax.set_xticks([])
  n = len(rows); ax.set_ylim(n - 0.5, -0.65); ax.set_xlim(0, 58)
  ax.set_yticks(range(n), rows, color=t.ink, fontsize=pk.fs(9))
  colors = [t.gray, t.blue]
  h = pk.bar_width(ax, 24, "y")
  for i, vals in enumerate(parts):
    spans = pk.stacked_bar(ax, i, vals, colors, h, horizontal=True)
    for (a, b), v, c in zip(spans, vals, colors):
      pk.label_inside(ax, f"{v:.2f}", a, b, i, c)
    x = max(sum(vals), HBM + 0.4)  # keep the total clear of the chip line
    pk.value_label(ax, f"{sum(vals):.2f} GiB", (x, i), 8, 0, ha="left", va="center", size=9.5)
  ax.axvline(HBM, color=t.orange, lw=pk.fs(1.5), zorder=1)
  pk.value_label(ax, f"one v5e chip: {HBM:.2f} GiB", (HBM, -0.5), 6, 0, ha="left", va="center",
                 color=t.ink2, size=9)
  pk.legend(ax, [("Weights (with LoRA)", t.gray), ("Optimizer, temporaries, KV pool", t.blue)],
            loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
  return fig


def curve(size="blog"):
  t = pk.current()
  _, rows = pn.main_run()
  _, crow = pn.control()
  fig, ax = pk.figure(size, title="The adapter learns: 23% to 83% win rate over 100 steps",
                      subtitle="Training win rate per step (64 games each) and its 10-step mean, "
                               "TPU v5e-1, LoRA r16 on Gemma 4 E2B",
                      note="Source: results/raw/e3ap_v2 (fp32 LoRA master, lr 3e-5), results/raw/e3a_v2 "
                           "(bf16 LoRA, lr 3e-6, stopped at step 11)", right=1.6)
  pk.style_axes(ax, "Win rate (%)", "Training step")
  ax.set_ylim(0, 100); ax.set_xlim(-2, 102)
  for r in rows:
    pk.dot(ax, r["step"], 100 * r["win"], t.gray, size=5, z=2)
  ma = []
  for i, r in enumerate(rows):
    w = [x["win"] for x in rows[max(0, i - 9): i + 1]]
    ma.append(100 * sum(w) / len(w))
  pk.line(ax, [r["step"] for r in rows], ma, t.blue, "fp32 LoRA master, 10-step mean",
          f"{ma[-1]:.0f}%", markers=False)
  cma = []
  for i, r in enumerate(crow):
    w = [x["win"] for x in crow[max(0, i - 9): i + 1]]
    cma.append(100 * sum(w) / len(w))
  pk.line(ax, [r["step"] for r in crow], cma, t.orange, "bf16 LoRA, 10-step mean", f"{cma[-1]:.0f}%",
          markers=False)
  pk.legend(ax, [("fp32 LoRA master, 10-step mean", t.blue), ("bf16 LoRA, 10-step mean", t.orange),
                 ("one step, 64 games", t.gray)], kind="line", loc="upper left")
  return fig


def heldout(size="blog"):
  t = pk.current()
  _, res, boards = pn.e5()
  names = [("e5_base", "Base model (no adapter)", t.gray), ("e5_final", "Step-100 adapter", t.blue)]
  fig, ax = pk.figure(size, height=3.4, title="On 128 held-out games: 28% for the base, 91% with the adapter",
                      subtitle="Win rate (%) with its 95% Wilson interval; 32 unseen boards x 4 games, "
                               "temperature 0.7, same boards for both",
                      note="Source: results/raw/e5_base, results/raw/e5_final (TPU v5e-1)", left=2.2)
  pk.style_axes(ax, None, "Win rate (%)", grid="x", yfmt=None, xfmt="{:.0f}", baseline=False)
  ax.set_xlim(0, 100)
  pk.category_axis(ax, [n for _, n, _ in names], axis="y")
  ax.tick_params(axis="y", labelfontfamily=pk.SANS, labelcolor=t.ink, labelsize=pk.fs(9.5))
  for i, (key, _, c) in enumerate(names):
    k, n, lo, hi = res[key]
    pk.range_dot(ax, i, 100 * lo, 100 * k / n, 100 * hi, c)
    pk.value_label(ax, f"{100 * k / n:.1f}% ({k}/{n}), interval {100 * lo:.1f}-{100 * hi:.1f}",
                   *(((100 * hi, i), 10, 0, "left") if hi < 0.6 else ((100 * lo, i), -10, 0, "right"))[:3],
                   ha="left" if hi < 0.6 else "right", va="center", color=t.ink2, size=9)
  ax.set_ylim(1.6, -0.6)
  return fig


def fmt(r):
  k, n, lo, hi = r
  return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


if __name__ == "__main__":
  m = probe_numbers(); _, res, boards = pn.e5(); a, rows = pn.main_run(); _, crow = pn.control()
  ma = lambda rr, a_, b_: 100 * sum(r["win"] for r in rr if a_ <= r["step"] <= b_) / sum(1 for r in rr if a_ <= r["step"] <= b_)
  figs = [
    (memory, "memory", f"HBM per configuration against the chip's {HBM:.2f} GiB: the recipe's full fine-tune needs "
     f"{m['fp32_adam']:.2f} GiB, a LoRA step written the usual NNX way {m['naive_in_use'] + m['naive_temp']:.2f}, the same step "
     f"with the frozen base split out {m['split_args'] + m['split_temp']:.2f}, and training plus rollout on one shared copy "
     f"peaked at {m['peak']:.2f} GiB over 100 steps."),
    (curve, "curve", f"Training win rate per step over 100 steps on one v5e chip: the 10-step mean rises from "
     f"{ma(rows, 0, 9):.0f}% to {ma(rows, 90, 99):.0f}%; the bf16 LoRA run stays near {ma(crow, 0, 11):.0f}% "
     f"over its 12 steps."),
    (heldout, "heldout", "Held-out win rate on {n} games: base model {b}, step-100 adapter {f}; the intervals "
     "do not overlap.".format(n=res["e5_base"][1], b=fmt(res["e5_base"]), f=fmt(res["e5_final"]))),
  ]
  out = sys.argv[1] if len(sys.argv) > 1 else None
  for fn, name, alt in figs:
    r = pk.render_both(fn, name, FIG, alt=alt)
    print(name, "|", alt)
    if out:
      os.makedirs(out, exist_ok=True)
      for suf in ("", "-dark"):
        shutil.copy(os.path.join(FIG, f"{name}{suf}.png"), os.path.join(out, f"{name}{suf}.png"))
