"""Every number the post quotes about the main run (E3a'), the bf16 control (E3a), E5 and the
rollout probes, computed from results/raw. Prints markdown; `--write` replaces the AUTO blocks in
docs/results.md.

usage: python3 analysis/post_numbers.py [--write]
"""
import collections
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
TRAIN_SEED0 = 43_000_000


def jl(path):
  return [json.loads(l) for l in open(path)]


def wilson(k, n, z=1.96):
  p = k / n; d = 1 + z * z / n
  c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return c - h, c + h


def per_step(run):
  g = jl(RAW / run / "games.jsonl")
  by = collections.defaultdict(list)
  for x in g:
    if x["split"] == "train":
      by[(x["seed"] - TRAIN_SEED0) // 8].append(x)
  ev = jl(RAW / run / "events.jsonl")
  se = {}
  for e in ev:
    if e["event"] == "step_end":
      se[e["step"]] = e  # a resumed step keeps its last record
  rows = []
  for s in sorted(by):
    gs = by[s]; n = len(gs)
    rows.append(dict(step=s, n=n, win=sum(x["won"] for x in gs) / n,
                     invalid=sum(x["invalid"] for x in gs) / n, repeats=sum(x["repeats"] for x in gs) / n,
                     length=sum(x["game_length"] for x in gs) / n,
                     step_s=se.get(s, {}).get("global_step_time_s"), hbm_peak=se.get(s, {}).get("hbm_peak_GiB"),
                     rss=se.get(s, {}).get("host_rss_GiB")))
  return rows, ev


def mean(xs):
  xs = [x for x in xs if x is not None]
  return sum(xs) / len(xs) if xs else float("nan")


def main_run():
  rows, ev = per_step("e3ap_v2")
  out = ["### E3a': 100 steps, fp32 LoRA master, lr 3e-5 (results/raw/e3ap_v2)", ""]
  out.append(f"steps {rows[0]['step']}-{rows[-1]['step']}, games per step {sorted({r['n'] for r in rows})}")
  out += ["", "| steps | mean win % | invalid / game | repeats / game | game length | mean step s |",
          "|---|---:|---:|---:|---:|---:|"]
  for d in range(0, 100, 10):
    rr = [r for r in rows if d <= r["step"] < d + 10]
    out.append(f"| {d}-{d + 9} | {100 * mean(r['win'] for r in rr):.1f} | {mean(r['invalid'] for r in rr):.2f} | "
               f"{mean(r['repeats'] for r in rr):.2f} | {mean(r['length'] for r in rr):.2f} | "
               f"{mean(r['step_s'] for r in rr):.0f} |")
  w = {r["step"]: r["win"] for r in rows}
  m = lambda a, b: 100 * mean(w[s] for s in range(a, b + 1))
  out += ["", f"H4a: steps 0-4 {m(0, 4):.1f} % -> steps 16-20 {m(16, 20):.1f} % ({m(16, 20) - m(0, 4):+.1f} points)",
          f"5-step means (context against the published curve): 26-30 {m(26, 30):.1f} %, 41-45 {m(41, 45):.1f} %, "
          f"95-99 {m(95, 99):.1f} %"]
  ts = [r["step_s"] for r in rows if r["step_s"]]
  resumed = sorted({e["step"] for e in ev if e["event"] == "resume"} | {0})
  compile_steps = {0, 5, 63, 90}  # process starts: step 0, and the resumes at ckpt 5, 63, 90
  warm = [r["step_s"] for r in rows if r["step_s"] and r["step"] not in compile_steps]
  warm_late = [r["step_s"] for r in rows if r["step_s"] and r["step"] >= 6 and r["step"] not in compile_steps]
  out += [f"step time: sum over 100 steps {sum(ts) / 3600:.2f} h (includes the compile of each process start, "
          f"steps {sorted(compile_steps)}); warm steps median {st.median(warm):.0f} s, "
          f"min {min(warm):.0f}, max {max(warm):.0f}; warm steps 6-99 median {st.median(warm_late):.0f} s; "
          f"steps 50-99 median {st.median([r['step_s'] for r in rows if r['step'] >= 50 and r['step'] not in compile_steps]):.0f} s",
          f"HBM peak (any step): {max(r['hbm_peak'] for r in rows if r['hbm_peak']):.2f} GiB of 15.75; "
          f"host RSS at step end: {min(r['rss'] for r in rows if r['rss']):.1f}-{max(r['rss'] for r in rows if r['rss']):.1f} GiB",
          f"resume events at steps: {[e.get('ckpt_step', e['step']) for e in ev if e['event'] == 'resume']}"]
  tm = [e for e in ev if e["event"] == "train_metrics"]
  if tm:
    out.append(f"train_metrics: pg_clipfrac max {max(e['pg_clipfrac'] for e in tm)}, IS ratio mean range "
               f"{min(e['is_ratio_mean'] for e in tm):.3f}-{max(e['is_ratio_mean'] for e in tm):.3f}, grad_norm "
               f"{min(e['grad_norm'] for e in tm):.4f}-{max(e['grad_norm'] for e in tm):.4f}, entropy first {tm[0]['entropy']:.3f} "
               f"last {tm[-1]['entropy']:.3f}")
  return out, rows


def control():
  rows, _ = per_step("e3a_v2")
  return [f"### E3a: bf16 LoRA control, lr 3e-6 (results/raw/e3a_v2)", "",
          f"steps {rows[0]['step']}-{rows[-1]['step']}: mean win {100 * mean(r['win'] for r in rows):.1f} %, "
          f"steps 0-9 {100 * mean(r['win'] for r in rows if r['step'] < 10):.1f} %, invalid / game "
          f"{mean(r['invalid'] for r in rows):.2f}"], rows


def e5():
  res = {}
  out = ["### E5: 128 held-out games, base vs step-100 adapter (results/raw/e5_base, e5_final)", "",
         "| model | win % [95% Wilson] | wins / games | game length | invalid / game | repeats / game |",
         "|---|---:|---:|---:|---:|---:|"]
  boards = {}
  for name in ("e5_base", "e5_final"):
    g = [x for x in jl(RAW / name / "games.jsonl") if x["split"] == "eval"]
    n = len(g); k = sum(x["won"] for x in g); lo, hi = wilson(k, n)
    res[name] = (k, n, lo, hi)
    out.append(f"| {name} | {100 * k / n:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] | {k} / {n} | "
               f"{mean(x['game_length'] for x in g):.2f} | {mean(x['invalid'] for x in g):.2f} | "
               f"{mean(x['repeats'] for x in g):.2f} |")
    by = collections.defaultdict(list)
    for x in g:
      by[x["seed"]].append(x["won"])
    boards[name] = {s: sum(v) / len(v) for s, v in by.items()}
  common = sorted(set(boards["e5_base"]) & set(boards["e5_final"]))
  b = sum(boards["e5_final"][s] > boards["e5_base"][s] for s in common)
  wv = sum(boards["e5_final"][s] < boards["e5_base"][s] for s in common)
  out += ["", f"boards {len(common)} (seeds {min(common)}-{max(common)}): adapter better on {b}, worse on {wv}, "
          f"tied {len(common) - b - wv}"]
  return out, res, boards


def probes():
  out = ["### Rollout probes (2 steps each, E3a' config otherwise; results/raw/pq_*)", "",
         "| probe | change from M1 | step 1 s | HBM peak GiB | host RSS at step 0 end GiB |",
         "|---|---|---:|---:|---:|"]
  desc = {"pq_m1": "E3a' rollout config (max_num_seqs 64, page 16)", "pq_r1": "max_num_seqs 32",
          "pq_r1b": "max_num_seqs 32 (rerun, tcmalloc decommit)", "pq_r2": "max_num_seqs 32, page 128",
          "pq_r3": "PLE on host, 9 GiB KV, 48 games in flight, page 128"}
  for r, d in desc.items():
    se = {e["step"]: e for e in jl(RAW / r / "events.jsonl") if e["event"] == "step_end"}
    s1 = se.get(1, {}).get("global_step_time_s")
    pk = max((e.get("hbm_peak_GiB", 0) for e in jl(RAW / r / "events.jsonl")), default=0)
    out.append(f"| {r} | {d} | {s1:.0f} | {pk:.2f} | {se[0]['host_rss_GiB']:.1f} |" if s1 else
               f"| {r} | {d} | none (killed in step 1) | {pk:.2f} | {se[0]['host_rss_GiB']:.1f} |")
  return out


def write(block):
  p = ROOT / "docs" / "results.md"
  txt = p.read_text()
  new = "<!-- AUTO:post -->\n" + block + "\n<!-- /AUTO:post -->"
  if "<!-- AUTO:post -->" in txt:
    txt = re.sub(r"<!-- AUTO:post -->.*?<!-- /AUTO:post -->", lambda _: new, txt, flags=re.S)
  else:
    txt += "\n" + new + "\n"
  p.write_text(txt)


if __name__ == "__main__":
  a, _ = main_run(); c, _ = control(); e, _, _ = e5(); pr = probes()
  block = "\n".join(a + [""] + c + [""] + e + [""] + pr)
  print(block)
  if "--write" in sys.argv:
    write(block)
