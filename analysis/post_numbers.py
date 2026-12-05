"""Every number the post quotes, computed from committed files: the memory ladder (results/probe,
results/raw/e3ap_v2, e3a_v2), the LoRA movement (analysis/out/e3a_lora_delta_5_10.txt), the board
layouts (analysis/out/layouts.txt), the main run (E3a'), the bf16 control (E3a), E5, the rollout
probes and the failed runs. Each row names its source file. Prints markdown; `--write` replaces the
AUTO:post block in docs/results.md.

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
PROBE = ROOT / "results" / "probe"
OUT = ROOT / "analysis" / "out"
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
  temps = set()
  for name in ("e5_base", "e5_final"):
    cfg = json.loads((RAW / name / "config_event.txt").read_text().split(" ", 1)[1])
    temps.add(cfg["args"]["temperature"])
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
  out += ["", f"sampling temperature {', '.join(map(str, sorted(temps)))} (config_event.txt of both runs)",
          f"boards {len(common)} (seeds {min(common)}-{max(common)}): adapter better on {b}, worse on {wv}, "
          f"tied {len(common) - b - wv}"]
  return out, res, boards


def probes():
  out = ["### Rollout probes (2 steps each, E3a' config otherwise; results/raw/pq_*; not cited in the post)", "",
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


def probe_result(name):
  """The RESULT line of a results/probe log (one JSON object)."""
  for l in open(PROBE / name):
    if l.startswith("RESULT "):
      return json.loads(l.split(" ", 1)[1])
  raise ValueError(f"no RESULT line in {name}")


def probe_numbers():
  """The memory ladder of the post's first figure (also used by post_figs.py and cover.py)."""
  p1 = (PROBE / "p1_param_budget.txt").read_text()
  fp32 = float(re.search(r"recipe actor fp32 \(text only\): ([\d.]+) GiB", p1).group(1))
  fp32_adam = float(re.search(r"Adam m,v fp32: ([\d.]+) GiB", p1).group(1))
  runs = [json.loads(l.split(" ", 1)[1]) for f in ("p4_r16_c1024.log", "p4b_c2048.log", "p4b_c11776.log")
          for l in open(PROBE / f) if l.startswith(("RUN ", "RESULT "))]
  res = next(r for r in runs if "after_lora_opt_GiB" in r)
  naive_temps = {x["completion_len"]: float(re.search(r"\(([\d.]+)G\)", x["error"]).group(1)) for x in res["runs"]}
  split = {r["C"]: r for r in runs if r.get("variant") == "split"}
  split_run = {r["C"]: r for r in runs if r.get("variant") == "split_run"}
  ev = jl(RAW / "e3ap_v2" / "events.jsonl")
  peak = max(e["hbm_peak_GiB"] for e in ev if e["event"] == "step_end")
  first = next(e for e in ev if e["event"] == "actor_loaded")["hbm_GiB"]
  return dict(fp32=fp32, fp32_adam=fp32_adam, naive_in_use=res["after_lora_opt_GiB"],
              naive_temp=naive_temps[11776], naive_temps=naive_temps, lora_params=res["lora_params"],
              bf16_load=res["after_load_GiB"],
              split_args=split[11776]["argument_GiB"], split_temp=split[11776]["temp_GiB"],
              split_temp_2048=split[2048]["temp_GiB"],
              split_s={c: st.median(r["step_s"][1:]) for c, r in split_run.items()},
              peak=peak, weights=first)


def memory():
  m = probe_numbers()
  p1 = (PROBE / "p1_param_budget.txt").read_text()
  text_params = int(re.search(r"text-only params: ([\d,]+)", p1).group(1).replace(",", ""))
  hbm = int(re.search(r"bytes_limit (\d+)", (PROBE / "p0_env.txt").read_text()).group(1)) / 2**30
  host = re.search(r"Mem total (\d+) GiB", (PROBE / "p0_env.txt").read_text()).group(1)
  f32 = probe_result("p2_fp32.log"); b16 = probe_result("p2_bf16.log")
  ev = jl(RAW / "e3ap_v2" / "events.jsonl"); ev_c = jl(RAW / "e3a_v2" / "events.jsonl")
  ready = [e["hbm_GiB"] for e in ev if e["event"] == "rl_engine_ready"]
  ready_c = next(e["hbm_GiB"] for e in ev_c if e["event"] == "rl_engine_ready")
  pk0 = next(e["hbm_peak_GiB"] for e in ev if e["event"] == "step_end" and e["step"] == 0)
  pk0_c = next(e["hbm_peak_GiB"] for e in ev_c if e["event"] == "step_end" and e["step"] == 0)
  kv = re.search(r"--v2_device_size_gib ([\d.]+)", (RAW / "e3ap_v2" / "switch_flags_step5.txt").read_text()).group(1)
  nt = m["naive_temps"]; ss = m["split_s"]
  rows = [
    ("one v5e chip: HBM / host RAM", f"{hbm:.2f} GiB / {host} GiB", "results/probe/p0_env.txt"),
    ("Gemma 4 E2B text-only parameters", f"{text_params:,} ({text_params / 1e9:.2f}B)", "results/probe/p1_param_budget.txt"),
    ("recipe: fp32 weights / with Adam m, v", f"{m['fp32']:.2f} / {m['fp32_adam']:.2f} GiB (about {m['fp32_adam']:.0f})", "results/probe/p1_param_budget.txt"),
    ("fp32 weights, load attempt: HBM peak when it ran out", f"{f32['hbm_peak_GiB']:.2f} of {f32['hbm_limit_GiB']:.2f} GiB",
     "results/probe/p2_fp32.log"),
    ("bf16 weights (frozen base), loaded", f"{b16['param_GiB']:.2f} GiB; two copies {2 * b16['param_GiB']:.1f} GiB",
     "results/probe/p2_bf16.log"),
    ("LoRA r16 adapter: parameters / with optimizer state", f"{m['lora_params']:,} ({m['lora_params'] / 1e6:.1f}M) / "
     f"{m['naive_in_use'] - m['bf16_load']:.2f} GiB", "results/probe/p4_r16_c1024.log (after_load_GiB, after_lora_opt_GiB)"),
    ("usual nnx.jit LoRA step: in use + XLA temporaries", f"{m['naive_in_use']:.2f} + {m['naive_temp']:.2f} = "
     f"{m['naive_in_use'] + m['naive_temp']:.2f} GiB at 11,776 tokens (temporaries {min(nt.values()):.2f}-{max(nt.values()):.2f} "
     f"over {min(nt):,}-{max(nt):,} tokens)", "results/probe/p4_r16_c1024.log"),
    ("split step (frozen base as input): inputs + temporaries", f"{m['split_args']:.2f} + {m['split_temp_2048']:.2f} at 2,048 tokens, "
     f"+ {m['split_temp']:.2f} at 11,776 = {m['split_args'] + m['split_temp']:.2f} GiB",
     "results/probe/p4b_c2048.log, p4b_c11776.log"),
    ("split step: seconds per sequence (median of warm calls)", f"{ss[2048]:.2f} s at 2,048, {ss[11776]:.2f} s at 11,776",
     "results/probe/p4b_c2048.log, p4b_c11776.log (split_run)"),
    ("main run: weights loaded / engine ready with its KV pool", f"{m['weights']:.2f} / {ready[0]:.2f} GiB ({kv} GiB KV pool; engine ready at "
     f"{', '.join(f'{x:.2f}' for x in sorted(set(ready)))} GiB over all {len(ready)} process starts)",
     "results/raw/e3ap_v2/events.jsonl (actor_loaded, rl_engine_ready), switch_flags_step5.txt"),
    ("main run: HBM peak over 100 steps", f"{m['peak']:.2f} GiB", "results/raw/e3ap_v2/events.jsonl (step_end)"),
    ("fp32 adapter master: extra HBM against the bf16 control", f"+{pk0 - pk0_c:.2f} GiB step-0 peak ({pk0:.2f} vs {pk0_c:.2f}); "
     f"+{ready[0] - ready_c:.2f} GiB at engine ready", "results/raw/e3ap_v2, e3a_v2 events.jsonl"),
  ]
  out = ["### Memory: from the recipe to one chip (the post's memory figure)", "",
         "| what | value | source |", "|---|---|---|"]
  out += [f"| {a} | {b} | {c} |" for a, b, c in rows]
  return out


def lora_delta():
  txt = (OUT / "e3a_lora_delta_5_10.txt").read_text()
  g = lambda pat: float(re.search(pat, txt).group(1))
  a = g(r"step 5: .*\|\|A\|\| ([\d.e+-]+)"); b5 = g(r"step 5: \|\|B\|\| ([\d.e+-]+)"); b10 = g(r"step 10: \|\|B\|\| ([\d.e+-]+)")
  da = g(r"\|\|A_10 - A_5\|\| ([\d.e+-]+)"); db = g(r"\|\|B_10 - B_5\|\| ([\d.e+-]+)")
  sp = 2.0 ** (math.floor(math.log2(1e-2)) - 7)  # bf16 keeps 8 significant bits
  return ["### E3a (bf16 LoRA, lr 3e-6): how far the adapter moved between checkpoints 5 and 10", "",
          "| what | value | source |", "|---|---|---|",
          f"| global norm of LoRA A at step 5 | {a:.1f} | analysis/out/e3a_lora_delta_5_10.txt |",
          f"| change of A, step 5 to 10 | {da:.4f} | analysis/out/e3a_lora_delta_5_10.txt |",
          f"| change of B, step 5 to 10 (B starts at zero) | {db:.3f} (norm of B {b5:.3f} -> {b10:.3f}) | analysis/out/e3a_lora_delta_5_10.txt |",
          f"| bf16 spacing next to 1e-2 | {sp:.1e} (about {sp:.0e}) | arithmetic (8 significant bits) |".replace("e-05", "e-5"),
          "",
          "The file is the output of `python analysis/lora_delta.py <E3a checkpoint dir> 5 10`. The E3a checkpoints",
          "stayed on the author's machine and are not in the repo, so this row cannot be recomputed from a clone.",
          "The post's \"entries of A around 1e-2\" is an order-of-magnitude estimate (archive/research-post/journal.md, 2026-12-04)."]


def layouts():
  txt = (OUT / "layouts.txt").read_text()
  g = lambda pat: int(re.search(pat, txt).group(1))
  made, ntrain, cov = g(r"generator makes: (\d+)"), g(r"among the (\d+) training"), g(r"training boards: (\d+)")
  held, hdist, hboth = g(r"held-out boards: (\d+)"), g(r"distinct layouts (\d+)"), g(r"also in training: (\d+)")
  return ["### Board layouts (analysis/out/layouts.txt, from analysis/layouts.py)", "",
          f"layouts the board generator makes: {made}; training boards: {ntrain}, covering {cov} layouts; "
          f"held-out boards: {held}, {hdist} distinct layouts, {hboth} of them also in training"]


def learning_detail(rows):
  dec = lambda key, a: mean(r[key] for r in rows if a <= r["step"] < a + 10)
  w0, w3, w9 = 100 * dec("win", 0), 100 * dec("win", 30), 100 * dec("win", 90)
  i0, i1 = dec("invalid", 0), dec("invalid", 10)
  cfg = next(e for e in jl(RAW / "e3ap_v2" / "events.jsonl") if e["event"] == "config")
  a = cfg.get("args", cfg)
  return [f"learning rate: {a['learning_rate']:g}, {a['lr_decay']} decay from step {a['lr_decay_start']} to "
          f"{a['lr_end']:g} (results/raw/e3ap_v2/events.jsonl, config)",
          f"share of the steps 0-9 -> 90-99 gain reached by steps 30-39: {100 * (w3 - w0) / (w9 - w0):.0f}%; "
          f"invalid strikes per game, steps 0-9 -> 10-19: {i0:.2f} -> {i1:.2f} ({100 * (i1 - i0) / i0:+.0f}%); "
          f"game length, steps 0-9 -> 90-99: {dec('length', 0):.2f} -> {dec('length', 90):.2f}"]


def failures():
  cause = {
    "pq_r1": ("killed by the host-RAM guard in step 1, at the xprof trace stop (host RAM ran out); step 0 is kept",
              "archive/research-post/journal.md, b1 probes"),
    "pq_r4": ("Colab runtime lost during step 0 (a Colab-side reclaim, not memory); no step finished",
              "docs/inventory.md, archive/research-post/journal.md"),
    "e1e_naive_latest_try2_host_oom": ("vLLM time-sharing attempt: host RAM ran out at the first switch to training "
                                       "(vLLM weights parked on host next to the base); guard killed the trainer; "
                                       "the vLLM path was dropped", "hostguard.log in the run dir, archive/research-post/journal.md"),
    "spd_v2_c64_b8192": ("out of HBM in step 0: an 8,192-token prefill budget does not fit beside the 5 GiB KV pool "
                         "and the shared weights; 4,096 is the largest that fits", "error.txt in the run dir"),
  }
  out = ["### Failed and dead-end runs (kept in results/raw)", "",
         "| run | last step reached | crash text | cause | source |", "|---|---:|---|---|---|"]
  for run, (why, src) in cause.items():
    ev = jl(RAW / run / "events.jsonl")
    done = [e["step"] for e in ev if e["event"] == "step_end"]
    crash = next((e["error"] for e in ev if e["event"] == "crash"), "")
    m = re.search(r"\(([\d.]+G)\) exceeds available HBM \(([\d.]+G)\)", crash)
    crash = f"HLO temporaries {m.group(1)} > {m.group(2)}" if m else ("none" if not crash else crash.split(":")[0])
    out.append(f"| {run} | {'step %d done' % max(done) if done else 'none done'} | {crash} | {why} | "
               f"results/raw/{run}/events.jsonl; {src} |")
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
  a, rows = main_run(); c, _ = control(); e, _, _ = e5(); pr = probes()
  parts = [memory(), lora_delta(), a + learning_detail(rows), c, layouts(), e, pr, failures()]
  block = "\n\n".join("\n".join(p) for p in parts)
  print(block)
  if "--write" in sys.argv:
    write(block)
