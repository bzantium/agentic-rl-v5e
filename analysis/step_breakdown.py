"""Where a warm agentic RL step goes on one v5e chip, from a run's local logs only.

Reads RUN_DIR/{events,gen_calls,kv_stats,games}.jsonl, stdout.log ([step N] compl_len) and the
tensorboard event file (generation/completions lengths, env latency; parsed without TF). Prints:
  A. per step: rollout / train split, generated tokens, tok/s, prefill and prefix-hit tokens
  B. decode against the HBM bound: weight bytes per decode iteration (from a safetensors header
     when --safetensors is given, else the Gemma 4 E2B sizes below), KV bytes at the observed
     contexts, and the decode iteration time estimated from kv_stats (scheduled requests per
     10 s window / running requests = engine calls; one call = num_scheduler_steps iterations)
  C. the straggler tail (< 8 calls in flight, and after the last game of the step started)
  D. host / env gaps: per-game gap between one turn's end and the next turn's start (calls are
     linked into games greedily: a non-first call continues the game whose last call ended
     most recently before it started), and seconds with no call in flight
  E. train: measured phase vs the standalone p4b step time at padded and at actual lengths, and
     first-fit-decreasing packing into padded-length bins
usage: python3 analysis/step_breakdown.py RUN_DIR [--safetensors PATH] [--p4b DIR]
"""
import bisect
import collections
import glob
import math
import json
import os
import re
import statistics as st
import struct
import sys

HBM_BW = 819e9
PEAK_FLOPS = 197e12
SCHED_STEPS = 8
PROMPT = 512
MAX_RESP = 11776
PAGES, PAGE_TOK = 18204, 16
# Gemma 4 E2B text config: 35 layers, 15 own KV (3 global, 12 sliding) and 20 reuse a lender's
# cache, but every layer runs attention over its cache, so each forward reads KV in 7 global
# layers (1 KV head x 512) and 28 sliding layers (1 KV head x 256, window 512). bf16 K and V.
# (Was 3 and 12: counted only the layers that own KV; see analysis/decode_overhead.md section 3.)
KV_GLOBAL_B = 7 * 2 * 512 * 2      # bytes per token, read over the whole context
KV_SLIDING_B = 28 * 2 * 256 * 2    # bytes per token, read over the last 512 tokens
SLIDING = 512
# bytes, from model.safetensors of google/gemma-4-E2B-it (used when --safetensors is not given)
DEFAULT_W = {"layers": 3.764e9, "embed_tokens": 0.805e9, "per_layer_model_projection": 0.028e9,
             "embed_tokens_per_layer": 4.698e9, "audio+vision": 0.95e9}


def weight_bytes(path):
  if not path:
    return DEFAULT_W
  f = open(path, "rb")
  n = struct.unpack("<Q", f.read(8))[0]
  h = json.loads(f.read(n)); h.pop("__metadata__", None)
  w = collections.Counter()
  for k, v in h.items():
    b = v["data_offsets"][1] - v["data_offsets"][0]
    if "audio" in k or "vision" in k:
      w["audio+vision"] += b
    elif "embed_tokens_per_layer" in k:
      w["embed_tokens_per_layer"] += b
    elif "embed_tokens" in k:
      w["embed_tokens"] += b
    elif ".layers." in k:
      w["layers"] += b
    else:
      w["per_layer_model_projection"] += b  # projections and final norms
  return dict(w)


def tb_scalars(run_dir):
  """Minimal TF event reader: {tag: [(step, value)]} for scalar and 0-d tensor summaries."""
  out = collections.defaultdict(list)

  def varint(b, i):
    r = s = 0
    while True:
      c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
      if c < 0x80:
        return r, i

  def fields(b):
    i = 0
    while i < len(b):
      key, i = varint(b, i); fn, wt = key >> 3, key & 7
      if wt == 0:
        v, i = varint(b, i)
      elif wt == 1:
        v = b[i:i + 8]; i += 8
      elif wt == 5:
        v = b[i:i + 4]; i += 4
      elif wt == 2:
        ln, i = varint(b, i); v = b[i:i + ln]; i += ln
      else:
        return
      yield fn, wt, v

  for path in glob.glob(f"{run_dir}/tensorboard/**/events.out.tfevents.*", recursive=True):
    data = open(path, "rb").read(); i = 0
    while i + 12 <= len(data):
      ln = struct.unpack("<Q", data[i:i + 8])[0]; rec = data[i + 12:i + 12 + ln]; i += 16 + ln
      step = 0; summ = None
      for fn, wt, v in fields(rec):
        if fn == 2 and wt == 0:
          step = v
        elif fn == 5 and wt == 2:
          summ = v
      if summ is None:
        continue
      for fn, wt, val in fields(summ):
        if fn != 1:
          continue
        tag = None; x = None
        for f2, w2, v2 in fields(val):
          if f2 == 1:
            tag = v2.decode("utf-8", "replace")
          elif f2 == 2 and w2 == 5:
            x = struct.unpack("<f", v2)[0]
          elif f2 == 8 and w2 == 2:
            dtype = 0
            for f3, w3, v3 in fields(v2):
              if f3 == 1:
                dtype = v3
              elif f3 == 4 and len(v3) in (4, 8):
                x = struct.unpack("<f" if len(v3) == 4 else "<d", v3)[0]
              elif f3 == 5:
                x = struct.unpack("<f", v3[:4])[0]
              elif f3 == 6:
                x = struct.unpack("<d", v3[:8])[0]
        if tag is not None and x is not None:
          out[tag.lstrip("/")].append((step, x))
  return out


def p4b_curve(p4b_dir):
  pts = []
  for p in glob.glob(f"{p4b_dir}/*.log"):
    for l in open(p):
      if l.startswith("RUN "):
        r = json.loads(l[4:]); pts.append((r["C"], st.median(r["step_s"][1:])))
  pts.sort()
  if not pts:
    pts = [(2048, 0.295), (6144, 0.926), (12032, 1.998)]

  def t(c):  # piecewise linear in C, linear extrapolation at both ends
    k = max(1, min(len(pts) - 1, bisect.bisect_left([p[0] for p in pts], c)))
    (c0, t0), (c1, t1) = pts[k - 1], pts[k]
    return max(0.02, t0 + (t1 - t0) * (c - c0) / (c1 - c0))
  return pts, t


def level_timeline(cs, lo, hi):
  """Seconds at each calls-in-flight level within [lo, hi]."""
  ev = sorted([(c["t0"], 1) for c in cs] + [(c["t1"], -1) for c in cs])
  out, level, last = collections.Counter(), 0, lo
  for t, d in ev:
    tc = min(max(t, lo), hi)
    out[level] += tc - last; last = tc; level += d
  out[level] += hi - last
  return out


def steps_of(run_dir):
  """Warm steps (1..N): rollout = previous step_end -> first update_actor:begin, train = the rest."""
  ev = [json.loads(l) for l in open(f"{run_dir}/events.jsonl")]
  calls = [json.loads(l) for l in open(f"{run_dir}/gen_calls.jsonl")]
  kv = [json.loads(l) for l in open(f"{run_dir}/kv_stats.jsonl")]
  ends = [e["s"] for e in ev if e["event"] == "step_end"]
  ua = {}
  for e in ev:
    if e["event"] == "update_actor:begin":
      ua.setdefault(sum(1 for t in ends if t <= e["s"]), e["s"])
  rows = []
  for k in range(1, len(ends)):
    r0, r1, e1 = ends[k - 1], ua.get(k), ends[k]
    if r1 is None:
      continue
    cs = [c for c in calls if r0 <= c["t0"] < r1]
    if not cs:
      continue
    kvw = [r for r in kv if r0 < r["t"] <= r1 + 10]
    t0 = min(c["t0"] for c in cs); t1 = max(c["t1"] for c in cs)
    rows.append(dict(k=k, step=e1 - r0, roll=r1 - r0, train=e1 - r1, gen_wall=t1 - t0, calls=len(cs),
                     tok=sum(c["gen_tokens"] for c in cs), pre=sum(r["prefill_tokens"] for r in kvw),
                     hit=sum(r["prefix_hit_tokens"] for r in kvw), pmt=sum(r["preemptions"] for r in kvw),
                     cs=cs, lo=t0, hi=t1, r0=r0, r1=r1))
  return rows


def windows(rows, kv):
  out = []
  for r in rows:
    prev = r["lo"]
    for x in kv:
      if not (r["lo"] < x["t"] <= r["hi"]):
        continue
      a, b = prev, x["t"]; prev = b
      if b - a < 5:
        continue
      area = gen = 0.0
      for c in r["cs"]:
        ov = max(0.0, min(c["t1"], b) - max(c["t0"], a))
        if ov > 0:
          area += ov; gen += c["gen_tokens"] * ov / max(1e-9, c["t1"] - c["t0"])
      if area <= 0 or gen <= 0:
        continue
      inflight = area / (b - a)
      live = max(x.get("device_pages_live") or [0]) * PAGE_TOK  # global pool: whole contexts
      if live <= 0:
        continue
      kvb = live * KV_GLOBAL_B + inflight * SLIDING * KV_SLIDING_B
      out.append(dict(inflight=inflight, gen_s=gen / (b - a), it_ms=inflight / (gen / (b - a)) * 1e3,
                      kv_gb=kvb / 1e9, ctx=live / inflight, pre=x["prefill_tokens"]))
  return out


EXTRA = []


def main(run_dir, st_path=None, p4b_dir=None):
  ev = [json.loads(l) for l in open(f"{run_dir}/events.jsonl")]
  kv = [json.loads(l) for l in open(f"{run_dir}/kv_stats.jsonl")]
  games_log = [json.loads(l) for l in open(f"{run_dir}/games.jsonl")]
  tb = tb_scalars(run_dir)
  tbv = lambda tag, k: dict(tb.get(tag, [])).get(k)
  ua_dur = [e["dur_s"] for e in ev if e["event"] == "update_actor:end"]
  W = weight_bytes(st_path)
  pts, t_train = p4b_curve(p4b_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results/raw/p4b_split_run"))
  rows = steps_of(run_dir)

  print("== A. per step (warm steps 1..N; step 0 includes compiles)")
  for r in rows:
    print(f"step {r['k']}: {r['step']:4.0f} s = rollout {r['roll']:4.0f} + train {r['train']:4.0f}; {r['calls']} turns,"
          f" {r['tok']} gen tok ({r['tok'] / r['gen_wall']:.0f} tok/s), prefill {r['pre']}, prefix hit {r['hit']},"
          f" preempt {r['pmt']}; completion raw/assistant mean {tbv('generation/train/completions/mean_raw_length', r['k']) or 0:.0f}"
          f"/{tbv('generation/train/completions/mean_length', r['k']) or 0:.0f}")
  m = lambda key: st.mean(r[key] for r in rows)
  print(f"mean warm: step {m('step'):.0f} s, rollout {m('roll'):.0f}, train {m('train'):.0f}; per step {m('tok'):.0f} gen tok,"
        f" {m('calls'):.0f} turns ({m('tok') / m('calls'):.0f} gen + {m('pre') / m('calls'):.0f} prefilled tok/turn);"
        f" {sum(g['game_length'] == 23 for g in games_log)}/{len(games_log)} games hit the 23-turn cap")

  print("\n== B. decode vs the HBM bound")
  w_dec = W["layers"] + W["embed_tokens"] + W["per_layer_model_projection"]
  print(f"weights: decoder layers {W['layers'] / 1e9:.2f} GB, embed = tied LM head {W['embed_tokens'] / 1e9:.2f}, PLE table"
        f" {W['embed_tokens_per_layer'] / 1e9:.2f} (row gather), audio+vision {W['audio+vision'] / 1e9:.2f} (unused)")
  flop_tok = w_dec  # 2 FLOPs per bf16 weight (2 bytes) per token
  print(f"read per forward: {w_dec / 1e9:.2f} GB -> {w_dec / HBM_BW * 1e3:.2f} ms floor; matmul {flop_tok / 1e9:.1f} GFLOP/token"
        f" -> prefill {m('pre'):.0f} tok/step = {m('pre') * flop_tok / PEAK_FLOPS:.1f} s at peak")
  win = windows(rows, kv)

  def summ(sel, label):
    if not sel:
      return
    a = lambda k: st.mean(w[k] for w in sel)
    it_ms = a("inflight") / a("gen_s") * 1e3  # ratio of means (per-window ratios are noisy)
    kv_ms = a("kv_gb") * 1e9 / HBM_BW * 1e3; floor = w_dec / HBM_BW * 1e3 + kv_ms
    print(f"{label} ({len(sel)} windows): {a('inflight'):.1f} in flight, ctx {a('ctx'):.0f} tok/request, {a('gen_s'):.0f} tok/s"
          f" -> {it_ms:.1f} ms/forward; HBM floor {floor:.1f} ms (weights {w_dec / HBM_BW * 1e3:.1f} + KV {kv_ms:.1f})"
          f" = {floor / it_ms * 100:.0f}% of bandwidth, floor rate {a('inflight') / floor * 1e3:.0f} tok/s;"
          f" prefill {a('pre') / 10:.0f} tok/s")
  summ([w for w in win if w["inflight"] >= 30], "steady >= 30")
  for lo, hi in [(24, 30), (16, 24), (8, 16), (1, 8)]:
    summ([w for w in win if lo <= w["inflight"] < hi], f"  {lo}-{hi - 1}")
  for extra in EXTRA:
    erows = steps_of(extra)
    ekv = [json.loads(l) for l in open(f"{extra}/kv_stats.jsonl")]
    ew = windows(erows, ekv)
    for lo, hi in [(56, 65), (40, 56), (24, 40)]:
      summ([w for w in ew if lo <= w["inflight"] < hi], f"    {os.path.basename(extra.rstrip('/'))} {lo}-{hi - 1}")

  print("\n== C. straggler tail")
  T = collections.Counter()
  for r in rows:
    cs, lo, hi = r["cs"], r["lo"], r["hi"]
    ev2 = sorted([(c["t0"], 1) for c in cs] + [(c["t1"], -1) for c in cs]); lvl = 0; tl = []
    for t, d in ev2:
      lvl += d; tl.append((t, lvl))
    share = lambda a: sum(c["gen_tokens"] * max(0.0, min(c["t1"], hi) - max(c["t0"], a)) / max(1e-9, c["t1"] - c["t0"]) for c in cs)
    tail8 = max((t for t, l in tl if l >= 8), default=lo)
    last_start = max(c["t0"] for c in cs if c["prompt_chars"] is not None)
    lt = level_timeline(cs, last_start, hi)
    mean_after = sum(l * s for l, s in lt.items()) / max(1e-9, hi - last_start)
    T["t8"] += hi - tail8; T["k8"] += share(tail8); T["ls"] += last_start - lo; T["after"] += hi - last_start
    T["kafter"] += share(last_start); T["mafter"] += mean_after; T["wall"] += r["gen_wall"]; T["tok"] += r["tok"]
    print(f"step {r['k']}: < 8 calls in flight {hi - tail8:3.0f} s, {share(tail8):5.0f} tok; last game starts at"
          f" {last_start - lo:3.0f} s, then {hi - last_start:3.0f} s at {mean_after:4.1f} mean in flight, {share(last_start):6.0f} tok")
  n = len(rows)
  print(f"mean: < 8 in flight {T['t8'] / n:.0f} s/step = {T['t8'] / T['wall'] * 100:.0f}% of rollout, {T['k8'] / T['tok'] * 100:.1f}% of tokens;"
        f" last game starts at {T['ls'] / n:.0f} s, after it {T['after'] / n:.0f} s at {T['mafter'] / n:.1f} in flight"
        f" ({T['kafter'] / T['tok'] * 100:.0f}% of tokens)")
  ct = sorted(c["t1"] - c["t0"] for r in rows for c in r["cs"])
  gt = [c["gen_tokens"] for r in rows for c in r["cs"]]
  print(f"turns: {len(gt)}, gen tok/turn mean {st.mean(gt):.0f} p50 {sorted(gt)[len(gt) // 2]} max {max(gt)},"
        f" {sum(x >= 1024 for x in gt) / len(gt) * 100:.1f}% >= 1,024, {sum(x >= 2048 for x in gt)} at the 2,048 cap;"
        f" turn wall p50 {ct[len(ct) // 2]:.1f} s p99 {ct[int(len(ct) * .99)]:.1f} s")
  per_game_tok = m("tok") / 64; sw = [w for w in win if w["inflight"] >= 30]
  it = st.mean(w["inflight"] for w in sw) / st.mean(w["gen_s"] for w in sw) * 1e3
  print(f"one game: {per_game_tok:.0f} gen tok over {m('calls') / 64:.1f} turns x {it:.1f} ms/forward ="
        f" {per_game_tok * it / 1e3:.0f} s of sequential decode; max assistant tokens/game"
        f" {st.mean(tbv('generation/train/completions/max_length', r['k']) or 0 for r in rows):.0f}"
        f" -> {st.mean(tbv('generation/train/completions/max_length', r['k']) or 0 for r in rows) * it / 1e3:.0f} s")

  print("\n== D. host / env idle")
  ends_all = sorted(c["t1"] for r in rows for c in r["cs"])
  gaps = []
  for r in rows:
    for c in r["cs"]:
      if c["prompt_chars"] is None:
        i = bisect.bisect_right(ends_all, c["t0"]) - 1
        if i >= 0:
          gaps.append(c["t0"] - ends_all[i])
  gaps.sort()
  print(f"next turn start - latest earlier turn end (a lower bound on each turn's host gap): p50"
        f" {gaps[len(gaps) // 2] * 1e3:.0f} ms, p90 {gaps[int(len(gaps) * .9)] * 1e3:.0f} ms, max {gaps[-1] * 1e3:.0f} ms")
  for tag in ("trajectory/train/env_time/step_latency/mean", "trajectory/train/env_time/step_latency/max"):
    v = [x for s, x in tb.get(tag, []) if s >= 1]
    if v:
      print(f"tensorboard {tag}: {st.mean(v) * 1e3:.1f} ms (mean over steps), worst {max(v):.2f} s")
  idle = [level_timeline(r["cs"], r["lo"], r["hi"])[0] for r in rows]
  first32 = []
  for r in rows:
    ls = max(c["t0"] for c in r["cs"] if c["prompt_chars"] is not None)
    lt = level_timeline(r["cs"], r["lo"] + 5, ls)
    first32.append(sum(l * s for l, s in lt.items()) / max(1e-9, ls - r["lo"] - 5))
  print(f"no call in flight inside a rollout: {st.mean(idle):.2f} s/step; step_end -> first call"
        f" {st.mean(r['lo'] - r['r0'] for r in rows):.2f} s; last call -> update_actor {st.mean(r['r1'] - r['hi'] for r in rows):.2f} s;"
        f" calls in flight while all 32 slots have games: {st.mean(first32):.2f} of 32")

  print("\n== E. train phase")
  pad_len = PROMPT + MAX_RESP
  t_pad = t_train(pad_len - PROMPT)
  print(f"p4b standalone (C, s): {pts}; padded {pad_len} tok: {t_pad:.3f} s x 64 = {64 * t_pad:.0f} s")
  print(f"measured: update_actor (8 one-sequence micro-steps) {st.mean(ua_dur[1:]):.2f} s = {st.mean(ua_dur[1:]) / 8:.3f} s per"
        f" sequence regardless of length; train phase {m('train'):.0f} s/step")
  acc = collections.defaultdict(list)
  for r in rows:
    raw = tbv("generation/train/completions/mean_raw_length", r["k"])
    if raw is None:
      continue
    mn = tbv("generation/train/completions/min_raw_length", r["k"]); mx = tbv("generation/train/completions/max_raw_length", r["k"])
    acc["raw"].append(raw); acc["fill"].append((PROMPT + raw) / pad_len)
    acc["nopad"].append(64 * t_train(raw)); acc["bins"].append(math.ceil(64 * (PROMPT + raw) / pad_len))
    acc["b2k"].append(64 * t_train(min(MAX_RESP, raw + 1024)))  # 2,048-token buckets waste ~1,024 on average
    acc["mn"].append(mn); acc["mx"].append(mx)
  if acc:
    a = lambda k: st.mean(acc[k])
    print(f"train sequence = 512 + raw completion (assistant + env tokens): raw mean {a('raw'):.0f}, min {a('mn'):.0f}, max {a('mx'):.0f}"
          f" -> {a('fill') * 100:.0f}% real tokens, {100 - a('fill') * 100:.0f}% padding")
    print(f"exact per-length (1 sequence per micro-step): 64 x t(mean) = {a('nopad'):.0f} s (convex t: true sum slightly above);"
          f" 2,048-token buckets ~{a('b2k'):.0f} s; packing into {pad_len}-token rows >= {a('bins'):.1f} rows = {a('bins') * t_pad:.0f} s")
    fl = 3 * flop_tok * pad_len
    print(f"train FLOPs (fwd + dX-only bwd + remat fwd ~ 3 fwd): {fl / 1e12:.0f} TFLOP per padded sequence -> {fl / PEAK_FLOPS:.2f} s"
          f" at peak vs {t_pad:.2f} s ({fl / PEAK_FLOPS / t_pad * 100:.0f}% MFU); remat ~1/3 of it: {64 * t_pad / 3:.0f} s padded,"
          f" {a('nopad') / 3:.0f} s per-length")
  hb = [(e["event"], e["hbm_GiB"]) for e in ev if e["event"] in ("generate:begin", "update_actor:begin", "update_actor:end")]
  print("HBM in use: " + ", ".join(f"{k} {st.mean(v for kk, v in hb if kk == k):.2f} GiB" for k in ("generate:begin", "update_actor:begin", "update_actor:end")))


if __name__ == "__main__":
  a = sys.argv[1:]
  opt = lambda f: a[a.index(f) + 1] if f in a else None
  if "--extra" in a:
    EXTRA.extend(opt("--extra").split(","))
  main(a[0], opt("--safetensors"), opt("--p4b"))
