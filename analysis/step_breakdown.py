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
# Gemma 4 E2B text config: 35 layers, 20 KV-shared, so 15 layers own KV: 3 global (1 KV head x 512)
# and 12 sliding (1 KV head x 256, window 512). bf16 K and V.
KV_GLOBAL_B = 3 * 2 * 512 * 2      # bytes per token, read over the whole context
KV_SLIDING_B = 12 * 2 * 256 * 2    # bytes per token, read over the last 512 tokens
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


def link_games(calls):
  """Greedy chains: first calls carry prompt_chars; others continue the most recently ended game."""
  calls = sorted(calls, key=lambda c: c["t0"])
  games, open_ends = [], []  # open_ends: list of (t1, game index), games not yet extended
  for c in calls:
    if c["prompt_chars"] is not None:
      games.append([c]); open_ends.append((c["t1"], len(games) - 1)); continue
    cands = [(t1, g) for t1, g in open_ends if t1 <= c["t0"] + 1e-3]
    if not cands:
      cands = open_ends
    if not cands:
      continue
    t1, g = max(cands)
    open_ends.remove((t1, g)); games[g].append(c); open_ends.append((c["t1"], g))
  return games


def level_timeline(cs, lo, hi):
  ev = sorted([(c["t0"], 1) for c in cs] + [(c["t1"], -1) for c in cs])
  out, level, last = collections.Counter(), 0, lo
  for t, d in ev:
    t = min(max(t, lo), hi)
    out[level] += t - last; last = t; level += d
  out[level] += hi - last
  return out


def main(run_dir, st_path=None, p4b_dir=None):
  ev = [json.loads(l) for l in open(f"{run_dir}/events.jsonl")]
  calls = [json.loads(l) for l in open(f"{run_dir}/gen_calls.jsonl")]
  kv = [json.loads(l) for l in open(f"{run_dir}/kv_stats.jsonl")]
  games_log = [json.loads(l) for l in open(f"{run_dir}/games.jsonl")]
  tb = tb_scalars(run_dir)
  compl = {}
  if os.path.exists(f"{run_dir}/stdout.log"):
    for l in open(f"{run_dir}/stdout.log", errors="replace"):
      m = re.search(r"\[step (\d+)\] .*compl_len=([\d.]+)", l)
      if m:
        compl[int(m.group(1))] = float(m.group(2))
  ends = [e["s"] for e in ev if e["event"] == "step_end"]
  ua = {}
  for e in ev:
    if e["event"] == "update_actor:begin":
      ua.setdefault(sum(1 for t in ends if t <= e["s"]), e["s"])
  ua_dur = [e["dur_s"] for e in ev if e["event"] == "update_actor:end"]
  W = weight_bytes(st_path)
  pts, t_train = p4b_curve(p4b_dir or os.path.join(os.path.dirname(__file__), "..", "results/raw/p4b_split_run"))

  print("== A. per step (warm steps are 1..N; step 0 includes compiles)")
  rows = []
  for k in range(1, len(ends)):
    r0, r1, e1 = ends[k - 1], ua.get(k), ends[k]
    if r1 is None:
      continue
    cs = [c for c in calls if r0 <= c["t0"] < r1]
    tok = sum(c["gen_tokens"] for c in cs)
    kvw = [r for r in kv if r0 < r["t"] <= r1 + 10]
    pre = sum(r["prefill_tokens"] for r in kvw); hit = sum(r["prefix_hit_tokens"] for r in kvw)
    pmt = sum(r["preemptions"] for r in kvw)
    t0 = min(c["t0"] for c in cs); t1 = max(c["t1"] for c in cs)
    rows.append(dict(k=k, step=e1 - r0, roll=r1 - r0, train=e1 - r1, gen_wall=t1 - t0, calls=len(cs),
                     tok=tok, pre=pre, hit=hit, pmt=pmt, cs=cs, lo=t0, hi=t1))
    print(f"step {k}: {e1 - r0:5.0f} s = rollout {r1 - r0:4.0f} (calls span {t1 - t0:4.0f}) + train {e1 - r1:4.0f};"
          f" {len(cs)} turns, {tok} gen tok ({tok / (t1 - t0):.0f} tok/s), prefill {pre}, prefix hit {hit},"
          f" preempt {pmt}, compl_len {compl.get(k, float('nan')):.0f}")
  m = lambda key: st.mean(r[key] for r in rows)
  print(f"mean warm: step {m('step'):.0f} s, rollout {m('roll'):.0f}, train {m('train'):.0f}, gen tok {m('tok'):.0f},"
        f" turns {m('calls'):.0f} ({m('tok') / m('calls'):.0f} gen tok/turn), prefill {m('pre'):.0f} tok/step")

  # ---- games
  allg = []
  for r in rows:
    gs = link_games(r["cs"]); r["games"] = gs; allg += gs
  glen = collections.Counter(len(g) for g in allg)
  print(f"linked {len(allg)} games over {len(rows)} steps; turns per game (linked): "
        f"{sorted(glen.items(), key=lambda x: -x[1])[:5]}; games.jsonl: "
        f"{sum(g['game_length'] == 23 for g in games_log)}/{len(games_log)} hit the 23-turn cap")
  tool_tok_per_turn = []
  for r in rows:
    if r["k"] in compl:
      tool_tok_per_turn.append((compl[r["k"]] * 64 - r["tok"]) / r["calls"])
  ttt = max(0.0, st.mean(tool_tok_per_turn)) if tool_tok_per_turn else 0.0
  print(f"completion tokens not generated (tool responses etc.): {ttt:.0f} per turn "
        f"(compl_len x 64 - generated, / turns)")

  print("\n== B. decode vs the HBM bound")
  w_dec = W["layers"] + W["embed_tokens"] + W["per_layer_model_projection"]
  print(f"weights: decoder layers {W['layers'] / 1e9:.2f} GB, embed/LM head {W['embed_tokens'] / 1e9:.2f}, "
        f"PLE table {W['embed_tokens_per_layer'] / 1e9:.2f} (row gather only), audio+vision {W['audio+vision'] / 1e9:.2f} (unused)")
  print(f"read per decode iteration: {w_dec / 1e9:.2f} GB -> {w_dec / HBM_BW * 1e3:.2f} ms floor")
  flop_tok = 2 * (W["layers"] + W["embed_tokens"] + W["per_layer_model_projection"]) / 2
  print(f"matmul FLOPs/token ~{flop_tok / 1e9:.1f} G -> {flop_tok / PEAK_FLOPS * 1e6:.0f} us/token compute floor "
        f"(prefill of {m('pre'):.0f} tok/step ~{m('pre') * flop_tok / PEAK_FLOPS:.1f} s at peak)")
  # per kv window: running requests, context, iterations
  win = []
  for r in rows:
    gs = r["games"]
    # cumulative context per game at each call start
    ctx_at = []
    for g in gs:
      c_tok = PROMPT
      for c in g:
        ctx_at.append((c["t0"], c["t1"], c_tok, c["gen_tokens"]))
        c_tok += c["gen_tokens"] + ttt
    kvw = [x for x in kv if r["lo"] < x["t"] <= r["hi"]]
    prev = r["lo"]
    for x in kvw:
      a, b = prev, x["t"]; prev = b
      if b - a < 5:
        continue
      run = []  # time-weighted running requests and their mid-window context
      area = 0.0; kvb = 0.0; gen = 0.0
      for (c0, c1, ctx, gt) in ctx_at:
        ov = max(0.0, min(c1, b) - max(c0, a))
        if ov <= 0:
          continue
        frac = ov / max(1e-9, c1 - c0)
        mid = ctx + gt * ((max(c0, a) + min(c1, b)) / 2 - c0) / max(1e-9, c1 - c0)
        area += ov; gen += gt * frac
        kvb += ov * (mid * KV_GLOBAL_B + min(mid, SLIDING) * KV_SLIDING_B)
      if area <= 0:
        continue
      inflight = area / (b - a)
      sched = x["scheduled_requests"]
      if sched <= 0:
        continue
      n_calls = sched / max(1.0, inflight)
      it_ms = (b - a) / (n_calls * SCHED_STEPS) * 1e3
      kv_per_it = kvb / area * inflight
      win.append(dict(inflight=inflight, gen_s=gen / (b - a), it_ms=it_ms, kv_gb=kv_per_it / 1e9,
                      ctx=(kvb / area - SLIDING * KV_SLIDING_B) / KV_GLOBAL_B, pre=x["prefill_tokens"],
                      tok_per_sched=gen / sched))
  def summ(sel, label):
    if not sel:
      print(f"{label}: no windows"); return
    a = lambda k: st.mean(w[k] for w in sel)
    bound_ms = (w_dec + a("kv_gb") * 1e9) / HBM_BW * 1e3
    print(f"{label} ({len(sel)} x 10 s windows): {a('inflight'):.1f} calls in flight, mean ctx {a('ctx'):.0f} tok,"
          f" gen {a('gen_s'):.0f} tok/s, KV read {a('kv_gb'):.2f} GB/iter; est. iteration {a('it_ms'):.1f} ms vs"
          f" HBM floor {bound_ms:.1f} ms (weights {w_dec / HBM_BW * 1e3:.1f} + KV {a('kv_gb') * 1e9 / HBM_BW * 1e3:.1f})"
          f" = {bound_ms / a('it_ms') * 100:.0f}% of bandwidth; floor rate {a('inflight') / bound_ms * 1e3:.0f} tok/s;"
          f" gen tok per scheduled request {a('tok_per_sched'):.1f} of {SCHED_STEPS}")
  summ([w for w in win if w["inflight"] >= 30], "steady (>= 30 in flight)")
  for lo, hi in [(30, 33), (24, 30), (16, 24), (8, 16), (1, 8)]:
    sel = [w for w in win if lo <= w["inflight"] < hi]
    if sel:
      print(f"  in flight {lo}-{hi - 1}: n={len(sel)} iter {st.mean(w['it_ms'] for w in sel):5.1f} ms,"
            f" ctx {st.mean(w['ctx'] for w in sel):5.0f}, KV {st.mean(w['kv_gb'] for w in sel):.2f} GB,"
            f" gen {st.mean(w['gen_s'] for w in sel):5.0f} tok/s, prefill {st.mean(w['pre'] for w in sel) / 10:.0f} tok/s")
  sel = [w for w in win if w["inflight"] >= 28]
  if len(sel) > 3:  # iteration time vs KV bytes at ~full batch
    xs = [w["kv_gb"] for w in sel]; ys = [w["it_ms"] for w in sel]
    mx, my = st.mean(xs), st.mean(ys)
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-12, sum((x - mx) ** 2 for x in xs))
    print(f"  fit at >= 28 in flight: iteration = {my - sl * mx:.1f} ms + {sl:.1f} ms per GB of KV read"
          f" (HBM rate would be {1e3 / HBM_BW * 1e9:.2f} ms/GB)")

  print("\n== C. straggler tail")
  tot_tail = tot_tail_tok = tot_after = tot_after_tok = 0.0
  for r in rows:
    cs, lo, hi = r["cs"], r["lo"], r["hi"]
    ev2 = sorted([(c["t0"], 1) for c in cs] + [(c["t1"], -1) for c in cs]); lvl = 0; tl = []
    for t, d in ev2:
      lvl += d; tl.append((t, lvl))
    tail0 = max((t for t, l in tl if l >= 8), default=lo)
    last_start = max(c["t0"] for c in cs if c["prompt_chars"] is not None)
    first_end = min(g[-1]["t1"] for g in r["games"])
    share = lambda a: sum(c["gen_tokens"] * max(0.0, min(c["t1"], hi) - max(c["t0"], a)) / max(1e-9, c["t1"] - c["t0"]) for c in cs)
    tt, ttk = hi - tail0, share(tail0)
    # games active (not finished) over time, from linked games
    gend = sorted(g[-1]["t1"] for g in r["games"])
    t16 = gend[-16] if len(gend) >= 16 else hi  # from here < 16 of 64 games remain
    tot_tail += tt; tot_tail_tok += ttk; tot_after += hi - t16; tot_after_tok += share(t16)
    longest = sorted(r["games"], key=lambda g: g[-1]["t1"])[-4:]
    r["tail"] = (tt, ttk, hi - t16, share(t16), last_start - lo,
                 [(round(g[0]["t0"] - lo), len(g), sum(c["gen_tokens"] for c in g), round(g[-1]["t1"] - g[0]["t0"])) for g in longest])
    print(f"step {r['k']}: < 8 calls in flight {tt:4.0f} s ({tt / r['gen_wall'] * 100:2.0f}%), {ttk:5.0f} tok;"
          f" < 16 of 64 games left {hi - t16:4.0f} s, {share(t16):5.0f} tok; last game started at {last_start - lo:.0f} s;"
          f" last 4 games (start s, turns, gen tok, dur s): {r['tail'][5]}")
  n = len(rows)
  print(f"mean: < 8 in flight {tot_tail / n:.0f} s/step ({tot_tail / sum(r['gen_wall'] for r in rows) * 100:.0f}% of rollout),"
        f" {tot_tail_tok / n:.0f} tok ({tot_tail_tok / sum(r['tok'] for r in rows) * 100:.1f}%);"
        f" < 16 games left {tot_after / n:.0f} s ({tot_after_tok / n:.0f} tok)")
  gd = [(sum(c["gen_tokens"] for c in g), g[-1]["t1"] - g[0]["t0"], len(g)) for g in allg if len(g) >= 5]
  print(f"per game: gen tok mean {st.mean(x[0] for x in gd):.0f} (max {max(x[0] for x in gd)}),"
        f" duration mean {st.mean(x[1] for x in gd):.0f} s (max {max(x[1] for x in gd):.0f}),"
        f" i.e. {st.mean(x[1] / max(1, x[0]) for x in gd) * 1e3:.1f} ms per own token")
  ct = [c["t1"] - c["t0"] for r in rows for c in r["cs"]]
  big = [c for r in rows for c in r["cs"] if c["gen_tokens"] >= 1024]
  print(f"turns: {len(ct)} total, {len(big)} ({len(big) / len(ct) * 100:.1f}%) >= 1,024 tok, "
        f"{sum(c['gen_tokens'] >= 2048 for r in rows for c in r['cs'])} at the 2,048 cap; "
        f"turn duration p50 {sorted(ct)[len(ct) // 2]:.1f} s, p99 {sorted(ct)[int(len(ct) * .99)]:.1f} s")

  print("\n== D. host / env gaps")
  gaps = []
  for r in rows:
    for g in r["games"]:
      for a, b in zip(g, g[1:]):
        gaps.append(b["t0"] - a["t1"])
  gaps.sort()
  if gaps:
    print(f"turn-to-turn gap within a game (linked): n={len(gaps)}, p50 {gaps[len(gaps) // 2] * 1e3:.0f} ms,"
          f" p90 {gaps[int(len(gaps) * .9)] * 1e3:.0f} ms, max {gaps[-1] * 1e3:.0f} ms,"
          f" sum {sum(gaps) / n:.1f} slot-s/step = {sum(gaps) / n / 32:.2f} s of the 32 slots")
  for tag in ("trajectory/train/env_time/step_latency/mean", "trajectory/train/env_time/step_latency/max",
              "trajectory/train/env_time/reset_latency/mean", "trajectory/train/reward_time/reward_latency/mean"):
    if tb.get(tag):
      v = [x for s, x in tb[tag] if s >= 1] or [x for _, x in tb[tag]]
      print(f"tensorboard {tag}: mean over steps {st.mean(v) * 1e3:.2f} ms")
  idle = [level_timeline(r["cs"], r["lo"], r["hi"])[0] for r in rows]
  pre_gap = [r["lo"] - (ends[r["k"] - 1]) for r in rows]
  post = [ua[r["k"]] - r["hi"] for r in rows]
  print(f"no call in flight inside the rollout: {st.mean(idle):.2f} s/step; step_end -> first call {st.mean(pre_gap):.2f} s;"
        f" last call -> update_actor {st.mean(post):.2f} s")
  zero_dec = [x for x in kv if any(r["lo"] + 10 < x["t"] < r["hi"] - 10 for r in rows) and x["scheduled_requests"] == 0]
  print(f"kv_stats windows inside a rollout with nothing scheduled: {len(zero_dec)}")

  print("\n== E. train phase")
  pad_len = PROMPT + MAX_RESP
  t_pad = t_train(pad_len - PROMPT)
  print(f"p4b standalone (C, s): {pts}; at the padded {pad_len} tokens: {t_pad:.3f} s -> 64 x = {64 * t_pad:.0f} s")
  print(f"measured: first update_actor call {st.mean(ua_dur[1:]):.2f} s (8 one-sequence micro-steps ="
        f" {st.mean(ua_dur[1:]) / 8:.3f} s each), train phase {m('train'):.0f} s/step")
  saves = []
  for r in rows:
    gl = [sum(c["gen_tokens"] for c in g) + ttt * len(g) for g in r["games"]]
    if r["k"] in compl and gl:  # scale linked lengths so their mean matches compl_len
      s = compl[r["k"]] / st.mean(gl); gl = [min(MAX_RESP, x * s) for x in gl]
    actual = sum(t_train(c) for c in gl)
    real_tok = sum(PROMPT + c for c in gl)
    bins = []
    for c in sorted(gl, reverse=True):  # first-fit decreasing into padded-length bins
      L = PROMPT + c
      for i, b in enumerate(bins):
        if b + L <= pad_len:
          bins[i] += L; break
      else:
        bins.append(L)
    saves.append((r["k"], actual, len(bins), real_tok / (64 * pad_len), st.mean(gl), max(gl)))
  for k, actual, nb, frac, mc, mxc in saves:
    print(f"step {k}: mean C {mc:.0f} (max {mxc:.0f}), real tokens {frac * 100:.0f}% of padded;"
          f" no-pad sum {actual:.0f} s; packed into {nb} bins -> {nb * t_pad:.0f} s")
  a_act = st.mean(x[1] for x in saves); a_bin = st.mean(x[2] for x in saves) * t_pad
  print(f"mean: padded {m('train'):.0f} s -> per-length (no padding, 1 seq/micro-step) {a_act:.0f} s,"
        f" packed {a_bin:.0f} s; padding fraction {100 - st.mean(x[3] for x in saves) * 100:.0f}%")
  fl = 3 * flop_tok * pad_len
  print(f"train FLOPs at padded length (fwd + dX bwd + remat fwd ~ 3 fwd): {fl / 1e12:.0f} TFLOP/seq ->"
        f" {fl / PEAK_FLOPS:.2f} s at peak vs {t_pad:.2f} s measured ({fl / PEAK_FLOPS / t_pad * 100:.0f}% MFU);"
        f" DECODER remat is ~1/3 of it: {t_pad / 3 * 64:.0f} s padded, {a_act / 3:.0f} s at actual lengths")


if __name__ == "__main__":
  a = sys.argv[1:]
  opt = lambda f: a[a.index(f) + 1] if f in a else None
  main(a[0], opt("--safetensors"), opt("--p4b"))
