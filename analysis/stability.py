"""Training-signal diagnostics from a run's logs (no new runs): per-step win-rate noise vs the
binomial SE, zero-advantage GRPO groups (all 8 rewards equal) and the share of games / turns that
carry a nonzero advantage, the lr per step, and the loss / pg-loss / clip / IS-ratio trend.
usage: python3 analysis/stability.py <run_dir> [lr0 lr_end decay_start num_steps]"""
import collections, json, math, os, statistics, sys

run = sys.argv[1]
lr0, lr_end, d0, N = (float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])) \
    if len(sys.argv) > 5 else (3e-5, 3e-6, 40, 100)
SEED0, B = 43_000_000, 8
games = {}
for l in open(os.path.join(run, "games.jsonl")):
  g = json.loads(l)
  if g.get("split") == "train":
    games[(g["seed"], g["pair_index"])] = g  # a resumed step's replay overwrites
steps = collections.defaultdict(lambda: collections.defaultdict(list))
for (seed, _), g in games.items():
  k = (seed - SEED0) // B
  steps[k][seed].append(g)
ev = [json.loads(l) for l in open(os.path.join(run, "events.jsonl"))]
tm = {e["train_step"]: e for e in ev if e["event"] == "train_metrics"}


def lr(step):
  if step < d0:
    return lr0
  t = min(1.0, (step - d0) / max(1, N - d0))
  return lr_end + (lr0 - lr_end) * 0.5 * (1 + math.cos(math.pi * t))


rows = []
for k in sorted(steps):
  groups = steps[k]
  if sum(len(v) for v in groups.values()) < 64:
    continue
  wins = [g["won"] for v in groups.values() for g in v]
  zero = [v for v in groups.values() if len({g["reward"] for g in v}) == 1]
  allw = sum(1 for v in groups.values() if all(g["won"] for g in v))
  alll = sum(1 for v in groups.values() if not any(g["won"] for g in v))
  turns = sum(g["game_length"] for v in groups.values() for g in v)
  zturns = sum(g["game_length"] for v in zero for g in v)
  m = tm.get(k, {})
  rows.append(dict(step=k, win=sum(wins) / len(wins), zero_groups=len(zero), all_won=allw, all_lost=alll,
                   nz_game_frac=1 - 8 * len(zero) / len(wins), nz_turn_frac=1 - zturns / turns,
                   reward_sd_within=statistics.fmean(statistics.pstdev([g["reward"] for g in v]) for v in groups.values()),
                   lr=lr(k), loss=m.get("loss"), pg=m.get("pg_loss_unclipped_mean"), clip=m.get("pg_clipfrac"),
                   isr=m.get("is_ratio_mean"), samp_kl=m.get("sampler_is_seq_kl_mean"), ent=m.get("entropy")))
print("step  win  zeroG allW allL nzGame nzTurn rSDin  lr       loss       pg         clip  IS   sampKL   ent")
for r in rows:
  f = lambda x, s: (s % x) if isinstance(x, (int, float)) else "   -"
  print(f"{r['step']:4d} {r['win']:.3f} {r['zero_groups']:4d} {r['all_won']:4d} {r['all_lost']:4d} "
        f"{r['nz_game_frac']:.3f}  {r['nz_turn_frac']:.3f}  {r['reward_sd_within']:.2f} {r['lr']:.2e} "
        f"{f(r['loss'], '%+.2e')} {f(r['pg'], '%+.2e')} {f(r['clip'], '%.3f')} {f(r['isr'], '%.3f')} "
        f"{f(r['samp_kl'], '%.1e')} {f(r['ent'], '%.3f')}")
print()
for a, b in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 100)):
  w = [r["win"] for r in rows if a <= r["step"] < b]
  if len(w) < 3:
    continue
  p = statistics.fmean(w)
  se = math.sqrt(p * (1 - p) / 64)
  sd = statistics.stdev(w)
  diffs = [w[i + 1] - w[i] for i in range(len(w) - 1)]
  # Remove a linear trend before comparing the spread with sampling noise.
  xs = list(range(len(w))); mx = statistics.fmean(xs)
  slope = sum((x - mx) * (y - p) for x, y in zip(xs, w)) / sum((x - mx) ** 2 for x in xs)
  resid = statistics.stdev([y - (p + slope * (x - mx)) for x, y in zip(xs, w)])
  z = [r for r in rows if a <= r["step"] < b]
  print(f"steps {a}-{b - 1}: mean {p:.3f}, binomial SE {se:.3f}, observed SD {sd:.3f}, detrended SD {resid:.3f} "
        f"(ratio {resid / se:.2f}), mean |step diff| {statistics.fmean(map(abs, diffs)):.3f} "
        f"(noise-only {2 * se / math.sqrt(math.pi):.3f}); zero-adv groups {statistics.fmean(r['zero_groups'] for r in z):.2f}/8, "
        f"nonzero-adv turns {statistics.fmean(r['nz_turn_frac'] for r in z):.3f}; lr {z[0]['lr']:.1e}-{z[-1]['lr']:.1e}")
