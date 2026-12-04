"""E5: held-out win rate of the base model vs the step-100 adapter (split "eval" in games.jsonl).
Wilson 95% intervals, game length, invalid/repeated strikes, and a per-board paired view.
usage: python e5_eval.py <e5_base/games.jsonl> <e5_final/games.jsonl> [eval_seed_base]"""
import collections, json, math, sys

def wilson(k, n, z=1.96):
  if n == 0:
    return float("nan"), float("nan")
  p = k / n; d = 1 + z * z / n
  c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return c - h, c + h

def load(path, base):
  g = [json.loads(l) for l in open(path)]
  g = [x for x in g if x.get("split") == "eval"]
  bad = [x["seed"] for x in g if not base <= x["seed"] < base + 1_000_000]
  return g, bad

base = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000
rows, boards = {}, {}
for name, path in (("base", sys.argv[1]), ("final", sys.argv[2])):
  g, bad = load(path, base)
  n = len(g); k = sum(x["won"] for x in g); lo, hi = wilson(k, n)
  won = [x["game_length"] for x in g if x["won"]]
  print(f"{name:5s} n={n} boards={len({x['seed'] for x in g})} win {100 * k / max(n, 1):.1f} % "
        f"[{100 * lo:.1f}, {100 * hi:.1f}] len {sum(x['game_length'] for x in g) / max(n, 1):.2f} "
        f"(won games {sum(won) / max(len(won), 1):.2f}) invalid {sum(x['invalid'] for x in g) / max(n, 1):.2f} "
        f"repeats {sum(x['repeats'] for x in g) / max(n, 1):.2f} truncated {sum(x['truncated'] for x in g)}"
        + (f" SEEDS OUTSIDE EVAL RANGE: {bad[:5]}" if bad else ""))
  rows[name] = (k, n, lo, hi)
  by = collections.defaultdict(list)
  for x in g:
    by[x["seed"]].append(x["won"])
  boards[name] = {s: sum(v) / len(v) for s, v in by.items()}
common = sorted(set(boards["base"]) & set(boards["final"]))
better = sum(boards["final"][s] > boards["base"][s] for s in common)
worse = sum(boards["final"][s] < boards["base"][s] for s in common)
print(f"boards in both: {len(common)}; final better on {better}, worse on {worse}, tied {len(common) - better - worse}")
(_, _, blo, bhi), (_, _, flo, fhi) = rows["base"], rows["final"]
print("95% intervals " + ("do not overlap" if flo > bhi or blo > fhi else "overlap") + " (H4c)")
