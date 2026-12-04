"""Per-step training win rate, invalid strikes and repeats from games.jsonl (step = board seed
offset // 8, 8 boards x 8 games per step), and the step-20 gate: MA(win, 10-19) vs MA(0-9) + 5.
usage: python gate.py <games.jsonl> [base_seed]"""
import collections, json, sys
base = int(sys.argv[2]) if len(sys.argv) > 2 else 43000000
by = collections.defaultdict(list)
for l in open(sys.argv[1]):
  g = json.loads(l)
  if g.get("split", "train") == "train":
    by[(g["seed"] - base) // 8].append(g)
win = {}
for s in sorted(by):
  b = by[s]; n = len(b)
  win[s] = sum(x["won"] for x in b) / n
  print(f"step {s:3d} n={n:2d} win {win[s]:.3f} invalid {sum(x['invalid'] for x in b) / n:.2f} "
        f"repeats {sum(x['repeats'] for x in b) / n:.2f} hits {sum(x['hits'] for x in b) / n:.2f}")
full = [s for s in win if len(by[s]) == 64]
a = [win[s] for s in range(0, 10) if s in full]
b = [win[s] for s in range(10, 20) if s in full]
if a:
  print(f"MA(0-9) {100 * sum(a) / len(a):.1f} % over {len(a)} steps")
if b:
  ma = 100 * sum(b) / len(b)
  print(f"MA(10-19) {ma:.1f} % over {len(b)} steps; gate (>= MA(0-9) + 5) "
        f"{'PASS' if len(b) == 10 and ma >= 100 * sum(a) / len(a) + 5 else 'not met' if len(b) == 10 else 'pending'}")
