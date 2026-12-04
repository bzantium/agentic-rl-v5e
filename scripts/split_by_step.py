"""Split a run's jsonl log at a step: rows with step < CK go to <keep>, the rest to <rest> (for a
resume from checkpoint CK after a runtime loss; the rerun regenerates steps >= CK). Games rows have
no step field; their step is (seed - 43,000,000) // 8 (8 boards per step), as in analysis/gate.py.
usage: python split_by_step.py <in.jsonl> <CK> <keep.jsonl> <rest.jsonl>"""
import json, sys

src, ck, keep, rest = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
nk = nr = 0
with open(src) as f, open(keep, "w") as k, open(rest, "w") as r:
  for line in f:
    if not line.strip():
      continue
    try:
      g = json.loads(line)
    except json.JSONDecodeError:  # a torn last line from the mirror
      r.write(line); nr += 1; continue
    s = g.get("step")
    if s is None and "seed" in g and g.get("split", "train") == "train":
      s = (g["seed"] - 43_000_000) // 8
    if s is not None and s >= ck:
      r.write(line); nr += 1
    else:
      k.write(line); nk += 1
print(f"{src}: kept {nk} rows (step < {ck}), moved {nr}")
