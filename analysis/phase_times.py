"""Per step: time inside update_actor calls (the train phase; Tunix interleaves them with the
rollout of later groups) and the step's total, from a run's events.jsonl.
usage: python phase_times.py <events.jsonl> [label]"""
import json, sys
lab = sys.argv[2] if len(sys.argv) > 2 else ""
b = None; train = 0.0; n = 0
for l in open(sys.argv[1]):
  try:
    r = json.loads(l)
  except ValueError:
    continue
  ev = r.get("event")
  if ev == "update_actor:begin":
    b = r["s"]
  elif ev == "update_actor:end" and b is not None:
    train += r["s"] - b; n += 1; b = None
  elif ev == "step_end":
    print(f"{lab} step {r.get('step')} train {train:.1f} s in {n} update_actor calls, "
          f"total {r.get('global_step_time_s')} s")
    train = 0.0; n = 0
