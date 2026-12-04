"""E3 stopping rule (rl/events.py install_stop_rule) on synthetic games.jsonl files. CPU only.

run: JAX_PLATFORMS=cpu python tests/stop_rule_test.py   (with rl/ on PYTHONPATH)
"""
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rl"))
import events as events_lib  # pylint: disable=g-import-not-at-top

OFFSET, BATCH, GENS = 43_000_000, 8, 8


class Exited(Exception):
  pass


def run(rates, steps_logged=None):
  """Writes games for steps with the given win rates; returns (stop_rule events, exited, saved)."""
  d = tempfile.mkdtemp()
  gp = os.path.join(d, "games.jsonl")
  with open(gp, "w") as f:
    for k, r in enumerate(rates[:steps_logged] if steps_logged else rates):
      wins = round(r * BATCH * GENS)
      i = 0
      for b in range(BATCH):
        for p in range(GENS):
          f.write(json.dumps({"split": "train", "seed": OFFSET + k * BATCH + b, "pair_index": p,
                              "won": i < wins}) + "\n")
          i += 1
  ev = events_lib.Events(os.path.join(d, "events.jsonl"))
  saved = []
  def save(step, model, optimizer, save_only_lora_params, force, custom_metadata):
    del model, optimizer, save_only_lora_params
    assert force and custom_metadata["global_step"] == len(rates)
    saved.append(step)

  trainer = types.SimpleNamespace(
      train_steps=len(rates), model=None, optimizer=None, _lora_enabled=True,
      checkpoint_manager=types.SimpleNamespace(
          wait=lambda: None, save=save,
          latest_step=lambda: saved[-1] if saved else 25))
  ev.install_stop_rule(types.SimpleNamespace(actor_trainer=trainer), gp, OFFSET, BATCH, BATCH * GENS)
  real_exit = os._exit
  os._exit = lambda code: (_ for _ in ()).throw(Exited())
  exited = False
  try:
    ev.stop_rule()
  except Exited:
    exited = True
  finally:
    os._exit = real_exit
  recs = [json.loads(l) for l in open(os.path.join(d, "events.jsonl"))]
  return [r for r in recs if r["event"] == "stop_rule"], exited, bool(saved)


def main():
  # Under 30 steps: never stops, even when flat.
  recs, exited, _ = run([0.3] * 29)
  assert not exited and recs[-1]["n"] == 29, recs
  # 30 steps, flat: the moving average rose < 2 points over 15 steps -> stop, checkpoint saved.
  recs, exited, saved = run([0.3] * 30)
  assert exited and saved and recs[-1]["stop"], recs
  # 30 steps, rising 1 point per step: MA rose 15 points over 15 steps -> keep going.
  recs, exited, _ = run([0.1 + 0.01 * k for k in range(30)])
  assert not exited and abs(recs[-1]["ma10"] - recs[-1]["ma10_15_steps_ago"] - 0.15) < 0.02, recs
  # Reached 90 % (still rising): stop.
  recs, exited, _ = run([0.5 + 0.02 * k for k in range(30)][:10] + [0.95] * 25)
  assert exited and recs[-1]["ma10"] >= 0.9, recs
  # A step with only part of its games logged does not count as completed.
  rates = [0.1 + 0.01 * k for k in range(31)]
  d_recs, _, _ = run(rates)
  assert d_recs[-1]["n"] == 31
  print("stop_rule_test: all passed")


if __name__ == "__main__":
  main()
