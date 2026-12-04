"""CPU test of rl/host_timing.py against a stand-in LLMEngine with Tunix's method names."""
import os, sys, time, types
import jax, jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rl"))


class _InFlight:
  def __init__(self):
    self.generated_tokens = jnp.ones(4)
    self.logits = None
    self.logprobs = jnp.ones(4)


class FakeEngine:
  def _schedule_step(self):
    time.sleep(0.002)
    return 1

  def _prepare_batch(self, batch, prev_batch=None):
    time.sleep(0.003)
    return 1, 2, 3

  def _execute_batch(self, *a, **k):
    time.sleep(0.001)
    return _InFlight()

  def _consume_in_flight_step(self, in_flight):
    jax.device_get((in_flight.generated_tokens, in_flight.logits, in_flight.logprobs))
    time.sleep(0.004)
    return ["done"]

  def step(self):
    b = self._schedule_step()
    f = self._execute_batch(b, *self._prepare_batch(b))
    self._schedule_step()
    return self._consume_in_flight_step(f)


class FakeEvents:
  def __init__(self):
    self.recs = []

  def log(self, name, **kw):
    self.recs.append((name, kw))


def test_host_timing():
  mod = types.ModuleType("tunix.experimental.generate.engine")
  mod.LLMEngine = FakeEngine
  for name in ("tunix", "tunix.experimental", "tunix.experimental.generate"):
    sys.modules.setdefault(name, types.ModuleType(name))
  sys.modules["tunix.experimental.generate"].engine = mod
  sys.modules["tunix.experimental.generate.engine"] = mod
  import host_timing
  ev = FakeEvents()
  host_timing.install(ev, every=5)
  e = FakeEngine()
  for _ in range(10):
    assert e.step() == ["done"]
  recs = [kw for n, kw in ev.recs if n == "host_timing"]
  assert len(recs) == 2, recs
  r = recs[0]
  assert r["n_steps"] == 5 and r["engine_steps_total"] == 5
  assert 3.5 < r["schedule"]["mean"] < 8, r["schedule"]
  assert 2.5 < r["prepare"]["mean"] < 6, r["prepare"]
  assert 3.5 < r["update"]["mean"] < 8, r["update"]
  assert r["wait"]["mean"] < 2.0
  assert abs(r["step"]["mean"] - r["host"]["mean"] - r["wait"]["mean"]) < 0.01
  assert r["step"]["mean"] >= 9.5
  assert recs[1]["between"] is not None and len(ev.recs) == 2
  print("ok", r)


if __name__ == "__main__":
  test_host_timing()
