"""M4: host time per vanilla_v2 engine step, without editing Tunix sources (so no compile-cache miss).

Wraps LLMEngine methods at class level with perf_counter timers:
  step                       whole engine step (schedule + prepare + launch next + consume)
  _schedule_step             scheduler (host)
  _prepare_batch             page tables and token buffers (host + transfers)
  _execute_batch             dispatch of the jitted step (host side of the launch)
  _consume_in_flight_step    split into `wait` (jax.device_get on the step's outputs: the host is
                             idle, the chip busy) and `update` (request state updates, host)
plus `between`: time from one step() return to the next step() call (the engine loop's own work and
GIL contention from the agent threads), and GC pauses (gc.callbacks), all on the engine thread.

host_ms = step - wait. When `wait` is near 0 the chip waits for the host instead. Every `every`
steps, one `host_timing` event: mean / p50 / p95 / max per part in ms, the fraction of steps with
wait < 1 ms, and GC pauses over the window.
"""
import gc, statistics, threading, time

_PARTS = ("step", "wait", "update", "schedule", "prepare", "execute", "between", "host")


def _summ(xs):
  if not xs:
    return None
  s = sorted(xs)
  q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
  return {"mean": round(statistics.fmean(s), 3), "p50": round(q(0.5), 3), "p95": round(q(0.95), 3),
          "max": round(s[-1], 3)}


def install(events, every=200):
  from tunix.experimental.generate import engine as engine_lib  # pylint: disable=g-import-not-at-top
  import jax  # pylint: disable=g-import-not-at-top
  E = engine_lib.LLMEngine
  st = threading.local()
  win = {k: [] for k in _PARTS}
  gc_win = []
  state = {"n": 0, "last_end": None, "engine_tid": None, "gc_t0": None}
  pc = time.perf_counter

  def timed(name, key):
    fn = getattr(E, name)

    def wrapped(self, *a, **k):
      t = pc()
      try:
        return fn(self, *a, **k)
      finally:
        if getattr(st, "in_step", False):
          st.acc[key] = st.acc.get(key, 0.0) + (pc() - t) * 1e3
    setattr(E, name, wrapped)

  for name, key in (("_schedule_step", "schedule"), ("_prepare_batch", "prepare"),
                    ("_execute_batch", "execute")):
    timed(name, key)

  consume = E._consume_in_flight_step
  device_get = jax.device_get

  def consume_wrapped(self, in_flight):
    # Same call as Tunix's first line, done here first so the wait is timed on its own; Tunix's own
    # device_get then finds the arrays already on host (a near-free second call).
    t = pc()
    device_get((in_flight.generated_tokens, in_flight.logits, in_flight.logprobs))
    t1 = pc()
    try:
      return consume(self, in_flight)
    finally:
      if getattr(st, "in_step", False):
        st.acc["wait"] = st.acc.get("wait", 0.0) + (t1 - t) * 1e3
        st.acc["update"] = st.acc.get("update", 0.0) + (pc() - t1) * 1e3
  E._consume_in_flight_step = consume_wrapped

  step = E.step

  def step_wrapped(self, *a, **k):
    t = pc()
    if state["last_end"] is not None:
      win["between"].append((t - state["last_end"]) * 1e3)
    state["engine_tid"] = threading.get_ident()
    st.in_step, st.acc = True, {}
    try:
      return step(self, *a, **k)
    finally:
      st.in_step = False
      end = pc()
      total = (end - t) * 1e3
      win["step"].append(total)
      for key in ("wait", "update", "schedule", "prepare", "execute"):
        win[key].append(st.acc.get(key, 0.0))
      win["host"].append(total - st.acc.get("wait", 0.0))
      state["last_end"] = end
      state["n"] += 1
      if state["n"] % every == 0:
        flush()
  E.step = step_wrapped

  def on_gc(phase, info):
    if threading.get_ident() != state["engine_tid"]:
      return
    if phase == "start":
      state["gc_t0"] = pc()
    elif state["gc_t0"] is not None:
      gc_win.append(((pc() - state["gc_t0"]) * 1e3, info.get("generation")))
      state["gc_t0"] = None
  gc.callbacks.append(on_gc)

  def flush():
    n = len(win["step"])
    rec = {k: _summ(v) for k, v in win.items()}
    rec["n_steps"] = n
    rec["frac_wait_lt_1ms"] = round(sum(1 for w in win["wait"] if w < 1.0) / n, 3) if n else None
    rec["gc_pauses"] = len(gc_win)
    rec["gc_ms_total"] = round(sum(x for x, _ in gc_win), 2)
    rec["gc_ms_max"] = round(max((x for x, _ in gc_win), default=0.0), 2)
    events.log("host_timing", engine_steps_total=state["n"], **rec)
    for v in win.values():
      v.clear()
    gc_win.clear()

  return flush
