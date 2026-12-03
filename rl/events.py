"""Phase timings and HBM for the one-chip runs: one JSON line per event in events.jsonl.

Every line has the wall time `t`, seconds since start `s`, the global step, HBM in use and peak
(GiB), and host RSS (GiB). `instrument` wraps the RL engine's phase methods; the first call of
each phase in a step is logged, plus the end of each weight sync.
"""
import json, os, threading, time
import jax

GiB = 2**30


def _host_mem():
  """This process's RSS split (anonymous: Python, pinned host buffers, XLA; shmem: mmapped
  /dev/shm checkpoint) and the host's MemAvailable, in GiB."""
  out = {}
  try:
    with open("/proc/self/status") as f:
      for line in f:
        k = line.split(":")[0]
        if k in ("RssAnon", "RssShmem"):
          out["host_" + k[3:].lower() + "_GiB"] = round(int(line.split()[1]) * 1024 / GiB, 2)
    with open("/proc/meminfo") as f:
      for line in f:
        if line.startswith("MemAvailable:"):
          out["host_avail_GiB"] = round(int(line.split()[1]) * 1024 / GiB, 2)
  except OSError:
    pass
  return out


def _rss_gib():
  try:
    with open("/proc/self/status") as f:
      for line in f:
        if line.startswith("VmRSS:"):
          return round(int(line.split()[1]) * 1024 / GiB, 2)
  except OSError:
    pass
  return None


class Events:
  def __init__(self, path, run_args=None):
    self.path, self.t0, self.lock = path, time.time(), threading.Lock()
    self.step = 0
    self.dev = jax.devices()[0]
    self._seen = set()
    self.log("config", args=run_args or {})

  def hbm(self):
    try:
      s = self.dev.memory_stats()
      return round(s["bytes_in_use"] / GiB, 3), round(s["peak_bytes_in_use"] / GiB, 3)
    except Exception:  # pylint: disable=broad-except
      return None, None

  def log(self, name, **kw):
    used, peak = self.hbm()
    rec = {"event": name, "t": round(time.time(), 3), "s": round(time.time() - self.t0, 3),
           "step": self.step, "hbm_GiB": used, "hbm_peak_GiB": peak, "host_rss_GiB": _rss_gib(), **_host_mem(), **kw}
    with self.lock:
      with open(self.path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("EVENT", json.dumps(rec), flush=True)

  def _wrap(self, obj, name, first_only=True):
    fn = getattr(obj, name)
    ev = self

    def wrapped(*a, **k):
      key = (name, ev.step)
      first = key not in ev._seen
      if first or not first_only:
        ev._seen.add(key)
        ev.log(f"{name}:begin")
      t = time.time()
      try:
        return fn(*a, **k)
      finally:
        if first or not first_only:
          ev.log(f"{name}:end", dur_s=round(time.time() - t, 3))
    setattr(obj, name, wrapped)

  def instrument(self, rl_engine):
    self._wrap(rl_engine, "generate")
    self._wrap(rl_engine, "update_actor")
    self._wrap(rl_engine, "get_actor_per_token_logps")
    sync = rl_engine.sync_weights
    ev = self

    def sync_weights():
      ev.log("sync_weights:begin")
      t = time.time()
      sync()
      ev.log("sync_weights:end", dur_s=round(time.time() - t, 3))
      ev.step += 1
    rl_engine.sync_weights = sync_weights

  def stop_after(self, rl_engine, n):
    sync = rl_engine.sync_weights
    ev = self

    def sync_and_maybe_stop():
      sync()
      if ev.step >= n:
        ev.log("stop_after_steps", n=n)
        os._exit(0)
    rl_engine.sync_weights = sync_and_maybe_stop
