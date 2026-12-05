"""Phase timings and HBM for the one-chip runs: one JSON line per event in events.jsonl.

Every line has the wall time `t`, seconds since start `s`, the global step, HBM in use and peak
(GiB), and host RSS (GiB). `instrument` wraps the RL engine's phase methods; the first call of
each phase in a step is logged, plus the end of each weight sync.
"""
import collections
import numpy as np
import json
import os, threading, time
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
    self.stop_n = 0
    self.stop_rule = None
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

  def _gen_stats(self, rl_engine):
    """Counts every generate call: completion tokens, calls in flight, and the wall time with at
    least one call in flight; logs `gen_stats` at most once a minute (rollout tok/s at the batch
    the engine actually runs)."""
    fn = rl_engine.generate
    ev = self
    st = {"calls": 0, "tokens": 0, "prompts": 0, "inflight": 0, "max_inflight": 0, "busy_s": 0.0,
          "busy_since": None, "last_log": time.time()}
    lock = threading.Lock()

    calls_path = os.path.join(os.path.dirname(ev.path), "gen_calls.jsonl")

    def wrapped(*a, **k):
      t_start = time.time()
      with lock:
        if st["inflight"] == 0:
          st["busy_since"] = time.time()
        st["inflight"] += 1; st["max_inflight"] = max(st["max_inflight"], st["inflight"])
        inflight_at_start = st["inflight"]
      out = None
      try:
        out = fn(*a, **k)
        return out
      finally:
        n = 0; m = 0
        try:
          for t in (out.tokens if out is not None else []):
            n += len(t); m += 1
        except Exception:  # pylint: disable=broad-except
          pass
        prompt_chars = None
        try:
          prompts = a[0] if a else k.get("prompts")
          prompt_chars = sum(len(p) for p in prompts) if isinstance(prompts, (list, tuple)) else None
        except Exception:  # pylint: disable=broad-except
          pass
        with lock:
          st["inflight"] -= 1; st["calls"] += 1; st["tokens"] += n; st["prompts"] += m
          now = time.time()
          try:  # one record per call: when it ran, how many were in flight, how much it made
            with open(calls_path, "a") as f:
              f.write(json.dumps({"t0": round(t_start - ev.t0, 3), "t1": round(now - ev.t0, 3),
                                  "inflight0": inflight_at_start, "inflight1": st["inflight"] + 1,
                                  "gen_tokens": n, "prompt_chars": prompt_chars, "step": ev.step}) + "\n")
          except Exception:  # pylint: disable=broad-except
            pass
          if st["inflight"] == 0 and st["busy_since"] is not None:
            st["busy_s"] += now - st["busy_since"]; st["busy_since"] = None
          if now - st["last_log"] >= 60:
            busy = st["busy_s"] + ((now - st["busy_since"]) if st["busy_since"] else 0)
            ev.log("gen_stats", calls=st["calls"], prompts=st["prompts"], gen_tokens=st["tokens"],
                   busy_s=round(busy, 1), tok_per_busy_s=round(st["tokens"] / max(busy, 1e-9), 1),
                   max_inflight=st["max_inflight"])
            st["last_log"] = now
    rl_engine.generate = wrapped

  def instrument(self, rl_engine):
    self._gen_stats(rl_engine)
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
      ev._step_done()
    rl_engine.sync_weights = sync_weights

  def instrument_step_end(self, rl_engine, learner):
    """With shared weights (vanilla_v2 + Tunix 0003) the learner never calls sync_weights, so a
    global step ends at the learner's per-step metrics call instead (`perf/global_step_time`)."""
    if getattr(learner, "should_sync_weights", True):
      return
    fn = rl_engine.buffer_metrics_async
    ev = self

    def wrapped(metrics, *a, **k):
      out = fn(metrics, *a, **k)
      if isinstance(metrics, dict) and "perf/global_step_time" in metrics:
        ev.log("step_end", global_step_time_s=round(float(metrics["perf/global_step_time"][0]), 3))
        ev._step_done()
      return out
    rl_engine.buffer_metrics_async = wrapped

  def install_train_metrics(self, rl_engine):
    """One `train_metrics` event per optimizer update: loss and every scalar the trainer logs
    (grad_norm before clipping, pg_loss, pg_clipfrac, entropy, log-ratio stats, lr), plus the
    norms of the last fp32 LoRA step when the optimizer is fp32_master's."""
    trainer = rl_engine.actor_trainer
    fn = trainer._log_metrics  # pylint: disable=protected-access
    ev = self

    def wrapped(loss, step=None, additional_metrics=None, **k):
      out = fn(loss, step=step, additional_metrics=additional_metrics, **k)
      try:
        rec = {"train_step": None if step is None else int(step), "loss": float(np.asarray(loss))}
        for name, v in (additional_metrics or {}).items():
          a = np.asarray(v)
          if a.size == 1:
            rec[name.replace("/", "_")] = float(a)
        ev.log("train_metrics", **rec)
      except Exception as e:  # pylint: disable=broad-except
        ev.log("train_metrics_error", error=f"{type(e).__name__}: {e}"[:300])
      return out
    trainer._log_metrics = wrapped  # pylint: disable=protected-access

    # Tunix writes an update's metrics one update late (I/O overlaps the next step), so the
    # train_metrics event with train_step n carries update n's loss but is written after update
    # n + 1. The LoRA step norms are read here, right after each update, and logged on their own
    # with the update count they belong to.
    wfn = trainer._write_train_metrics  # pylint: disable=protected-access

    def write_wrapped(*a, **k):
      try:
        import fp32_master  # pylint: disable=g-import-not-at-top
        norms = fp32_master.update_norms(trainer.optimizer)
        if norms:
          ev.log("lora_update_norms", train_step=int(trainer.train_steps), **norms)
      except Exception as e:  # pylint: disable=broad-except
        ev.log("train_metrics_error", error=f"norms {type(e).__name__}: {e}"[:300])
      return wfn(*a, **k)
    trainer._write_train_metrics = write_wrapped  # pylint: disable=protected-access

  def _step_done(self):
    self.step += 1
    if self.stop_n and self.step >= self.stop_n:
      self.log("stop_after_steps", n=self.stop_n)
      os._exit(0)
    if self.stop_rule is not None:
      self.stop_rule()

  def install_stop_rule(self, rl_engine, games_path, seed_offset, batch_size, games_per_step,
                        min_steps=30,
                        window=10, lookback=15, min_gain=0.02, target=0.90):
    """The E3 stopping rule (archive/research-post/plan.md, fixed before E3): from `min_steps` on, stop when the
    `window`-step moving average of the training win rate rose less than `min_gain` over the last
    `lookback` steps, or reached `target`. The hard cap is --num_steps.

    A step's games are found by board seed (step k plays seeds seed_offset + k*batch_size ...),
    since policy_version stays 0 when actor and rollout share weights. On a stop the actor's
    LoRA + optimizer state is saved at the current step before exiting."""
    ev = self

    def check():
      games = {}
      with open(games_path) as f:
        for line in f:
          g = json.loads(line)
          if g.get("split") != "train":
            continue
          games[(g["seed"], g.get("pair_index"))] = g["won"]  # a resumed step's replay wins
      won, cnt = collections.Counter(), collections.Counter()
      for (seed, _), w in games.items():
        k = (seed - seed_offset) // batch_size
        if k >= 0:
          won[k] += int(w); cnt[k] += 1
      # Completed steps = leading steps with all their games logged (robust to a resume, where
      # this process's own step counter restarts at 0).
      n = 0
      while cnt[n] >= games_per_step:
        n += 1
      if n < min_steps:
        ev.log("stop_rule", n=n, win_rate=round(won[n - 1] / cnt[n - 1], 4) if n else None)
        return
      rate = [won[k] / cnt[k] if cnt[k] else float("nan") for k in range(n)]
      ma = lambda k: sum(rate[k - window + 1:k + 1]) / window
      now, before = ma(n - 1), ma(n - 1 - lookback)
      stop = (now - before) < min_gain or now >= target
      ev.log("stop_rule", n=n, win_rate=round(rate[-1], 4), ma10=round(now, 4),
             ma10_15_steps_ago=round(before, 4), stop=bool(stop))
      if stop:
        trainer = rl_engine.actor_trainer
        if trainer.checkpoint_manager.latest_step() != trainer.train_steps:
          trainer.checkpoint_manager.save(
              trainer.train_steps, trainer.model, trainer.optimizer,
              save_only_lora_params=trainer._lora_enabled,  # pylint: disable=protected-access
              force=True, custom_metadata={"global_step": n, "role": "actor"})
        trainer.checkpoint_manager.wait()
        ev.log("stop_rule_exit", n=n, ckpt_step=int(trainer.checkpoint_manager.latest_step()))
        os._exit(0)
    self.stop_rule = check

  def stop_after(self, rl_engine, n):
    del rl_engine
    self.stop_n = n
