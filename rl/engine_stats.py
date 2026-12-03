"""vanilla_v2 engine counters: what the scheduler does with the KV pool.

Every 10 s (and only while something changed) one line in run_dir/kv_stats.jsonl:
  prefill_tokens / decode_tokens  tokens the scheduler put into steps since the last line (a decode
                                  entry counts 1 per scheduling; with num_scheduler_steps=k it
                                  samples up to k tokens)
  prefix_hit_tokens               prompt tokens served from the prefix cache instead of prefilled
  preemptions                     requests pushed back to pending to free KV pages (they re-prefill)
  device_pages_used / _total      KV occupancy per page pool (sliding-window and global caches
                                  have their own pools; the max over pools is reported too).
                                  "Used" includes unreferenced pages the prefix cache keeps until
                                  space is needed (freed lazily, LRU), so it reads 100 % long before
                                  any request waits for space.
  device_pages_live               pages referenced by a running request, per cache manager: the
                                  occupancy that can force preemption; device_live_frac_max is
                                  its max over managers
  host_pages_used / _total        the host tier, when rollout_vanilla_v2_host_size_gib > 0
Counts come from wrapping Scheduler methods, so they cover every DP rank in the process.
"""
import json
import os
import threading
import time
import weakref


def install(events):
  from tunix.experimental.generate import scheduler as sched_lib
  from tunix.experimental.generate import tiered_page_pool as pool_lib
  from tunix.experimental.generate import single_type_kv_cache_manager as mgr_lib

  st = {"prefill_tokens": 0, "decode_tokens": 0, "prefix_hit_tokens": 0, "preemptions": 0,
        "scheduled_requests": 0}
  lock = threading.Lock()
  pools = weakref.WeakSet()
  managers = weakref.WeakSet()

  orig_mgr_init = mgr_lib.SingleTypeKVCacheManager.__init__

  def mgr_init(self, *a, **k):
    orig_mgr_init(self, *a, **k)
    managers.add(self)
  mgr_lib.SingleTypeKVCacheManager.__init__ = mgr_init

  orig_init = pool_lib.TieredPagePoolManager.__init__

  def init(self, *a, **k):
    orig_init(self, *a, **k)
    pools.add(self)
  pool_lib.TieredPagePoolManager.__init__ = init

  orig_try = sched_lib.Scheduler._try_schedule_request

  def try_schedule(self, req, *a, **k):
    budget, computed = self._token_budget, req.num_computed_tokens
    ok = orig_try(self, req, *a, **k)
    if ok:
      used = budget - self._token_budget
      hit = max(0, req.num_computed_tokens - computed)
      with lock:
        st["scheduled_requests"] += 1
        st["prefix_hit_tokens"] += hit
        if getattr(req, "is_decode", False):
          st["decode_tokens"] += used
        else:
          st["prefill_tokens"] += used
    return ok
  sched_lib.Scheduler._try_schedule_request = try_schedule

  orig_preempt = sched_lib.Scheduler._preempt

  def preempt(self, *a, **k):
    with lock:
      st["preemptions"] += 1
    return orig_preempt(self, *a, **k)
  sched_lib.Scheduler._preempt = preempt

  path = os.path.join(os.path.dirname(events.path), "kv_stats.jsonl")

  def occupancy():
    dev = []; host = []
    for p in list(pools):
      try:
        tot = p._device_pool.num_pages; free = p.num_free_device_pages
        dev.append((tot - free, tot))
        if p._host_pool:
          htot = p._host_pool.num_pages; hfree = p.num_free_host_pages
          host.append((htot - hfree, htot))
      except Exception:  # pylint: disable=broad-except
        pass
    live = []
    for m in list(managers):
      try:
        pm = m._page_manager
        tot = pm._device_pool.num_pages
        used = tot - pm.num_free_device_pages - len(m._unreferenced_device_pages)
        live.append((used, tot))
      except Exception:  # pylint: disable=broad-except
        pass
    return dev, host, live

  def loop():
    while True:
      time.sleep(10)
      with lock:
        snap = dict(st)
        for k in st:
          st[k] = 0
      dev, host, live = occupancy()
      if not any(snap.values()) and not dev:
        continue
      rec = {"t": round(time.time() - events.t0, 1), "step": events.step, **snap,
             "device_pages_used": [u for u, _ in dev], "device_pages_total": [t for _, t in dev],
             "device_used_frac_max": round(max((u / t for u, t in dev if t), default=0.0), 4),
             "device_pages_live": [u for u, _ in live],
             "device_live_frac_max": round(max((u / t for u, t in live if t), default=0.0), 4)}
      if host:
        rec["host_pages_used"] = [u for u, _ in host]
        rec["host_pages_total"] = [t for _, t in host]
      try:
        with open(path, "a") as f:
          f.write(json.dumps(rec) + "\n")
      except Exception:  # pylint: disable=broad-except
        pass

  threading.Thread(target=loop, daemon=True, name="kv_stats").start()
