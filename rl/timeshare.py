"""Trainer and vLLM take turns on one TPU chip.

The agentic learner overlaps rollout and training inside a step and keeps both models resident:
the trainer's actor (frozen bf16 base + LoRA, 8.7 GiB) and vLLM's weights (8.66 GiB) plus its KV
pool. On a 15.75 GiB chip they don't fit together (E1 rungs b, c0). Here the chip is handed back
and forth once per step:

  rollout phase: vLLM weights + KV pool on the chip; the actor's frozen base in pinned host RAM
                 (its LoRA parameters and optimizer state stay on the chip, 0.3 GiB).
  train phase:   vLLM's KV pool freed and its weights moved to host; the actor's base on the chip.

Switches:
  to_train   (first update_actor of a step, after every game of the step has finished)
  to_rollout (replaces RLCluster.sync_weights: merge LoRA into the base, write vLLM's weights,
              rebuild the KV pool)

Gemma 4 has no LoRA mapping into vLLM in Tunix (LORA_TO_HF_MAPPINGS = {}), so the LoRA delta is
merged into a full set of bf16 weights from the frozen base on every sync, never cumulatively.

Every component of a switch is timed and logged to events.jsonl (`switch` events), with HBM.
"""
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

# The frozen base: every Param that is not a LoRA parameter (LoRAParam subclasses Param).
FROZEN = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))


def _move(tree, kind):
  """Moves every array leaf to `kind` memory one leaf at a time (peak: one extra leaf)."""
  def mv(x):
    if not isinstance(x, jax.Array) or x.sharding.memory_kind == kind:
      return x
    y = jax.device_put(x, x.sharding.with_memory_kind(kind))
    y.block_until_ready()
    x.delete()
    return y
  return jax.tree.map(mv, tree)


def _nbytes(tree):
  return sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(tree) if isinstance(x, jax.Array))


def _perm_to(src_shape, dst_shape):
  """Axis permutation taking an array of src_shape to dst_shape (sizes must identify axes)."""
  perm, used = [], set()
  for d in dst_shape:
    cands = [i for i, s in enumerate(src_shape) if s == d and i not in used]
    if len(cands) != 1 and not (cands and all(src_shape[c] == d for c in cands)):
      raise ValueError(f"ambiguous permutation {src_shape} -> {dst_shape}")
    perm.append(cands[0]); used.add(cands[0])
  return perm


class TimeShare:
  def __init__(self, rl_engine, learner, mode, events, games_per_step, mesh):
    self.eng, self.learner, self.mode, self.ev = rl_engine, learner, mode, events
    self.games_per_step, self.mesh = games_per_step, mesh
    self.sampler = rl_engine.rollout._sampler
    self.actor = rl_engine.actor_trainer.model
    self.phase = "rollout"
    self.games_done = 0
    self.cv = threading.Condition()
    self._orig_sync = rl_engine.sync_weights
    self._orig_update = rl_engine.update_actor
    self.has_lora = len(jax.tree.leaves(nnx.state(self.actor, nnx.LoRAParam))) > 0

  # ---- game counting (the env logs every finished game) ----
  def on_game(self, record):
    if record.get("split") != "train":
      return
    with self.cv:
      self.games_done += 1
      self.cv.notify_all()

  def _wait_for_rollout(self):
    t = time.time()
    with self.cv:
      while self.games_done < self.games_per_step:
        self.cv.wait(timeout=5)
      self.games_done -= self.games_per_step
    return time.time() - t

  # ---- frozen base of the actor ----
  def _frozen_state(self):
    return nnx.state(self.actor, FROZEN)

  def _put_frozen(self, kind):
    st = self._frozen_state()
    nnx.update(self.actor, _move(st, kind))

  # ---- merged weights for vLLM ----
  def _merge_to_host(self):
    """Moves the actor's frozen base to pinned host and returns, also on host, an nnx.State of
    nnx.Param where each LoRA'd weight is W + (alpha/r) * A @ B (merged from the frozen base every
    time, never cumulatively). Leaf by leaf, so the chip holds one extra weight at most."""
    lora = dict(nnx.to_flat_state(nnx.state(self.actor, nnx.LoRAParam))) if self.has_lora else {}
    params = self._frozen_state()
    base_out, merged_out = [], []
    for path, var in nnx.to_flat_state(params):
      w = var.value
      a = lora.get(path[:-1] + (path[-1] + "_lora_a",))
      if a is not None:
        b = lora[path[:-1] + (path[-1] + "_lora_b",)]
        scale = self.lora_alpha / a.value.shape[-1]
        delta = jnp.tensordot(a.value.astype(jnp.float32), b.value.astype(jnp.float32), axes=1)
        delta = jnp.transpose(delta, _perm_to(delta.shape, w.shape))
        m = (w.astype(jnp.float32) + scale * delta).astype(w.dtype)
        host = w.sharding.with_memory_kind("pinned_host")
        m_host = jax.device_put(m, host); m.delete()
        w_host = jax.device_put(w, host)
      else:
        w_host = jax.device_put(w, w.sharding.with_memory_kind("pinned_host"))
        m_host = w_host  # unchanged weights: the same host buffer serves both
      w_host.block_until_ready(); m_host.block_until_ready()
      w.delete()
      base_out.append((path, var.replace(w_host)))
      merged_out.append((path, var.replace(m_host)))
    nnx.update(self.actor, nnx.from_flat_state(base_out))
    return nnx.from_flat_state(merged_out)

  # ---- vLLM's weights ----
  def _vllm_state(self):
    return self.sampler._model_runner.state

  def _set_vllm_state(self, st):
    self.sampler._model_runner.state = st
    self.sampler.refresh_state_leaves()

  # ---- switches ----
  def to_train(self):
    ev, t0, rec = self.ev, time.time(), {}
    t = time.time(); self.sampler.delete_cache(); jax.effects_barrier(); rec["kv_free_s"] = time.time() - t
    t = time.time(); self._set_vllm_state(_move(self._vllm_state(), "pinned_host")); rec["vllm_weights_d2h_s"] = time.time() - t
    t = time.time(); self._put_frozen("device"); rec["actor_base_h2d_s"] = time.time() - t
    rec["total_s"] = time.time() - t0
    ev.log("switch:to_train", **{k: round(v, 3) for k, v in rec.items()})
    self.phase = "train"

  def to_rollout(self):
    ev, t0, rec = self.ev, time.time(), {}
    t = time.time(); merged = self._merge_to_host(); rec["merge_and_base_d2h_s"] = time.time() - t
    t = time.time(); self._set_vllm_state(_move(self._vllm_state(), "device")); rec["vllm_weights_h2d_s"] = time.time() - t
    t = time.time()
    self.sampler.config.free_kv_cache_during_weight_sync = False  # the pool is already freed
    self.sampler.update_params(merged, None)
    jax.effects_barrier()
    del merged
    rec["vllm_weight_write_s"] = time.time() - t
    # The anchor (old-policy) state Tunix snapshots at every sync; its base is already on host.
    t = time.time(); self.eng._anchor_policy_state = nnx.state(self.actor); rec["anchor_s"] = time.time() - t
    t = time.time(); self.sampler.reinitialize_cache(); jax.effects_barrier(); rec["kv_alloc_s"] = time.time() - t
    rec["total_s"] = time.time() - t0
    self.eng.global_steps += 1
    ev.log("switch:to_rollout", **{k: round(v, 3) for k, v in rec.items()})
    self.phase = "rollout"

  # ---- (e2) "d2d": vLLM's weights are never copied to host ----
  # to_train deletes vLLM's weight buffers (and KV); to_rollout rebuilds them on the chip from the
  # trainer's on-chip base + merged LoRA, one layer at a time through Tunix's own mapping
  # (VllmSampler.update_params with a partial state), freeing each base layer right after. The
  # frozen base keeps one pinned host copy for the whole run (no second host copy appears).
  def _ensure_base_host(self):
    if getattr(self, "base_host", None) is None:
      st = self._frozen_state()
      leaves = jax.tree.leaves(st)
      if leaves and leaves[0].sharding.memory_kind == "pinned_host":
        self.base_host = st
      else:
        self.base_host = _move(st, "pinned_host")
        nnx.update(self.actor, self.base_host)

  def to_train_d2d(self):
    ev, t0, rec = self.ev, time.time(), {}
    self._ensure_base_host()
    t = time.time(); self.sampler.delete_cache(); jax.effects_barrier(); rec["kv_free_s"] = time.time() - t
    t = time.time()
    for x in jax.tree.leaves(self._vllm_state()):
      if isinstance(x, jax.Array) and not x.is_deleted():
        x.delete()
    rec["vllm_weights_free_s"] = time.time() - t
    t = time.time()
    def h2d(x):  # copy, keeping the host copy
      y = jax.device_put(x, x.sharding.with_memory_kind("device")); y.block_until_ready(); return y
    nnx.update(self.actor, jax.tree.map(h2d, self.base_host))
    rec["actor_base_h2d_s"] = time.time() - t
    rec["total_s"] = time.time() - t0
    ev.log("switch:to_train", mode="d2d", **{k: round(v, 3) for k, v in rec.items()})
    self.phase = "train"

  def _layer_groups(self):
    groups = {}
    for path, var in nnx.to_flat_state(self._frozen_state()):
      key = path[1] if len(path) > 1 and path[0] == "layers" else "_rest"
      groups.setdefault(key, []).append((path, var))
    return list(groups.values())

  def to_rollout_d2d(self):
    ev, t0, rec = self.ev, time.time(), {}
    lora = dict(nnx.to_flat_state(nnx.state(self.actor, nnx.LoRAParam))) if self.has_lora else {}
    self.sampler.config.free_kv_cache_during_weight_sync = False
    t = time.time(); t_merge = t_write = 0.0
    for group in self._layer_groups():
      tm = time.time(); merged = []
      for path, var in group:
        w = var.value
        a = lora.get(path[:-1] + (path[-1] + "_lora_a",))
        if a is not None:
          b = lora[path[:-1] + (path[-1] + "_lora_b",)]
          scale = self.lora_alpha / a.value.shape[-1]
          delta = jnp.tensordot(a.value.astype(jnp.float32), b.value.astype(jnp.float32), axes=1)
          delta = jnp.transpose(delta, _perm_to(delta.shape, w.shape))
          w = (w.astype(jnp.float32) + scale * delta).astype(var.value.dtype)
        merged.append((path, var.replace(w)))
      jax.block_until_ready([v.value for _, v in merged]); t_merge += time.time() - tm
      tw = time.time()
      self.sampler.update_params(nnx.from_flat_state(merged), None)
      jax.effects_barrier(); t_write += time.time() - tw
      # Free this layer's on-chip base and merge temps, unless vLLM now holds the very same
      # buffer (an unchanged leaf whose layout and sharding already match: shared, as in (f)).
      held = set()
      for x in jax.tree.leaves(self._vllm_state()):
        if isinstance(x, jax.Array) and not x.is_deleted():
          held.add(x.unsafe_buffer_pointer())
      for (path, var), (_, mv) in zip(group, merged):
        for arr in {id(mv.value): mv.value, id(var.value): var.value}.values():
          if arr.is_deleted():
            continue
          if arr.unsafe_buffer_pointer() in held:
            self.shared_leaves = getattr(self, "shared_leaves", 0) + 1
            continue
          arr.delete()
    rec["shared_leaves"] = getattr(self, "shared_leaves", 0); self.shared_leaves = 0
    rec["merge_s"] = t_merge; rec["vllm_weight_write_s"] = t_write; rec["layers_total_s"] = time.time() - t
    nnx.update(self.actor, self.base_host)  # the trainer's base is the pinned host copy again
    t = time.time(); self.eng._anchor_policy_state = nnx.state(self.actor); rec["anchor_s"] = time.time() - t
    t = time.time(); self.sampler.reinitialize_cache(); jax.effects_barrier(); rec["kv_alloc_s"] = time.time() - t
    rec["total_s"] = time.time() - t0
    self.eng.global_steps += 1
    ev.log("switch:to_rollout", mode="d2d", **{k: round(v, 3) for k, v in rec.items()})
    self.phase = "rollout"

  # ---- hooks ----
  def update_actor(self, *a, **k):
    if self.phase == "rollout":
      waited = self._wait_for_rollout()
      self.ev.log("rollout_done", wait_s=round(waited, 3))
      self.to_train_d2d() if self.mode == "d2d" else self.to_train()
    return self._orig_update(*a, **k)

  def sync_weights(self, *a, **k):
    self.to_rollout_d2d() if self.mode == "d2d" else self.to_rollout()


def install(rl_engine, learner, mode, events, games_per_step, mesh, lora_alpha=32.0):
  import env as env_lib
  ts = TimeShare(rl_engine, learner, mode, events, games_per_step, mesh)
  ts.lora_alpha = lora_alpha
  env_lib.GameLogger.listeners.append(ts.on_game)
  rl_engine.update_actor = ts.update_actor
  rl_engine.sync_weights = ts.sync_weights
  # Tunix main (9fab907) has its own colocated hand-off: release_rollout_for_training frees the KV
  # pool (and, with a separate copy, the weights the actor's state maps onto) before training, and
  # maybe_restore_rollout_for_generation writes them back. With LoRA it would send only the LoRA
  # leaves, which have no vLLM mapping (docs/upstream.md U1, U3). The switches above replace both.
  for name in ("release_rollout_for_training", "maybe_restore_rollout_for_generation"):
    if hasattr(rl_engine, name):
      setattr(rl_engine, name, lambda *a, **k: None)
  try:  # one-time record of vLLM's weight tree (paths, shapes, dtypes, memory kinds) for rung (f)
    import json, os
    leaves = []
    for path, v in nnx.to_flat_state(ts._vllm_state()):
      x = v.value if hasattr(v, "value") else v
      leaves.append(["/".join(map(str, path)), list(x.shape), str(x.dtype), str(getattr(x.sharding, "memory_kind", None)),
                     str(getattr(x.sharding, "spec", None))])
    with open(os.path.join(os.path.dirname(events.path), "vllm_state_tree.json"), "w") as f:
      json.dump(leaves, f)
  except Exception as e:  # pylint: disable=broad-except
    events.log("vllm_tree_dump_failed", error=str(e)[:300])
  events.log("timeshare_installed", vllm_weights_GiB=round(_nbytes(ts._vllm_state()) / 2**30, 2))
  return ts
