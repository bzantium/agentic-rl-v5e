"""rl/fp32_master.py on CPU with a toy bf16 model + qwix LoRA, through Tunix's rl Trainer:
  1. plain AdamW at lr 3e-6 leaves bf16 LoRA A unchanged (the E3a bug); with_fp32_master moves the
     fp32 copy by ~lr per step and the bf16 A follows it (model == round(master));
  2. the model stays bf16 (params and forward output), so the shared-weights rollout sees the same
     dtypes as before;
  3. a checkpoint saved mid-run restores the fp32 master and Adam moments exactly (resume);
  4. a step taken after the restore equals the step the original trainer takes.
run: JAX_PLATFORMS=cpu python tests/fp32_master_test.py   (rl/ on PYTHONPATH)
"""
import os
import sys
import tempfile

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from orbax import checkpoint as ocp
import qwix
from tunix.rl import trainer as rl_trainer
from tunix.sft import peft_trainer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rl"))
import fp32_master  # pylint: disable=g-import-not-at-top

LR = 3e-6


class Toy(nnx.Module):

  def __init__(self, rngs):
    self.l1 = nnx.Linear(64, 64, rngs=rngs, param_dtype=jnp.bfloat16, dtype=jnp.bfloat16)
    self.l2 = nnx.Linear(64, 8, rngs=rngs, param_dtype=jnp.bfloat16, dtype=jnp.bfloat16)

  def __call__(self, x):
    return self.l2(nnx.relu(self.l1(x)))


def lora_model():
  base = Toy(nnx.Rngs(0))
  provider = qwix.LoraProvider(module_path=".*l1|.*l2", rank=4, alpha=8.0)
  return qwix.apply_lora_to_model(base, provider, jnp.ones((1, 64), jnp.bfloat16),
                                  rngs=nnx.Rngs(1))


def tx(master):
  t = optax.chain(optax.clip_by_global_norm(1.0),
                  optax.adamw(LR, b1=0.9, b2=0.95, weight_decay=0.0))
  return fp32_master.with_fp32_master(t) if master else t


def lora_a(m):
  return {jax.tree_util.keystr(p): np.asarray(x, np.float32) for p, x in
          jax.tree_util.tree_leaves_with_path(nnx.state(m, nnx.LoRAParam))
          if "lora_a" in jax.tree_util.keystr(p)}


def grads_like(m, seed):
  st = nnx.state(m, nnx.LoRAParam)
  leaves, tree = jax.tree.flatten(st)
  rng = np.random.default_rng(seed)
  return jax.tree.unflatten(tree, [jnp.asarray(rng.normal(size=x.shape), x.dtype) for x in leaves])


def make_trainer(d, master):
  cfg = peft_trainer.TrainingConfig(
      eval_every_n_steps=1000, max_steps=100, checkpoint_root_directory=d,
      checkpointing_options=ocp.CheckpointManagerOptions(save_interval_steps=1, max_to_keep=3))
  return rl_trainer.Trainer(lora_model(), tx(master), cfg,
                            custom_checkpoint_metadata_fn=lambda: {"global_step": 3})


def main():
  # 1 + 2: 20 updates at lr 3e-6
  for master in (False, True):
    t = make_trainer(tempfile.mkdtemp(), master)
    a0 = lora_a(t.model)
    for i in range(20):
      t.optimizer.update(t.model, grads_like(t.model, i))
    a1 = lora_a(t.model)
    moved = max(float(np.abs(a1[k] - a0[k]).max()) for k in a0)
    frac = (sum(int((a1[k] != a0[k]).sum()) for k in a0) / sum(a0[k].size for k in a0))
    leaves = jax.tree.leaves(nnx.state(t.model, nnx.LoRAParam))
    assert all(x.dtype == jnp.bfloat16 for x in leaves)
    out = t.model(jnp.ones((2, 64), jnp.bfloat16))
    assert out.dtype == jnp.bfloat16, out.dtype
    if not master:
      # nearly every A update rounds away (only entries near 0 can move)
      assert frac < 0.05, frac
      print(f"fp32_master_test: plain bf16 AdamW, 20 steps at lr {LR}: {frac:.1%} of LoRA A "
            f"entries changed (max {moved:.1e})")
    else:
      mstate = t.optimizer.opt_state[0]
      m_leaves = jax.tree.leaves(mstate)
      assert all(x.dtype == jnp.float32 for x in m_leaves)
      # model == master rounded to bf16
      for p, m in zip(leaves, m_leaves):
        np.testing.assert_array_equal(np.asarray(p), np.asarray(m.astype(jnp.bfloat16)))
      inner = jax.tree.leaves(t.optimizer.opt_state[1])
      assert all(x.dtype == jnp.float32 for x in inner if hasattr(x, "dtype") and x.ndim > 0)
      m_a = [m for (pth, m) in jax.tree_util.tree_leaves_with_path(mstate)
             if "lora_a" in jax.tree_util.keystr(pth)]
      a_init = [jnp.asarray(a0[k]) for k in sorted(a0)]
      mv = max(float(jnp.abs(m - a).max()) for m, a in zip(m_a, a_init))
      assert 10 * LR < mv < 30 * LR, mv
      norms = fp32_master.update_norms(t.optimizer)
      assert norms["lora_a_update_norm"] > 0 and norms["lora_b_update_norm"] > 0, norms
      # the bf16 copy only changes once the fp32 copy crosses a bf16 rounding boundary
      print(f"fp32_master_test: last update norms {norms}; {frac:.1%} of bf16 A entries changed")
      print(f"fp32_master_test: fp32 master, 20 steps: master A moved up to {mv:.2e} "
            f"(~lr x steps), bf16 A moved {moved:.2e}, model == round(master), forward bf16")

  # 2b: every optimizer-state leaf is a distinct buffer (the train step donates the state)
  t = make_trainer(tempfile.mkdtemp(), True)
  ptrs = [x.unsafe_buffer_pointer() for x in jax.tree.leaves(nnx.state(t.optimizer))
          if isinstance(x, jax.Array)]
  assert len(ptrs) == len(set(ptrs)), (len(ptrs), len(set(ptrs)))
  donate = jax.jit(lambda s: jax.tree.map(lambda x: x + 0, s), donate_argnums=0)
  donate(jax.tree.map(lambda x: x, jax.tree.leaves(nnx.state(t.optimizer))))
  print(f"fp32_master_test: {len(ptrs)} optimizer-state buffers, all distinct; donation ok")

  # 3 + 4: save at step 3, restore, compare state and the next step
  d = tempfile.mkdtemp()
  t = make_trainer(d, True)
  for i in range(3):
    t.optimizer.update(t.model, grads_like(t.model, i))
  t.checkpoint_manager.save(3, t.model, t.optimizer, save_only_lora_params=True, force=True,
                            custom_metadata=t.custom_checkpoint_metadata())
  t.checkpoint_manager.wait()
  r = make_trainer(d, True)
  assert r.train_steps == 3 and r.restored_global_step() == 3
  same = lambda x, y: np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
  jax.tree.map(same, nnx.state(r.optimizer), nnx.state(t.optimizer))
  jax.tree.map(same, nnx.state(r.model, nnx.LoRAParam), nnx.state(t.model, nnx.LoRAParam))
  t.optimizer.update(t.model, grads_like(t.model, 99))
  r.optimizer.update(r.model, grads_like(r.model, 99))
  jax.tree.map(same, nnx.state(r.model, nnx.LoRAParam), nnx.state(t.model, nnx.LoRAParam))
  print("fp32_master_test: resume restores the fp32 master and Adam state exactly; next step equal")
  print("fp32_master_test: all passed")


if __name__ == "__main__":
  main()
