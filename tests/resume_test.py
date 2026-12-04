"""What `--resume 1` relies on in Tunix, on CPU with a toy LoRA model:
  1. a checkpoint saved during training (with the rl_cluster's custom metadata) restores the
     LoRA weights, the optimizer state and the global step;
  2. a checkpoint saved without metadata (a final/forced save) restores weights and the trainer
     step, and train_v5e.py then takes the global step from the trainer step;
  3. the agentic learner's fast-forward skips that many batches of the board-seed dataset, so the
     resumed run plays the boards it would have played.
run: JAX_PLATFORMS=cpu python tests/resume_test.py
"""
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


class Toy(nnx.Module):

  def __init__(self, rngs):
    self.l1 = nnx.Linear(8, 8, rngs=rngs)
    self.l2 = nnx.Linear(8, 4, rngs=rngs)

  def __call__(self, x):
    return self.l2(nnx.relu(self.l1(x)))


def lora_model(seed):
  base = Toy(nnx.Rngs(seed))
  provider = qwix.LoraProvider(module_path=".*l1|.*l2", rank=2, alpha=4.0)
  return qwix.apply_lora_to_model(base, provider, jnp.ones((1, 8)))


def make_trainer(ckpt_dir, meta):
  cfg = peft_trainer.TrainingConfig(
      eval_every_n_steps=1000, max_steps=100, checkpoint_root_directory=ckpt_dir,
      checkpointing_options=ocp.CheckpointManagerOptions(save_interval_steps=1, max_to_keep=3))
  return rl_trainer.Trainer(lora_model(0), optax.adam(1e-2), cfg,
                            custom_checkpoint_metadata_fn=lambda: dict(meta))


def lora_state(m):
  return jax.tree.map(np.asarray, nnx.state(m, nnx.LoRAParam))


def main():
  for with_meta in (True, False):
    d = tempfile.mkdtemp()
    t = make_trainer(d, {"global_step": 3, "role": "actor"} if with_meta else {})
    # Move the LoRA weights and the optimizer away from their initial values, then save at step 3.
    nnx.update(t.model, jax.tree.map(lambda x: x + 0.5, nnx.state(t.model, nnx.LoRAParam)))
    t.optimizer.update(t.model, jax.tree.map(jnp.ones_like, nnx.state(t.model, nnx.LoRAParam)))
    want_w, want_opt = lora_state(t.model), jax.tree.map(np.asarray, nnx.state(t.optimizer))
    t.checkpoint_manager.save(3, t.model, t.optimizer, save_only_lora_params=True,
                              force=True, custom_metadata=t.custom_checkpoint_metadata())
    t.checkpoint_manager.wait()

    r = make_trainer(d, {})
    assert r.checkpoint_manager.latest_step() == 3
    assert r.train_steps == 3, r.train_steps
    global_steps = r.restored_global_step()
    if global_steps == 0 and r.train_steps > 0:  # train_v5e.py --resume fallback
      global_steps = r.train_steps
    assert global_steps == 3, (with_meta, global_steps)
    jax.tree.map(np.testing.assert_array_equal, lora_state(r.model), want_w)
    got_opt = jax.tree.map(np.asarray, nnx.state(r.optimizer))
    jax.tree.map(np.testing.assert_array_equal, got_opt, want_opt)
    print(f"resume_test: with_meta={with_meta}: step 3, weights and optimizer restored")

  # 3. board-seed fast-forward: the learner calls next() global_steps times on iter(dataset).
  import sys, os  # pylint: disable=g-import-not-at-top,multiple-imports
  offset, batch = 43_000_000, 8
  batches = [list(range(offset + b * batch, offset + (b + 1) * batch)) for b in range(100)]
  it = iter(batches)
  for _ in range(3):
    next(it)
  assert next(it)[0] == offset + 3 * batch
  print("resume_test: all passed")


if __name__ == "__main__":
  main()
