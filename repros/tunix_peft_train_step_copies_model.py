"""Repro: Tunix's PEFT train step writes the whole (frozen) model to new buffers every step.

PeftTrainer.jit_train_and_eval_step (tunix/sft/peft_trainer.py:677 at main 9fab907) jits the step
with nnx.jit(train_step, donate_argnames=("optimizer", "grad_accumulator")). nnx.jit returns every
variable of the module as an output; the module is not donated, so XLA allocates fresh output
buffers for the frozen base (and, on a real model, temporaries of about twice its size).
This prints XLA's memory analysis of the compiled step for a toy LoRA model with a 64 MiB frozen
weight, as Tunix builds it and with the module donated. Runs on CPU:
    JAX_PLATFORMS=cpu python repros/tunix_peft_train_step_copies_model.py
"""
import functools
import jax, jax.numpy as jnp, optax, qwix
from flax import nnx
from tunix.sft import peft_trainer

MiB = 2**20


class Toy(nnx.Module):
  def __init__(self, rngs):
    self.proj = nnx.Linear(4096, 4096, use_bias=False, rngs=rngs, param_dtype=jnp.float32)  # 64 MiB

  def __call__(self, x):
    return self.proj(x)


model = Toy(nnx.Rngs(0))
x = jnp.ones((2, 4096), jnp.float32)
model = qwix.apply_lora_to_model(model, qwix.LoraProvider(module_path=".*proj", rank=8, alpha=16.0),
                                 rngs=nnx.Rngs(1), x=x)


def loss_fn(model, x):
  return jnp.mean(model(x) ** 2)


cfg = peft_trainer.TrainingConfig(eval_every_n_steps=1000, max_steps=1)
trainer = peft_trainer.PeftTrainer(model, optax.sgd(1e-3), cfg).with_loss_fn(loss_fn)
trainer = trainer.with_gen_model_input_fn(lambda b: {"x": b["x"]})


def analyze(step_fn, label):
  jitted = step_fn.func if isinstance(step_fn, functools.partial) else step_fn
  args = step_fn.args if isinstance(step_fn, functools.partial) else ()
  comp = jitted.lower(*args, {"x": x}, jnp.array(True)).compile()
  ma = comp.memory_analysis()
  print(f"{label}: frozen weight 64 MiB | output {ma.output_size_in_bytes / MiB:.1f} MiB, "
        f"aliased {ma.alias_size_in_bytes / MiB:.1f} MiB, temp {ma.temp_size_in_bytes / MiB:.1f} MiB")


train_step, _ = trainer.jit_train_and_eval_step()
analyze(train_step, "Tunix as is")

trainer.clear_jit_cache()
_orig = peft_trainer.nnx.jit
peft_trainer.nnx.jit = lambda f, **kw: _orig(f, **{**kw, "donate_argnames": ("model",) + tuple(kw.get("donate_argnames", ()))})
train_step, _ = trainer.jit_train_and_eval_step()
analyze(train_step, "module donated")
# Expected on main 9fab907: "as is" outputs about 64 MiB with 0 MiB aliased; donated aliases it.
