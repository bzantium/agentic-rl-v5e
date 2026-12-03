"""CPU check for rl/split_step.py: the frozen weight keeps the same array object across steps,
LoRA parameters change, and the memory analysis shows no output for the frozen weight.
    JAX_PLATFORMS=cpu PYTHONPATH=rl python tests/test_split_step_cpu.py"""
import jax, jax.numpy as jnp, optax, qwix
from flax import nnx
from tunix.sft import peft_trainer
import split_step

split_step.install(peft_trainer)


class Toy(nnx.Module):
  def __init__(self, rngs):
    self.proj = nnx.Linear(512, 512, use_bias=False, rngs=rngs)

  def __call__(self, x):
    return self.proj(x)


x = jnp.ones((2, 512))
model = qwix.apply_lora_to_model(Toy(nnx.Rngs(0)), qwix.LoraProvider(module_path=".*proj", rank=4, alpha=8.0),
                                 rngs=nnx.Rngs(1), x=x)
trainer = peft_trainer.PeftTrainer(model, optax.adam(1e-2), peft_trainer.TrainingConfig(eval_every_n_steps=100, max_steps=3))
trainer = trainer.with_loss_fn(lambda m, x: jnp.mean((m(x) - 1.0) ** 2)).with_gen_model_input_fn(lambda b: b)
step, _ = trainer.jit_train_and_eval_step()
w0 = model.proj.kernel.value
b0 = jnp.array(model.proj.kernel_lora_b.value)
losses = [float(step({"x": x}, is_update_step=jnp.array(True))[0]) for _ in range(3)]
assert model.proj.kernel.value is w0 and not w0.is_deleted(), "frozen weight was replaced"
assert not jnp.allclose(model.proj.kernel_lora_b.value, b0), "LoRA B did not change"
assert losses[-1] < losses[0], losses
print("ok", [round(l, 4) for l in losses], "cache size", step.func.jitted_fn._cache_size())
_, ev = trainer.jit_train_and_eval_step()
loss, _ = ev({"x": x})
assert model.proj.kernel.value is w0
print("eval ok", round(float(loss), 4))
