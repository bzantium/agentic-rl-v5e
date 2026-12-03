"""A Tunix PeftTrainer train step that never rewrites the frozen base.

Tunix jits the step with nnx.jit over the whole module (tunix/sft/peft_trainer.py:677 at main
9fab907), so every module variable is an output: without donation the frozen base is copied each
step (docs/upstream.md U6); with donation (`--donate_model 1`) it is aliased, but the arrays are
replaced, which breaks anything else holding them (a rollout engine sharing the weights).

Here the step is a jax.jit over split states: (frozen base, everything else of model, optimizer
and grad accumulator). The frozen state is an input only, so its arrays stay the same objects
for the whole run and can be shared with a rollout engine; the rest is donated and written back.
"""
import jax
from flax import nnx

FROZEN = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))


class _JittedLike:
  """Looks like the partial Tunix returns: callable(inputs, is_update_step), and
  `.func.jitted_fn._cache_size()` for its compile-cache log line."""

  def __init__(self, call, jitted):
    self._call = call
    self.func = type("F", (), {"jitted_fn": jitted})()

  def __call__(self, *a, **k):
    return self._call(*a, **k)


def install(peft_trainer_module, events=None):
  cls = peft_trainer_module.PeftTrainer
  orig = cls.jit_train_and_eval_step

  def jit_train_and_eval_step(self, skip_jit=False, cache_nnx_graph=False):
    if skip_jit:
      return orig(self, skip_jit, cache_nnx_graph)
    if getattr(self, "_split_step", None) is None:
      orig(self, False, cache_nnx_graph)  # shards the optimizer as Tunix does
      train_step = self.create_train_step_fn()
      eval_fn = self.create_eval_step_fn()
      model, opt, acc = self.model, self.optimizer, self.grad_accumulator
      gm, _, _ = nnx.split(model, FROZEN, ...)
      go, _ = nnx.split(opt)
      ga, _ = nnx.split(acc)

      def pure(frozen, m_rest, o_st, a_st, inputs, is_update_step):
        m = nnx.merge(gm, frozen, m_rest)
        o = nnx.merge(go, o_st)
        a = nnx.merge(ga, a_st)
        out = train_step(m, o, a, inputs, is_update_step)
        _, _, m_rest2 = nnx.split(m, FROZEN, ...)
        return out, m_rest2, nnx.state(o), nnx.state(a)

      jitted = jax.jit(pure, donate_argnums=(1, 2, 3))

      def call(inputs, is_update_step):
        frozen = nnx.state(model, FROZEN)
        m_rest = nnx.state(model, nnx.Not(FROZEN))
        out, m_rest2, o_st2, a_st2 = jitted(frozen, m_rest, nnx.state(opt), nnx.state(acc),
                                            inputs, is_update_step)
        nnx.update(model, m_rest2)
        nnx.update(opt, o_st2)
        nnx.update(acc, a_st2)
        return out

      # Tunix's eval step has the same problem (nnx.jit, nothing donated: 18.08 GB of temporaries
      # in run e1v_vanilla_shared); here it reads the states and returns only the loss and aux.
      def pure_eval(frozen, m_rest, inputs):
        return eval_fn(nnx.merge(gm, frozen, m_rest), inputs)

      jitted_eval = jax.jit(pure_eval)

      def call_eval(inputs):
        return jitted_eval(nnx.state(model, FROZEN), nnx.state(model, nnx.Not(FROZEN)), inputs)

      self._split_step = (_JittedLike(call, jitted), _JittedLike(call_eval, jitted_eval))
      if events is not None:
        events.log("train_step_split_installed")
    return self._split_step

  cls.jit_train_and_eval_step = jit_train_and_eval_step
  orig_clear = cls.clear_jit_cache

  def clear_jit_cache(self):
    self._split_step = None
    return orig_clear(self)
  cls.clear_jit_cache = clear_jit_cache
