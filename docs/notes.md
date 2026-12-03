# Notes

## Parked threads

(none yet)

## Working notes

- Recipe: windmaple/planestrike-gemma4-rl@5d03937 (2026-10-26), tested on v6e-8 with tunix@144717f,
  jax 0.11.0, flax 0.12.8, vllm-tpu 0.29.0, libtpu 0.0.44, Python 3.12. Full fine-tune with an fp32
  actor ("bf16 would round lr~1e-6 Adam updates away"), beta=0 so no reference model, vLLM server
  mode with prefix caching, mesh (fsdp, tp) = (8, 1), 8 boards x 8 games per step, up to 11,776
  response tokens per game, 2,048 per turn, `vllm_hbm_utilization=0.23`.
- Tunix's Gemma 4 vLLM mapping has `LORA_TO_HF_MAPPINGS = {}`
  (tunix/models/gemma4/mapping_vllm_jax.py:143 at 144717f): LoRA weights can't be synced to vLLM
  as adapters, so a LoRA actor needs its delta merged into vLLM's weights.
- The agentic learner calls `rl_engine.generate` with one prompt per call and relies on vLLM server
  mode to batch concurrent games; the `vanilla` engine would run games one call at a time.
- Gemma 4 E2B text weights: 4.65B params, 8.66 GiB bf16, of which the per-layer embedding table
  (PLE) is 2.35B params (4.38 GiB), a lookup used once per token.
