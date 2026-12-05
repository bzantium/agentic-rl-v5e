# Notes

## Parked threads

Cut from the post on 2026-12-05 (fresh-reader rounds). Numbers the post still cites are in
docs/results.md; these cut ones live in the file named on each line:
- Donation as an alternative to splitting the base out of the step (forward 17.5 GiB temps, 1.1 GiB donated): results/probe/p4b_c2048.log (fwd) and results/raw/latest_probes/p2_p4b_c2048_results.txt (fwd_donate).
- Patch 0006: train micro-batches below one 8-game group (31 GiB of temporaries otherwise): archive/research-post/journal.md (U12).
- KV page size 128 vs 16: 13.6 to 11.1 ms per generated token, from the per-call fit in the 28-39 in-flight band only (2-5% apart in the other bands), one warm step each, max_num_seqs 32 against the main run's 64, and the allocator setting differed (pq_r1b with tcmalloc decommit, pq_r2 without): analysis/out/probe_calls.md (`python3 analysis/decode_overhead.py calls results/raw/pq_r1b results/raw/pq_r2`). Worth a proper run at 64.
- The recipe's published curve (~0.95 at step 100, read off results/reference/recipe_sample_train_curves_5d03937.png) against this run's 85.0% mean over steps 95-99 (docs/results.md).
- Base model 28.1% held-out (docs/results.md) vs 9.4% in the Google post (32 games on other boards).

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

## vLLM 0.34 vs 0.29 decode throughput (P3, offline log diff, 2026-12-03)

P3 tok/s (2,048 new tokens per request, two identical reps):

| concurrency | 0.29.0 | 0.34.0 | change |
|---:|---:|---:|---:|
| 1 | 122 | 119 | -2% |
| 8 | 732 | 677 | -7.5% |
| 16 | 1,088 | 981 | -10% |
| 24 | 734 | 688 | -6% |
| 32 | 890 | 824 | -7% |
| 64 | 1,281 | 1,145 | -11% |

Engine config from the logs is the same on both: max_num_seqs 64, max_num_batched_tokens 8192,
chunked prefill on, block_size 16, LBNHC KV layout, FLASH_ATTN on TPU, KV pool 321,344 tokens
(20,084 blocks; 0.34 reports it as "TPU KV cache size", same number), token paddings
16..8192, request paddings [8, 16, 32, 64], attention request padding [64], 41 precompiled
sampler variants each.

One difference, and it is mine: `max_model_len` was 12,544 in the 0.29 run and 16,384 in the 0.34
run (the probe batch passed 16384). With 16-token blocks that is 784 vs 1,024 page-table entries
per request, and the ragged paged attention kernel walks per-request page tables every decode
step, so the extra cost would scale with the number of requests: the pattern seen (gap grows with
concurrency). Not yet confirmed: the check is 0.34 at max_model_len 12,544 (and 0.29 at 16,384),
concurrency 16, about 20 min of chip time each including engine start. Also not visible in 0.34's
log: the "Using default RPA kernel" line 0.29 prints, so the kernel choice could differ; a jax
profile of one decode window at 16 requests would show it. Both pending a runtime.

**Confirmed (15:01 UTC, runtime agrl-v5e-a7):** vLLM 0.34 at max_model_len 12,544 gives 122.7 /
124.6 (c1), 732.9 / 733.5 (c8), 1,087.8 / 1,090.6 (c16) tok/s, the same as 0.29 at 12,544 (122,
732, 1,088). The gap was my probe's max_model_len (16,384), not the version; no regression, nothing
for docs/upstream.md. (results/raw/latest_probes/p3_u0.9_len12544.log once the run ends.) The
16,384 run does show that max_model_len alone costs up to about 10% of decode throughput at 16
requests, since the per-request page table walked every step grows with it.

For the post: rollout numbers come from the stack the main run uses (latest), with the recipe's
max_model_len (512 + 11,776 + 256 = 12,544); at most one line on this.

## Tunix vanilla rollout under the agentic learner (E1v, py-spy at 15:42 UTC)

Each agent turn is its own `generate` call with one prompt; with `max_concurrency` 24 the calls run
in parallel threads (8 seen in one dump), and every call builds its own sample state:
`Sampler.init_sample_state` -> `Gemma4.init_cache` allocates a fresh KV cache of batch 1 x
`cache_size` (512 + 11,776 + 256 = 12,544 tokens) per call (sampler.py:464, gemma4/model.py:955),
pads the prompt to a power of two (`left_pad_prompt_tokens`, utils.py:2612), and copies the result
back with `device_get` (sampler.py:1050). So there is no shared KV pool and no batching across
agents: concurrency is bounded by how many 12,544-token caches fit next to the shared weights, and
each call pays cache allocation and host round trips. gen_stats (events.py) measures the
resulting tok/s from the 8x8 run on.

## E3a' training stability and the dropped proposal A (repo note, not in the post)

E3a''s per-step win rate wobbles by about one binomial SE (analysis/stability.py: detrended SD /
SE at 64 games = 0.63-1.47 per decade), so single steps such as 56.2 % at 63 or 98.4 % at 71 are
sampling noise, not instability. pg_clipfrac is 0 and the IS ratio 1.000 at every step (one update
per rollout), grad_norm stays at 0.003-0.011, ||dA|| and ||dB|| at 0.021-0.025 per step, invalid
strikes at 0.00-0.06 per game and entropy drifts down slowly (0.32 at the start, 0.247 at 79).
The 10-step mean gained +17.2, +17.5, +7.9, +4.2, +1.9 and +0.5 points per decade to 72.2 % at
60-69, which looked like a plateau set by the update size, and proposal A (LoRA lr 1e-4 constant
from ckpt 60) was approved to test that. Then MA(70-79) rose to 78.3 % (+6.1) while the cosine
schedule was still lowering the lr (about 2e-5 and falling), which weakens the update-size
hypothesis, so A was dropped (owner, 2026-12-04 13:35 UTC) before it ran.

## Bench notes: allocators (b1, 2026-12-04)

The trainer runs (probes M1, R1-R4 and bench M4) preload gperftools tcmalloc through run.sh. From
post_e3ap_probes_b.sh on, they also run with TCMALLOC_AGGRESSIVE_DECOMMIT=true and
TCMALLOC_RELEASE_RATE=10 (pq_m1, pq_r1 and pq_r2 ran without them). M3 (RPA kernel) and M2 (engine
alone) run python directly on glibc malloc. So step and forward times are compared only within a
group: M2 variants against each other, M3 cases against each other, and probes and M4 against
each other. Times across the two allocator groups are not compared. The env variables are checked
by comparing M4 (M1's config plus host timing) against pq_m1's warm step.
