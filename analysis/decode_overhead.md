# Decode overhead in the vanilla_v2 rollout (Gemma 4 E2B, bf16, TPU v5e-1)

Analysis only, no chip time. Sources: the E3a / E3a' / spd_v2 run logs in
`.cache/runs_mirror/agrl-v5e-a7/`, the 06:06 xprof capture of E3a' step 5, the compiled
executables in the persistent JAX cache (`.cache/jax_cache_mirror/`), the engine source on
`tunix-v5e` branch `v5e-fixes`, and the Tokamax 0.0.18.dev20261116 wheel (the version on the
runtime). Every number below is reproduced by `analysis/decode_overhead.py` (subcommands `calls`,
`floor`, `hlo`) unless it is marked as an estimate.

## 1. Summary

1. **The profile has no device data.** The 4 s capture at 06:06 is pure compilation: 5.0M Python
   events on one thread, all Pallas/MLIR lowering (`lowering.py:4723 _cond_lowering_rule`,
   `mlir.py:2361 _emit_cached_call`), and the xplane holds no TPU plane (planes: `/host:CPU`,
   `#Chip0 Host Interface`, `#Chip0 Misc`, `Megascale Trace`, `Task Environment`). No op timing
   can come from it. What follows rests on per-call timing in the logs, the earlier P6 engine
   benchmark, and the optimized HLO of the executables that ran.
2. **The per-forward cost is lower than 19.8 / 12.8 ms. A per-turn latency was mixed into
   those figures.** Fitting `wall = latency + ms_per_token x gen_tokens` per call gives
   **17.3 ms per forward + 0.61 s per turn** at 28-39 calls in flight, and **10.9 ms + 0.30 s** at
   1-8 calls in flight (table 2). The 19.8 / 12.8 figures are ratios of means, so they include the
   0.3-0.6 s each turn spends waiting for the pipeline.
3. **The bandwidth floor is about 8.3 ms, not 6.6 ms.** `step_breakdown.py:37-38` counts KV reads
   for the 15 layers that own a cache. But the 20 KV-shared layers also run attention over their
   lender's cache (`gemma4/model.py:785-794`), so 35 layers read KV. The kernel also reads in
   512-token blocks. At 30 in flight: weights 5.6 ms + KV 2.20 GB = 2.7 ms, so 8.3 ms. The
   measured 17.3 ms is 48% of that floor. At 1-8 in flight the floor is 6.3 ms and 10.9 ms is
   58% of it.
4. **Where the 17.3 ms goes (estimate, no device trace):** weights about 6.5-7 ms. Paged attention
   about 5-5.5 ms, at about 1.9 us per (sequence, 512-token KV block) task, which looks bound by the
   DMA per 16-token page. A fixed 1.5-2.5 ms per forward for 70 attention kernel launches + 8
   schedule kernels + about 1,000 fusions + sampling. Prefill steps, amortized, about 0.4 ms. An
   unexplained 2.5-3.5 ms that grows with the turn rate (table 4).
5. **No KV copies and no hidden syncs.** The KV pool is updated in place in all three compiled
   programs. The decode loop really runs 8 forwards per dispatch (1 mixed step + a 7-step `scan`).
   It syncs with the host once per 8 forwards, and the engine pipelines one step ahead. Stop
   tokens are checked on the host after the 8 steps, which wastes 4.3% of the computed token slots.
6. **Top fixes (section 7):**
   - KV page size 16 to 128: about -2 to -4 ms per forward. It is a config value and changes
     results in the last bits only.
   - `v2_max_num_seqs` 64 to 32, equal to `max_concurrency`: -0.3 to -1.2 ms. A flag only; the
     sampling RNG stream changes.
   - Skip the empty MIXED attention kernel in decode-only forwards: -0.3 to -1.0 ms. Exact, but
     an upstream Tokamax/Tunix change.

## 2. Per-forward time and per-turn latency, from the call logs

Each line of `gen_calls.jsonl` is one turn: `t0`, `t1`, `gen_tokens`, calls in flight at start and
end. I fit wall time against generated tokens over the warm steps. The fit is done separately for
each band of calls in flight (both ends inside the band). The slope is the forward time, since one
forward yields one token per row. The intercept is the per-turn latency.

Table 2. `python3 analysis/decode_overhead.py calls <run dirs>`

| run | calls in flight | n calls | ms per token (= per forward) | latency per turn (s) |
|---|---|---|---|---|
| e3a_v2 | 28-39 | 10,390 | 17.3 | 0.61 |
| e3a_v2 | 16-27 | 1,843 | 16.8 | 0.46 |
| e3a_v2 | 9-15 | 486 | 13.7 | 0.37 |
| e3a_v2 | 1-8 | 416 | 10.9 | 0.30 |
| e3ap_v2 | 28-39 | 12,502 | 17.0 | 0.60 |
| e3ap_v2 | 1-8 | 417 | 10.6 | 0.34 |
| spd_v2_c32_b4096 | 28-39 | 1,005 | 17.3 | 0.61 |
| spd_v2_c48_b4096 | 40-55 | 896 | 20.9 | 1.68 |

The per-turn latency is 0.61 s at full load, about 35 forwards. It has two parts:

- **The pipeline.** A finished request comes back only after the next engine step has already
  launched (`engine.py:289-305`: step N+1 is dispatched, then step N is consumed). The agent's
  next turn is submitted after that, so it joins step N+3 at the earliest. That is 2 engine steps
  = 16 forwards, about 0.28 s.
- **The rest.** Rounding to the 8-token chunk (about 3.5 forwards), the turn's prefill, and the
  host-side agent work.

Over a call of 264 tokens (the mean), the latency is about 12% of the call's wall time.

Calls in flight count turns in that latency phase too, so about 27 of 30 rows decode at once.
Engine counters confirm the waste is small: decode schedulings x 8 = 3.76M slots for 3.71M
generated tokens. Adding the prefill entries gives 1.043 slots per token, so post-EOS waste is
4.3% (kv_stats over E3a warm steps).

## 3. HBM floor with all attention layers counted

Gemma 4 E2B has 35 layers, every fifth one global. Layers 0-14 own KV (3 global, 12 sliding).
Layers 15-34 reuse a lender's cache, but each still runs attention over it (`update_kv_cache=lender
== i` only skips the write). So each forward reads KV in 7 global layers (1 KV head x 512) and 28
sliding layers (1 KV head x 256, window 512).

The RPA kernel works in 512-token KV blocks (`pallas_mosaic_tpu.py:177`). For a sliding layer the
first block starts at `(p - 511) // 512` (`schedule.py:711`), so it loads 512-1,023 tokens (mean
about 768) for a 512-token window.

Table 3. `python3 analysis/decode_overhead.py floor` (weights 4.60 GB = 5.61 ms at 819 GB/s)

| case | seqs | ctx | KV GB, 15 layers (step_breakdown's model) | KV GB, 35 layers, exact | KV GB, 35 layers, 512 blocks | floor ms |
|---|---|---|---|---|---|---|
| E3a, 28-39 in flight | 30 | 3,316 | 0.80 | 1.87 | 2.20 | 8.3 |
| E3a, 1-8 in flight | 5 | 5,745 | 0.21 | 0.49 | 0.54 | 6.3 |
| P6 c24 (EOS ignored) | 24 | ~1,500 | 0.37 | 0.87 | 1.13 | 7.0 |
| P6 c64 | 64 | ~1,500 | 0.99 | 2.32 | 3.02 | 9.3 |

Measured against the floor, E3a reaches 48% at 30 in flight (8.3 / 17.3) and 58% at 1-8 in flight
(6.3 / 10.9).

## 4. What runs on the device per forward (compiled HLO)

The persistent JAX cache holds the executables that ran. Each is a zlib-compressed TPU executable
with the optimized `HloModuleProto` inside, which `decode_overhead.py hlo` walks without
dependencies. The E3a entry is `jit__decode_loop_fn-75adcfa7...`: 18,204-page pool, page tables
`s32[64,769]`, LoRA r16. Its scan body is one decode forward:

Table 4a. Decode-loop body (one forward), E3a config vs the no-LoRA P6 build

| item | E3a (LoRA r16) | P6 no LoRA (`5e364a4c`) | note |
|---|---|---|---|
| fusions | 1,011 | 769 | LoRA adds 242 |
| fusions containing a dot | 417 | 192 | |
| RPA decode kernels (`RPAd-snh-p16-b8-q1-k512[-sw512]`) | 35 | 35 | 28 sliding + 7 global |
| RPA mixed kernels (`RPAm-snh-p16-b2-q128-k512[-sw512]`) | 35 | 35 | launched although the loop is decode-only |
| `rpa_metadata_schedule` kernels | 8 | 8 | |
| async weight prefetches (copy-start, MSA slices) | 1,070 + 288 | 488 + 136 | HBM to VMEM, not HBM copies |
| copies of a KV-pool-sized array | 0 | 0 | pool updated in place (RPA `output_to_operand_aliasing`) |
| rows (tokens) per forward | 64 | 64 | `max_num_seqs`, not the 32 games in flight |
| vocab-sized arrays | `f32[64,262144]` logits + one relayout copy `f32[8,8,1024,256]` | same | sampling |

The model step executable (`jit__model_step_fn-f668e8fa...`, 1-token bucket) has the same 70 RPA
and 8 schedule kernels and no KV-sized copy either.

Per component:

| component | what the code does | cost per forward (estimate unless noted) |
|---|---|---|
| matmuls (q/k/v/o, MLP, PLE gate/proj, LoRA, tied LM head) | 417 dot fusions at M = 64 rows; 4.60 GB of weights | 5.6 ms floor; about 6.5-7 ms at a realistic 80-85% of bandwidth |
| paged attention | 35 real RPAd calls; one 16 KB (sliding) or 32 KB (global) DMA per 16-token page (`schedule.py:579-592`), 32 DMAs per 512-token task | P6 slope: 0.143 ms per sequence at ctx ~1,500, about 77 tasks per sequence, so **about 1.9 us per task**. E3a ctx 3,316 gives about 105 tasks, so 0.195 ms per sequence and **about 5.3 ms at 27 decoding rows** |
| empty MIXED kernels | 35 RPAm calls with distribution `[n, n, n]` (`model_runner.py:807`); Tokamax always runs DECODE then MIXED (`wrapper.py:828-832`); each call prefetches the `s32[64x769]` page table (197 KB) into SMEM (`kernel.py:1039`) and zeroes its VMEM buffers (`kernel.py:935`) | part of the fixed cost below; per-call cost unknown |
| fixed per forward (kernel launches, schedule kernels, fusion overhead, page-table prefetch into SMEM for 78 calls) | | P6 intercept 8.2-8.6 ms minus weights at about 6.5 gives **about 1.5-2.5 ms**. LoRA's 242 extra fusions cost 0.2-0.3 ms in P6 (c64 3,623 vs 3,664 tok/s; c24 2,006 vs 2,051), so about 1 us per small fusion |
| sampling | `top_k=0, top_p=1`, so the unconstrained hierarchical path (`model_runner.py:305-313`) on 64 rows: f32 softcapped logits 67 MB, one 67 MB relayout copy, max and exp-sum passes | about 335 MB of traffic, so **about 0.4 ms** |
| PLE lookup | gather of 64 rows x 8,960 from the 4.7 GB table (1.1 MB); the PLE projection `bf16[1536,8960]` is re-scaled and written each forward (27.5 MB) | **< 0.1 ms** (device gather benchmark: 0.18 ms per standalone call at 64 rows, dispatch included) |
| KV writes | inside the RPAd kernel, 1 token per row per owning layer | negligible |
| prefill (mixed) steps | 0.87 prefill entries per engine step (14,085 prefills over 16k steps), about 123 new tokens each after the prefix hit; the step's token buffer is padded to the next power of 2 (`engine.py:449-455`), so about 150 tokens become 256 | about +4-5 ms per mixed step (matmul compute at 256 rows + prefill attention over a 5k prefix), **about 0.4 ms per forward** amortized |

Budget at 28-39 in flight (measured total 17.3 ms):

| part | ms |
|---|---|
| weights (matmuls) | 6.5-7.0 |
| attention (35 RPAd) | about 5.3 |
| fixed per forward (launches, empty RPAm, schedule, SMEM page tables, sampling) | 1.5-2.5 |
| prefill steps, amortized | about 0.4 |
| **unexplained** | **about 2.5-3.5** |

At 1-8 in flight the same model gives weights 6.5-7, attention about 1.1, fixed 1.5-2.5, prefill
about 0.2, leaving about 1 ms unexplained out of 10.9. **The answer to "why 10.9 ms at 4 in
flight":** reading 4.6 GB of weights (about 6.5 ms) plus about 2 ms of per-forward kernel and launch
overhead, which does not depend on the number of sequences. Per-sequence attention is only about
1 ms at 4-5 rows. The RPA kernel packs (sequence, KV block) tasks densely in batches of 8
(`schedule.py:558`) and visits only the scheduled sequences. There is no per-padding-row work in
attention.

The unexplained part grows with load: about 1 ms at 1-8 in flight (about 1.3 turns per second)
and about 3 ms at 28-39 (about 5 turns per second). So it tracks turn arrivals. Two candidates,
which a device trace would tell apart:

- **The prefill steps cost more than modelled.** For example, the MIXED kernel's prefill path
  over long prefixes may be slow at page size 16.
- **Host gaps.** The engine is only one step deep. Host work per engine step must fit in about
  140 ms: scheduling, `prepare_batch` building 15 page tables of 64 x 769 in Python
  (`dp_coordinator.py:298-337`), the agent's per-turn chat templating and tokenization of the
  whole game, GC and the GIL. Any overrun idles the chip.

## 5. Host side: syncs, multi-step, stop tokens

| question | answer, with source |
|---|---|
| Host syncs inside the decode loop | One `jax.device_get` per engine step (`engine.py:311`), i.e. per 8 forwards. Tokens and logprobs are already copying to host by then (`copy_to_host_async`, `engine.py:367-371`). No `.item()` or `block_until_ready` in the loop. `int(np.sum(distribution))` (`model_runner.py:917, 950`) runs on host numpy, not device arrays. |
| Does multi-step 8 run 8 forwards per dispatch? | Yes. `execute_step` dispatches the mixed model step (`model_runner.py:934`), then a 7-step `lax.scan` (`model_runner.py:855-860, 959`), with no host round trip in between. The engine launches step N+1 before blocking on step N (`engine.py:289-305`), so the device queue holds one extra step. |
| Stop tokens | Checked on the host after the 8 steps (`dp_coordinator.py:238-243`). A row that hits EOS still runs to the end of its chunk, plus the step already launched. Measured waste: 4.3% of slots. |
| Detokenization | Not in the engine loop. The sampler decodes the text after the request finishes (`sampler.py` `_to_sampling_response`). |
| Prefix-cache bookkeeping | Host Python per scheduled request per step: `sync_request_state` hashes the new full pages (`kv_cache_manager.py:219-251`). A new request hashes about 312 pages and looks up its prefix. `get_page_idxs` walks every page of each request (`single_type_kv_cache_manager.py:107-145`). This runs inside the one-step pipeline window, so it costs device time only if a step's host work exceeds about 140 ms (not measured). |
| Scheduler decisions | Host only, every 8 forwards (`scheduler.py:98-139`); no device dependency. |
| Host-bound evidence | P6 (single turn, 64 rows): scheduler steps 1, 8 and 32 gave the same tok/s (3,678 / 3,660 / 3,665 at c64; journal 17:11-17:56). So the engine is device-bound there. E3a adds per-turn agent work, which is the open question in section 4. |

## 6. Recompiles and padding

| item | effect |
|---|---|
| Decode loop rows = `max_num_seqs` = 64 (`model_runner.py:765, 831`) while `max_concurrency` = 32 | Matmuls at M = 64 cost about the same as M = 32 (weight-bound). Sampling and LM-head output traffic double (about 0.2 ms). Every RPA call prefetches a 64 x 769 page table (197 KB) into SMEM, 78 times per forward. |
| Page tables padded to `max_pages_per_seq` = 769 (`dp_coordinator.py:81-84, 301-306`) | The scalar-prefetch size does not depend on context length. tpu-inference sizes these tables to stay under half of the 1 MiB SMEM (`flash_attn.py:109-120` in tpu-inference). |
| Token buffer padded to the next power of 2, capped at 4,096 (`engine.py:449-455`) | Mixed steps of about 150 tokens run as 256 tokens. |
| 512-token KV blocks | Sliding layers load about 768 tokens per 512-token window. Global layers round up to the block. |
| Recompiles in warm steps | None seen. Fixed KV size (patch 0005) keeps the cache keys stable, and the 12 model-step buckets plus the decode loop are compiled in step 0. A Tunix source patch moves HLO source lines and misses every cache entry (journal, step-5 resume). The 06:06 trace caught exactly such a lowering. |

## 7. Fixes, ranked

The rollout is about 274 s per step and decode-bound. **1 ms per forward is about 5.8% of decode,
or about 15 s per step.** "Exact" means the same tokens for the same seed. "Same distribution"
means a different RNG stream or bf16 rounding, not a change to the sampling or the model.

| # | fix | how | est. ms per forward saved (at 28-39 in flight) | results |
|---|---|---|---|---|
| 1 | KV page size 16 to 128 (or 64) | `rollout_vanilla_v2_kv_cache_page_size` already exists (`common/configs.py:288`); the trainer needs a flag. Recompile once. | **-2 to -4**. Attention: 4 DMAs per 512-token task instead of 32, so sliding tasks are byte-bound (about 0.75 us) instead of issue-bound (about 1.9 us), about -2 ms. Page tables 8x smaller (25 KB per RPA call), so less SMEM prefetch, -0 to -1.5 ms. tpu-inference notes that small pages spill scalar registers and run slower (`flash_attn.py:127-130`). | Same distribution. Attention math and the 512-token block partition are unchanged. Prefix hits round down to 128 tokens, so about 56 more tokens per turn are re-prefilled, and their KV comes from the prefill path rather than the decode path (last-bit bf16 differences). |
| 2 | `--v2_max_num_seqs 32` (= `max_concurrency`) | A flag only; recompile once. For c48/c64 set it equal to the concurrency. | **-0.3 to -1.2**: sampling traffic halves (-0.2), page tables halve (-0.1 to -1.0, if the SMEM prefetch costs what fix 1 assumes). Overlaps with fix 1. | Same distribution. `jax.random.categorical` draws over `[rows, ...]`, so the per-row stream changes. |
| 3 | Do not launch the MIXED RPA kernel when the batch is decode-only | Tunix knows it statically (`paged_attention.py:124`, `model_runner.py:808`) but does not pass it on the TPU path (`paged_attention.py:299-304`); Tokamax always runs both cases (`wrapper.py:828-832`). An upstream change (a `decode_only` switch in Tokamax, or Tunix calling the DECODE case alone). | **-0.3 to -1.0**: 35 of the 70 RPA calls per forward do no work but pay the prefetch, VMEM zeroing and schedule DMA. | Exact. |
| 4 | Shorter per-turn latency: `--v2_num_scheduler_steps 4` | Flag. Halves the engine step, so a new turn waits about 0.14 s less, and EOS waste halves. Host round trips double (P6 was not host-bound even at 1). | Not per forward: about -0.15 to -0.2 s per turn, so **about -3 to -4% of rollout wall** (22 turns per game). | Same distribution (the RNG key sequence changes). |
| 5 | Finer token buckets for mixed steps (multiples of 64 up to 512 instead of powers of 2) | `engine.py:449-455`; about 8 more compiled shapes. | -0.1 to -0.2 (about 1-1.5 ms per mixed step). | Exact up to XLA tiling (last bits). |
| 6 | Sliding-window block start at the window, not the 512 block (Tokamax `schedule.py:711`) | Upstream kernel change. | -0.3 to -0.6 (about 1/3 of sliding-layer KV loads). | Exact. |
| 7 | Merge LoRA into the rollout weights | Costs a second 3.8 GB weight copy (the base is shared with the trainer). | -0.2 to -0.3 (P6 LoRA vs no LoRA). | Not exact (bf16 rounding of W + BA); not recommended. |

Fixes 1 and 2 are flag changes that cost one recompile (about 20 min for the rollout buckets).
They can be measured together and apart in the same probe window as the PLE-on-host c48/c64
probes. Fixes 3 and 6 are candidates for `docs/upstream.md` (Tokamax).

Also fix the analysis: `step_breakdown.py:37-38` should count 7 global and 28 sliding attention
layers (`KV_GLOBAL_B = 7 * ...`, `KV_SLIDING_B = 28 * ...`), and report per-call slope and
intercept instead of `inflight / tok_s`.

## 8. What is uncertain, and the measurements that settle it (after E3a' ends)

| open question | measurement | what decides it |
|---|---|---|
| Device split (attention vs matmul vs fixed) and whether the chip idles (the unexplained 2.5-3.5 ms) | **M1, device trace:** a fresh process on unchanged Tunix sources (cache hits, so no lowering in the window), `--xprof_at` 60 s into a warm step with `python_tracer_level 0`, `host_tracer_level 2`, `device_tracer_level 1`, 3 s, at 28+ in flight. Check first that the trace has a `TPU:0` process with `XLA Modules` / `XLA Ops` lines and no `lowering.py` events; the 06:06 trace failed both. Read it with `analysis/xprof_decode.py`. | **Gaps** between `jit__decode_loop_fn` / `jit__model_step_fn` executions add up to about 2-3 ms per forward: host-bound, so fix host work (prepare_batch, agent templating, GC). Busy about 100%: the per-op table gives RPAd / RPAm / `rpa_metadata_schedule` / dot fusions / sampling totals per forward, to compare with table 4. |
| Attention cost per task, and the page-size effect | **M3, kernel benchmark:** Tokamax `ragged_paged_attention` alone at Gemma shapes (8 q heads, 1 KV head; hd 256 window 512 and hd 512 full), 32 decode sequences at ctx 3,300, page size 16 vs 64 vs 128. Add an empty call (distribution `[n, n, n]`, MIXED case) and a 1-sequence 1-page call to price the fixed per-call cost, at page tables of 64 x 769 vs 32 x 769 vs 32 x 97. | Predicted at page 16: the 35 RPAd calls of one forward total about 5.3 ms for 27-30 sequences (about 1.9 us per 512-token task). A page-128 result near byte-bound (2.2 GB at about 80% of 819 GB/s, so about 3.3 ms) confirms fix 1. The empty-call time x 35, and the change with page-table size, price fixes 2 and 3. |
| Engine-level gain of fixes 1-2 without RL noise | **M2, engine benchmark** (P6 style: synthetic prompts with a random ~3,300-token prefix, EOS ignored, 1,024 tokens per request, LoRA r16): seqs 4 / 16 / 32 x page size 16 / 128 x `max_num_seqs` 64 / 32. Forward time = seqs / steady tok/s (third rep). | Slope and intercept per config. Expected at 32 seqs: about 15 ms (page 16, 64 rows) going to about 11-12 ms (page 128, 32 rows). |
| Effect on the real rollout | **2 warm steps** of the E3b candidate config with page 128 + `max_num_seqs` 32 (prefix cache on), then `analysis/decode_overhead.py calls`. | ms per token at 28-39 in flight vs 17.3, latency per turn vs 0.61 s, rollout seconds vs 274. Check the prefix-hit tokens per turn in kv_stats (expect about +56 prefill tokens per turn). |
| Host time per engine step | **M4:** log `time.perf_counter()` around `engine.step()` minus the `device_get` wait, and GC pauses (`gc.callbacks`), in one warm step (rl-side wrapper, no Tunix source edit, so no cache miss). | Host work per step near or above about 140 ms explains the residual. |

Other assumptions in the estimates: weight reads at M = 64 run at 80-85% of peak (not measured).
The P6 contexts are taken as about 1,500 tokens (500-token prompt + 2,048 generated, EOS
ignored). The per-call fit treats the forward time as constant over a call.
