# Experiment plan

Recipe fixed at windmaple/planestrike-gemma4-rl@5d03937; every change from it is a flag or a patch
in this repo, named in `_run`. Stack: the latest releases (user decision, round 3): vllm-tpu and
tpu-inference 0.34.0, jax 0.11.2, Tunix main at a fixed commit (PyPI google-tunix 0.1.8 requires
jax<0.11.1 and can't install beside them); runs on the recipe's pinned stack are kept as records. Hardware: one Colab TPU v5e-1, nothing else.
Unit rate assumption: at most 5 Colab units per hour of runtime (the tool doesn't expose it).
Revised after plan review P1 (docs/reviews/P1, ledger P1-1..11).

| id | question (hypothesis) | serves | where | thread | setup | metric | repeats | est. h | status |
|---|---|---|---|---|---|---|---:|---:|---|
| E1 | H1, H2: which configurations reach a first optimizer step, and what each change frees | "The recipe asks for 52 GiB" (cites P2 for the published config), "The frozen base was copied every step", "Trainer and vLLM take turns", running HBM chart | body | T1 | the recipe's train script at mesh (1,1), 1 board x 2 games, to the first optimizer step, one process per rung: (b) LoRA r16 bf16 actor + vLLM, (c0) + Tunix `offload_to_cpu=True`, (c) + frozen base out of the trainer's traced state if Tunix copies it, (e) + per-phase time-sharing (the switch-time baseline; real-weight vLLM init, the recipe's random init was host-OOM-killed) (vLLM weights and KV off the chip during training, trainer base off during rollout) with LoRA merged into vLLM's weights from a host copy of the base; PLE on host only if (e) fails | peak HBM by component (weights, LoRA+Adam, KV pool, temporaries), first failure and its message, seconds per host move; in (e) also the share of bf16 weights the merge changes and vLLM-vs-trainer logp difference after 3 syncs (P1-6) | 1 per rung (memory is deterministic; E3 repeats the last rung) | 2 | open |
| E1e2 | (e2) like (e), but vLLM's weights never go to host: deleted at to_train, rebuilt on the chip at to_rollout from the trainer's on-chip base + merged LoRA, one layer at a time through Tunix's mapping (`update_params` with a partial state), each base layer freed after; the base keeps one pinned host copy | "Trainer and vLLM take turns": removes the 8.7 GB host peak that killed (e) try 2 and the 3.85 s weight copy to host; a step toward (f) (leaves vLLM ends up sharing are counted) | body | T1, T4 | latest stack, same settings as (e) with `--timeshare d2d --free_shm 1` | switch seconds by component next to (e), host RAM peak, HBM peak, shared leaves | 1 | 0.5 | open |
| E1sh | (f) one copy of the frozen base: trainer and vLLM (same process) share the bf16 base jax.Arrays; LoRA reaches rollout as merged deltas written into the shared buffers for rollout and reverted, or as an adapter, whichever the code allows | core of "Trainer and vLLM take turns" if it fits | body | T1 | after (e); map each actor base leaf to its vLLM state leaf (tunix/models/gemma4/mapping_vllm_jax.py) and check shape, dtype, layout, sharding; share where identical, record file/line where vLLM re-lays out | HBM by component (base 8.66 + LoRA/opt + train temps + KV), switch time, logp agreement | 1 | 1.5 | open |
| E1g | (g) PLE on host for both trainer and vLLM: lookup on host, ship gathered rows | fallback in the same section | body | T1 | only if (f) leaves the chip short; per-token lookup cost measured | HBM per copy (about 4.3 GiB), lookup s per step | 1 | 1.5 | open |
| E1h | fallback only if (f) and (g) fail: INT8 rollout copy (off-policy bias noted) | one paragraph | body | T1 | tpu-inference int8 weights | HBM, IS ratio | 1 | 1 | open |
| E1v | (v) one copy, slower engine: Tunix's own `vanilla` rollout with `WeightPlacement.SHARED` (Tunix main, rl_cluster.py:85; actor and rollout hold the same arrays, LoRA included, so sync is a no-op) | the post's choice in "Trainer and vLLM take turns": share weights with a slower engine, or keep vLLM and pay for two copies or switching | body | T1, T4 | latest stack, `rollout_engine="vanilla"`, same mesh and dtype as the actor, `kv_cache_size` = 512 + 11,776 + 256 as the recipe sets it; 1 board x 2 games to the first optimizer step, then the E2 setting (8x8 games) at `max_concurrency` 24 and at the largest that fits | HBM by component (shared base 8.66, LoRA+opt, sampler KV cache at 12,544 tokens per sequence, train temps); rollout tok/s at 24 and at the best fitting concurrency; switch seconds per step (expected near 0); end-to-end step time; recorded in one table with (e), (f), (g) | 2 steps per setting | 2 | open |
| E1A | (A) Tunix's engine with vLLM's patterns: `vanilla_v2` (tunix/experimental/generate: continuous batching, paged KV pool, scheduler; its model runner already accepts LoRA-only updates, model_runner.py:510-521) with one shared copy. Tunix main puts LoRA actors on `WeightPlacement.SEPARATE` for vanilla_v2 (rl_cluster.py:337-343: `or sft_utils.is_lora_enabled(actor)`), i.e. a second model copy, which can't fit on one chip. Lift it: rollout built on the actor's own module (frozen base arrays shared), LoRA applied in the forward (no merge), `sync_weights` sends LoRA params only; requires a train step that never rewrites the frozen base (jit over split (trainable, frozen) states, frozen as input only; donation would delete the arrays the runner holds) | section 5's choice: Tunix's engine made fast vs vLLM given one copy | body | T1, T4 | after the full-size E1v baseline; concurrency 16/24/64, KV pool sized for the concurrency; timebox about 3 h of work, report first if lifting the placement needs deep Tunix changes | rollout tok/s at 16/24/64, HBM split, host RSS, switch s (should be about 0), full step s; upstream PR candidate if small | 1 | 1.5 | open |
| E1f | full-parameter bf16 update of the decoder layers (PLE and token embeddings frozen) with Adafactor or bf16 Adam states: does it fit | one paragraph in "A full fine-tune becomes LoRA" (or a user decision if it fits and learns) | body | T1 | trainer only first (P4b-style step at 12.3k tokens), then with the time-sharing scheme; if it fits, 3 steps of learning signal against LoRA | HBM by component (weights, grads, optimizer states, temporaries) | 1 | 1 | open |
| E6 | H5: trainer <-> vLLM switching time per step, and what each change cuts | core of "Trainer and vLLM take turns", headline number | body | T4 | the fitted config; switch broken into sleep/offload, wake/re-init, KV allocation, weight transfer and LoRA merge, recompilation, host<->HBM copies; changes one at a time: vLLM sleep levels if supported on TPU, warm compiled graphs and persistent compile cache, in-place weight update instead of reload, frozen base resident with only merged deltas swapped, pinned host memory, overlapped transfers | seconds per switch component per step, before and after each change | 3 steps per config | 3 | open |
| E2 | H3: where a step's time goes; concurrency against the KV pool | "Minutes per step" | body | T2 | fitted config, the recipe's 8 boards x 8 games, 2 steps at the recipe's `max_concurrency` 24 and 2 at the largest that fits the KV pool (P3: 64 is fastest); a 20/28-request decode check for the padding dip (P1-8) | seconds per step split into rollout, log-probs, train, host moves, weight sync; generated tok/s | 2 steps per setting | 1 | open |
| E4 | LoRA learning rate (the published command uses 2e-6 for a full fine-tune; script default 3e-6) | one sentence in "A full fine-tune becomes LoRA" | repo | T3 | 3 steps each at 2e-6 and 2e-5 (r16, alpha 32), 8 boards x 8 games so the update count matches E3 | per-update policy movement: clip fraction (epsilon 0.003/0.005), mean abs logp change, LoRA update norm; pick the rate whose clip fraction is nonzero and below about 0.2; not win rate (too noisy in 3 steps) | 1 each | 1 | open |
| E3a | H4a, H4b: does the shrunk recipe still learn, at what pace, with the best Tunix-engine variant (A) | "Does it still learn", TL;DR | body | T3 | fitted config (all bf16, no fp32 masters), the recipe's hyperparameters except LoRA and E4's lr, 8x8 games per step, LoRA + optimizer checkpoint every 5 steps copied off the runtime for resume; 100 steps; same config, seed, LoRA settings and data order as E3b | train win rate, game length, invalid and repeated strikes per step; step time; clip fraction and grad norm | 1 run | from E1A's step time | open |
| E3b | the same with the best vLLM variant (B: e2 or f) | same, side by side with E3a | body | T3 | as E3a; the faster of E3a/E3b runs first (user, round 3) | as E3a | 1 run | from (e2)/(f) step time | open |
| E5 | H4c: held-out base vs final, for both E3a and E3b | TL;DR numbers, "Does it still learn" | body | T3 | the recipe's eval boards (seed offset 10,000,000), 32 boards x 4 games, temperature 0.7, base model and the final LoRA, same boards | win rate with 95% binomial intervals, game length (recipe baseline 9.4% on 32 games, 22.44 strikes) | 128 games each | 1 | open |
| C1 | rollout/trainer mismatch over the run | how-it-was-measured note | repo | T1 | sampler IS ratios and per-token logp difference at steps 1, 10 and the last, from E3 logs | mean and p99 abs logp difference | from E3 logs | 0 | open |

## Compute estimate

Per E3 step at 8x8 games (from P3, P4b; replaced by E2's measurement before E3 starts): about 365k
generated tokens (the published baseline: 255 tokens per turn, 22.4 turns per game) at 734 tok/s
(24 requests) = 8.3 min, or at 1,281 tok/s (64) = 4.8 min if the KV pool allows; 64 train
sequences at about 1.4 s plus log-probs = about 2 min; host moves and sync under 0.5 min. So 7-11
min per step early, less as games shorten (22 to 16 strikes in the published run). Each process
start (vLLM warm-up) costs 6.5-10 min.

| item | h |
|---|---:|
| E1 | 2 |
| E1v | 2 |
| latest-stack port and probe reruns | 2 |
| E2 | 1 |
| E4 | 1 |
| E3a + E3b (100 steps each; replaced by measured step times before start) | 2 x 7 to 14 |
| E5 | 1 |
| subtotal | 16 |
| follow-ups and restarts (about 30%) | 5 |
| total | 21 h, at most 105 units (no cap set; user decision) |

Gate A: no unit cap (Colab as long as it allows). E3 aims for the full 100 steps (about 12-16 h);
E1f and E6 add about 4 h. Units are journaled at the assumed rate.

## Engine comparison table (E1 rungs (e), (e2), (f), E1v; user request, round 3)

One row per rung, filled from its events.jsonl, hostguard.log and stdout:

| rung (naive (e), e2, f, vanilla, vanilla_v2 + batching) | KV capacity allocated (tokens) and how sized | concurrency | rollout tok/s at it | HBM weights / KV / other (GiB) | host RSS trainer / EngineCore (GB) | switch s per step | full step s |
|---|---|---|---|---|---|---|---|

Main-run engine = the fastest full step that fits (user, round 3); the earlier 1.5x rule between
vanilla and vLLM is replaced by this comparison.
The post separates the KV pool (a sizing choice: vLLM's pool from `gpu_memory_utilization`, buying
concurrency; vanilla's per-call cache of batch x `kv_cache_size`) from fixed overhead (vLLM's
process, its warm-up compile workers and load path in host RAM, compile time at start).
Startup (P5): cold vs warm persistent compile cache, the shape set cut to what the run uses, 16 vs
4 compile workers (time against host RAM low point).

## E3 stopping rule (user, 2026-12-03; fixed before E3 starts, not tuned after seeing curves)

- Minimum 30 steps. After that, stop when the 10-step moving average of training win rate has
  risen less than 2 points over the last 15 steps, or when it reaches 90%. Hard cap 100 steps.
- The second engine's run (of E3a/E3b) goes to the same step count as the first one's stop, so the
  curves compare at equal steps, unless it meets the rule earlier with a clear gap.
- E5 (held-out, 128 games) runs on the final checkpoint of each.
- In the post, the comparison with the published curve is at the steps reached.

## E3a/E3b eval (user, 2026-12-03)

In-training eval off (eval interval above the step count; the split eval step stays installed).
Held-out numbers come from offline eval of saved checkpoints with vLLM alone on the chip (LoRA
merged into the weights, no trainer resident, KV pool at its maximum): E5 (128 held-out games) on
the final checkpoint of each run and, if time allows, the same 128 games on every 10th checkpoint
for a held-out curve. The training loop is rollout + train only.
