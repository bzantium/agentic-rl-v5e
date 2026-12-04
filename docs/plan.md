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
| E1e2 | (e2) like (e), but vLLM's weights never go to host: deleted at to_train, rebuilt on the chip at to_rollout from the trainer's on-chip base + merged LoRA, one layer at a time through Tunix's mapping (`update_params` with a partial state), each base layer freed after; the base keeps one pinned host copy | "Trainer and vLLM take turns": removes the 8.7 GB host peak that killed (e) try 2 and the 3.85 s weight copy to host; a step toward (f) (leaves vLLM ends up sharing are counted) | body | T1, T4 | latest stack, same settings as (e) with `--timeshare d2d --free_shm 1` | switch seconds by component next to (e), host RAM peak, HBM peak, shared leaves | 1 | 0.5 | dropped 2026-12-04 (vLLM path out with E3b; the main run uses vanilla_v2 with one shared copy) |
| E1sh | (f) one copy of the frozen base: trainer and vLLM (same process) share the bf16 base jax.Arrays; LoRA reaches rollout as merged deltas written into the shared buffers for rollout and reverted, or as an adapter, whichever the code allows | core of "Trainer and vLLM take turns" if it fits | body | T1 | after (e); map each actor base leaf to its vLLM state leaf (tunix/models/gemma4/mapping_vllm_jax.py) and check shape, dtype, layout, sharding; share where identical, record file/line where vLLM re-lays out | HBM by component (base 8.66 + LoRA/opt + train temps + KV), switch time, logp agreement | 1 | 1.5 | dropped 2026-12-04 (vLLM path out with E3b; the main run uses vanilla_v2 with one shared copy) |
| E1g | (g) PLE on host for both trainer and vLLM: lookup on host, ship gathered rows | fallback in the same section | body | T1 | only if (f) leaves the chip short; per-token lookup cost measured | HBM per copy (about 4.3 GiB), lookup s per step | 1 | 1.5 | dropped 2026-12-04 (vLLM path out with E3b; the main run uses vanilla_v2 with one shared copy) |
| E1h | fallback only if (f) and (g) fail: INT8 rollout copy (off-policy bias noted) | one paragraph | body | T1 | tpu-inference int8 weights | HBM, IS ratio | 1 | 1 | dropped 2026-12-04 (vLLM path out with E3b; the main run uses vanilla_v2 with one shared copy) |
| E1v | superseded (user, 2026-12-03): the legacy `vanilla` engine (tunix/rl/rollout/vanilla_rollout.py) is out of the study, not in the post or the comparison table. Its logs stay in `results/raw/` as a superseded note (about 116 tok/s at 24 in flight, 8x8 step stopped in rollout) | none | repo note | - | - | - | 0 | 0 | superseded |
| E1A | (A) Tunix's engine with vLLM's patterns: `vanilla_v2` (tunix/experimental/generate: continuous batching, paged KV pool, scheduler; its model runner already accepts LoRA-only updates, model_runner.py:510-521) with one shared copy. Tunix main puts LoRA actors on `WeightPlacement.SEPARATE` for vanilla_v2 (rl_cluster.py:337-343: `or sft_utils.is_lora_enabled(actor)`), i.e. a second model copy, which can't fit on one chip. Lift it: rollout built on the actor's own module (frozen base arrays shared), LoRA applied in the forward (no merge), `sync_weights` sends LoRA params only; requires a train step that never rewrites the frozen base (jit over split (trainable, frozen) states, frozen as input only; donation would delete the arrays the runner holds) | section 5's choice: Tunix's engine made fast vs vLLM given one copy | body | T1, T4 | first in the queue (user, 2026-12-03): (1) P6, vanilla_v2 as is on a Tunix-built model, no LoRA and LoRA r16, concurrency 24/64, for tok/s and HBM; (2) one shared copy with LoRA; (3) a full 8x8 step. Concurrency 16/24/64, KV pool sized for the concurrency; timebox about 3 h of work, fixes go as small commits on the local Tunix branch `v5e-fixes` (docs/upstream.md), not monkeypatches; report if making it run needs more than about 3 h of changes | rollout tok/s at 16/24/64, HBM split, host RSS, switch s (should be about 0), full step s; upstream PR candidate if small | 1 | 1.5 | done in part: one shared copy and full 8x8 steps (results/raw/e1a_v2_*); the 16/24/64 concurrency table became the spd_v2 search, see inventory.md |
| E1f | full-parameter bf16 update of the decoder layers (PLE and token embeddings frozen) with Adafactor or bf16 Adam states: does it fit | one paragraph in "A full fine-tune becomes LoRA" (or a user decision if it fits and learns) | body | T1 | trainer only first (P4b-style step at 12.3k tokens), then with the time-sharing scheme; if it fits, 3 steps of learning signal against LoRA | HBM by component (weights, grads, optimizer states, temporaries) | 1 | 1 | not run (see inventory.md) |
| E6 | dropped with E3b (user, 2026-12-04): no trainer <-> vLLM switching in the main run (vanilla_v2 shares one weight copy, switch about 0 s) | | | | | | | 0 | dropped |
| E2 | H3: where a step's time goes; concurrency against the KV pool | "Minutes per step" | body | T2 | fitted config, the recipe's 8 boards x 8 games, 2 steps at the recipe's `max_concurrency` 24 and 2 at the largest that fits the KV pool (P3: 64 is fastest); a 20/28-request decode check for the padding dip (P1-8) | seconds per step split into rollout, log-probs, train, host moves, weight sync; generated tok/s | 2 steps per setting | 1 | not run (see inventory.md) |
| E4 | LoRA learning rate (the published command uses 2e-6 for a full fine-tune; script default 3e-6) | one sentence in "A full fine-tune becomes LoRA" | repo | T3 | 3 steps each at 2e-6 and 2e-5 (r16, alpha 32), 8 boards x 8 games so the update count matches E3 | per-update policy movement: clip fraction (epsilon 0.003/0.005), mean abs logp change, LoRA update norm; pick the rate whose clip fraction is nonzero and below about 0.2; not win rate (too noisy in 3 steps) | 1 each | 1 | not run (see inventory.md) |
| E3a | H4a (H4b as context, owner 2026-12-04): does the shrunk recipe still learn, and how its curve sits next to the published one, with Tunix's native engine `vanilla_v2` (A, one shared copy) | "Does it still learn", TL;DR | body | T3 | fitted config (all bf16, no fp32 masters), the recipe's hyperparameters except LoRA and E4's lr, 8x8 games per step, LoRA + optimizer checkpoint every 5 steps copied off the runtime for resume; 100 steps; same config, seed, LoRA settings and data order as E3b | train win rate, game length, invalid and repeated strikes per step; step time; clip fraction and grad norm; per step also HBM peak, generated tokens and tok/s (events.jsonl gen_stats/step_end), the memory-fit and throughput numbers the claim needs | 1 run | from E1A's step time | running as E3a' (fp32 LoRA master, lr 3e-5), to step 100 |
| E3b | removed (user, 2026-12-04 09:40): no vLLM training run | | | | | | | 0 | dropped |
| E5 | H4c: held-out base vs E3a' final (step 100) adapter | TL;DR numbers, "Does it still learn" | body | T3 | the recipe's eval boards (seed offset 10,000,000), 32 boards x 4 games, temperature 0.7, base model and the step-100 LoRA, same boards; vanilla_v2 engine (the training engine, LoRA in the forward, no merge, no second stack to start) unless vLLM is clearly cheaper | win rate with 95% binomial intervals, game length (recipe baseline 9.4% on 32 games, 22.44 strikes) | 128 games each | 1 | next after E3a' step 100 |
| A | is the plateau (~72 %, +1.9 points over steps 50-59) set by the LoRA update size? | one paragraph in "Does it still learn" if A clearly beats 2 points per 10 steps, else a repo note | body or repo | T3 | user-approved 2026-12-04: E3a''s ckpt 60 -> new run dir e3ap_lrA, LoRA lr 1e-4 constant, 20 steps (60-79 on the same boards as E3a'), all else as E3a'; stop early if entropy < ~0.15 or invalid strikes climb | MA10 over 60-79 vs E3a' 60-79; entropy, invalid, repeats, ||dA|| per step | 1 | 1.6 | dropped 2026-12-04 13:35 (owner: MA(70-79) 78.3 % rose while the lr decayed) |
| O1 | where a vanilla_v2 decode forward's time goes, and what each flag-level fix buys | second half: "Making Tunix's engine fast" | body | T5 | after E5: rollout probes M1 (E3a' config + clean xprof), R1 max_num_seqs 32, R2 + page 128, R3 + PLE on host + 9 GiB KV + c48, R4 c64 (2 steps each, seed 42, scripts/post_e3ap_probes.sh); then M3 RPA kernel bench, M2 engine bench, M4 host timing (scripts/post_e3ap_benches.sh) | warm step s, rollout s, generated tok/s per step, HBM peak by component (weights, LoRA+opt, KV pool, temporaries), ms per forward at 28-39 in flight, per-turn latency, device busy fraction and per-op split (xprof_decode.py, decode_overhead.py), host ms per engine step | 1 each | 3 | partial: probes pq_m1/r1b/r2/r3 only (pq_r1 killed, pq_r4 lost; M2-M4 benches never ran; see inventory.md) |
| O2 | result-preserving engine fixes, in order of expected gain: KV page size; max_num_seqs = concurrency; PLE on host + bigger KV pool + higher concurrency; the ~0.6 s per-turn admission latency of the engine's 1-step pipeline (engine.py:289-305); skip empty MIXED RPA kernels on decode-only steps; host-side items M4 shows | second half | body | T5 | gate: O1's per-fix breakdown reported to the user first; each fix a local Tunix patch on v5e-fixes with a CPU test and a docs/upstream.md PR-candidate entry (nothing filed); measured with the O1 probe setup | warm step s and ms per forward before/after each fix | 1 per fix | 4-6 | not run (see inventory.md) |
| O3 | E3a-opt: do the fixes keep the results? | second half, closing | body | T5 | E3a' config + the fixes that won, same seed, 10 steps from step 0 | step time before/after; win rate, invalid/repeats, loss, entropy per step against E3a' steps 0-9 (exactness check) | 1 | 1 | not run (see inventory.md) |
| C1 | rollout/trainer mismatch over the run | how-it-was-measured note | repo | T1 | sampler IS ratios and per-token logp difference at steps 1, 10 and the last, from E3 logs | mean and p99 abs logp difference | from E3 logs | 0 | not run (see inventory.md) |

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
| latest-stack port and probe reruns | 2 |
| E2 | 1 |
| E4 | 1 |
| E3a' (100 steps at ~5.5 min measured; E3b dropped) | 9 |
| O1 probes + benches, O2 fixes, O3 E3a-opt | 9 to 11 |
| E5 | 1 |
| subtotal | 16 |
| follow-ups and restarts (about 30%) | 5 |
| total | 21 h, at most 105 units (no cap set; user decision) |

Gate A: no unit cap (Colab as long as it allows). E3 aims for the full 100 steps (about 12-16 h);
E1f adds about 2 h (E6 dropped). Units are journaled at the assumed rate.

## Engine comparison (cut, user 2026-12-04 09:40)

E3b is dropped, so there is no vLLM-vs-vanilla_v2 training comparison. The post keeps at most a
short note on vLLM (P3 decode tok/s, P5 start-up 584 s cold / 388 s warm, the missing LoRA mapping
that forces a merge or a second copy) explaining why the run uses Tunix's own engine, or cuts it.
The rows measured so far stay in the journal and the repo.

## Framing (owner, 2026-12-04 14:20 UTC)

The goal is not to reach the published score. The claim: the recipe that ran on eight v6e chips
runs on one v5e chip and learns (E5, base vs step-100 adapter on 128 held-out games), plus the
Tunix engine changes that make it fit and run fast. H4b is context: the gap to the published curve
is reported with its main causes (LoRA r16 vs full fine-tune, lr, the chip's memory), no runs to
close it. Every run reports what the claim needs: HBM peak (memory fit), step time and generated
tok/s on the v5e-1; the reference setup publishes its configuration (v6e-8, 8x8 games, 11,776
tokens per game) but no time, throughput or memory figures, so the comparison is by configuration.

## E3 stopping rule (user, 2026-12-03; fixed before E3 starts, not tuned after seeing curves)

- Minimum 30 steps. After that, stop when the 10-step moving average of training win rate has
  risen less than 2 points over the last 15 steps, or when it reaches 90%. Hard cap 100 steps.
- Superseded for E3a' (user, 2026-12-04 09:40): E3a' trains the full 100 steps. If the rule fires
  earlier, the run resumes at once from the checkpoint it saved with --stop_rule 0 and every other
  flag identical (scripts/e3ap_resume_c.sh); the step where it fired is reported as the rule's
  answer. No second engine's run.
- E5 (held-out, 128 games) runs on the step-100 checkpoint.
- In the post, the comparison with the published curve is at the steps reached.

## E3a/E3b eval (user, 2026-12-03; E3b dropped 2026-12-04, E5 engine see the E5 row)

In-training eval off (eval interval above the step count; the split eval step stays installed).
(Superseded 2026-12-04: E5 runs on vanilla_v2 with LoRA in the forward, see the E5 row.) Was:
held-out numbers come from offline eval of saved checkpoints with vLLM alone on the chip (LoRA
merged into the weights, no trainer resident, KV pool at its maximum): E5 (128 held-out games) on
the final checkpoint of each run and, if time allows, the same 128 games on every 10th checkpoint
for a held-out curve. The training loop is rollout + train only.
