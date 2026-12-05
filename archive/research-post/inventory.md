# Inventory of results (2026-12-05)

Written before the post was outlined, after the owner's decision that no more runs happen
(Colab compute units used up). Every result that exists is listed with its file, run tag, what it
measures and how often it was measured. The second table lists what archive/research-post/plan.md planned that has
no data; none of it appears in the post. All runs are on one Colab TPU v5e-1 (15.75 GiB HBM,
47 GB host RAM), Gemma 4 E2B, Tunix main at 9fab9073 plus the patches in `patches/tunix/`.

Run tags: `vr-dff3` (first runtime, 2026-12-03 morning, probes), `a7` (`agrl-v5e-a7`,
2026-12-03 14:42 UTC to 2026-12-04 14:44 UTC), `b1` (`agrl-v5e-b1`, 2026-12-04 14:46 to
20:16 UTC). Numbers the post quotes are recomputed by `python3 analysis/post_numbers.py`
(docs/results.md, block `AUTO:post`).

## Results that exist

### Memory probes (vr-dff3, a7)

| file | tag | measures | n |
|---|---|---|---:|
| results/probe/p0_env.txt, p0_freeze.txt | vr-dff3 | chip, HBM 15.75 GiB, host RAM, Python, versions | 1 |
| results/probe/p1_param_budget.txt | local | E2B parameters by component; fp32 actor 17.31 GiB, with Adam 51.94 GiB; bf16 text weights 8.66 GiB | 1 (arithmetic from the checkpoint) |
| results/probe/p2_fp32.log, p2_bf16.log, p2_bf16_lora.log | vr-dff3 | fp32 actor fails to load (peak 15.69 of 15.75 GiB); bf16 actor loads at 8.66 GiB | 1 each |
| results/probe/p4_r16_c1024.log, p4b_c2048.log, p4b_c11776.log | vr-dff3 | LoRA r16 train step: nnx.jit over the module needs 17.53 GB (forward) / 18.66-18.80 GB (grad) of temporaries at any length; frozen base split out: 3.25 GiB at 2,048 tokens, 4.77 GiB at 11,776; 0.30 s and 1.99 s per sequence | 1 per length (memory is deterministic; step time 4 calls) |
| results/raw/p4b_split_run/ | a7 | same split step on the latest stack, 2,048 / 6,144 / 12,032 tokens | 1 per length |
| results/raw/latest_probes/ | a7 | P3 (vLLM alone) and P4b on the latest stack | 1 |
| results/raw/p6_vanilla_v2/ | a7 | vanilla_v2 alone and with LoRA (fix 0001), output-correctness diagnostics | 1 |
| results/raw/e1a_v2_small_b/events.jsonl | a7 | one shared weight copy, LoRA actor + vanilla_v2: 8.66 GiB after load, 13.80 GiB with the engine ready | 1 |

Not in the repo: the E1 (b) and (c0) runs on vr-dff3 (LoRA actor + vLLM, vLLM weight load runs out
of HBM). Their logs were lost with the first runtime; only the journal describes them. The post
cites them from the journal (docs/results.md, "Dead ends the post narrates").

### Rollout engine configuration search (a7)

| file | tag | measures | n |
|---|---|---|---:|
| results/raw/e1a_v2_8x8_{b,c,d,e}/ | a7 | first full 8x8-game steps with vanilla_v2, step time and HBM | 1-2 steps each |
| results/raw/spd_v2_* (10 dirs) | a7 | step time at 32/48/64 games in flight, prefill budget 2,048/4,096/8,192, prefix cache on/off, host KV tier | 2 steps each |
| results/raw/p5_startup/ | a7 | vLLM engine start-up cold and warm | 1 each |
| results/raw/ple_host_bench*.jsonl | a7 | PLE lookup on host vs chip | 1 each |
| results/raw/e1e_naive*, e1e2_d2d_8x8 | vr-dff3, a7 | vLLM time-sharing attempts (superseded; vLLM path dropped) | 1 each |

### Training runs (a7, b1)

| file | tag | measures | n |
|---|---|---|---:|
| results/raw/e3a_v2/ | a7 | E3a, bf16 LoRA, lr 3e-6: steps 0-11, win rate per step (64 games), invalid/repeats, step time | 1 run, 12 steps |
| results/raw/e3ap_v2/ (events, games, kv_stats, gen_calls.jsonl.gz, switch_flags_step5.txt) | a7 steps 0-89, b1 steps 90-99 | E3a', fp32 LoRA master, lr 3e-5: 100 steps, 64 games per step (6,400 games); win, invalid, repeats, game length, step time, HBM peak, host RSS, train metrics (loss, grad norm, entropy, IS ratio, clip fraction), LoRA update norms | 1 run |
| .cache/runs_mirror/agrl-v5e-a7/e3ap_v2/pre_loss_*_steps90plus.jsonl (local, not committed) | a7 | steps 90-94 before the a7 loss (rerun on b1) | 1 |
| analysis/stability.py output (journal 11:50, 2026-12-04) | a7 | per-step win wobble vs binomial SE per decade, steps 0-61 | 1 |
| analysis/lora_delta.py output (journal 04:35, 2026-12-04) | a7 | E3a LoRA movement between checkpoints 5 and 10 (\|\|A10-A5\|\| 0.0016 vs \|\|A\|\| 78.0); E3a' checkpoint 5 vs E3a | 1 (checkpoints local only) |

### Held-out evaluation (b1)

| file | tag | measures | n |
|---|---|---|---:|
| results/raw/e5_base/, e5_final/ | b1 | E5: 32 held-out boards x 4 games, temperature 0.7; base (zero LoRA) vs step-100 adapter: win with Wilson 95% intervals, game length, invalid, repeats, per-board paired | 128 games each |

### Rollout probes (b1)

| file | tag | measures | n |
|---|---|---|---:|
| results/raw/pq_m1/ | b1 | E3a' rollout config (max_num_seqs 64, page 16): step 0, warm step 1, HBM, RSS, per-call decode times, xprof trace (local mirror) | 2 steps |
| results/raw/pq_r1/ | b1 | max_num_seqs 32: step 0 only (killed by the host-RAM guard in step 1) | 1 step |
| results/raw/pq_r1b/ | b1 | max_num_seqs 32 rerun with tcmalloc decommit: 2 steps; its trace window caught an idle gap (no TPU plane) | 2 steps |
| results/raw/pq_r2/ | b1 | max_num_seqs 32, KV page 128: 2 steps, trace | 2 steps |
| results/raw/pq_r3/ | b1 | PLE on host, 9 GiB KV, 48 games in flight, page 128: 2 steps, trace | 2 steps |
| results/raw/pq_r4/ | b1 | 64 games in flight: partial step 0 only (runtime lost) | none usable |
| analysis/out/pq_r2.xprof.txt, pq_r3.xprof.txt | local | 3 s decode windows: TPU busy share, decode-loop ms per call, op families | 1 window each |
| `decode_overhead.py calls` on pq_m1/r1b/r2/r3 (journal 2026-12-04 20:4x) | local | per-call fit: ms per generated token by calls in flight, warm step only | 1 step per probe, 50-1,053 calls per band |

## Planned items with no data (left out of the post)

| plan item | what was planned | status |
|---|---|---|
| E1 (b), (c0) logs | LoRA + vLLM, offload_to_cpu | ran on vr-dff3, logs lost; not cited |
| E1f | full-parameter bf16 decoder update with a light optimizer | never run |
| E2 (as planned) | 24 vs best concurrency, 20/28 padding check | replaced by the spd_v2 search; the 20/28 check never ran |
| E4 | LoRA lr 2e-6 vs 2e-5, 3 steps each | never run (lr set by the bf16 diagnosis and E3a' gate instead) |
| A | LoRA lr 1e-4 from ckpt 60 | dropped before it ran |
| R4 | 64 games in flight with PLE on host | runtime lost in step 0 |
| M3 | RPA kernel bench | never ran |
| M2 x4 | engine-only bench, four cases | never ran |
| M4 | host timing (allocator check against M1) | never ran |
| R1b trace | decode-window trace for max_num_seqs 32, page 16 | window hit an idle gap; re-trace never ran |
| O2 | result-preserving Tunix engine patches, measured fix by fix | never run (gated on the benches) |
| O3 | E3a-opt, 10 steps with the fixes, exactness against E3a' | never run |
| C1 | rollout/trainer logp mismatch over the run | not computed (sampler/trainer seq KL ~5e-4 in train_metrics is the only figure) |
| HBM by component per probe | weights, LoRA+opt, KV pool, temporaries | only totals and the load-time events exist |
| Held-out curve | the 128 games on every 10th checkpoint | never run |

## What this leaves for the post

- Fit on one chip: P1, P2, P4/P4b, e1a_v2_small_b, E3a' HBM peak.
- Learning: E3a (bf16 control), E3a' 100 steps, E5.
- Engine: one comparison at equal load (pq_r1b vs pq_r2, page 16 vs 128: ms per token from the
  per-call fit, warm step times), the decode windows' TPU busy share (R2, R3).
- Not in the post: anything in the second table; engine speed-up claims beyond the page-size
  comparison; the host-memory (tcmalloc) story (repo note only).
