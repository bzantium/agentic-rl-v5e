# Trim after the post (2026-12-05)

The post ([agentic-rl-v5e](https://bzantium.github.io/posts/agentic-rl-v5e/), final on blog main at
bbe9bff) is final, so the repo is cut down to what a reader needs to check and rerun it. This
table was committed before anything was moved or deleted; the trim PR applies it. Deleted files
stay in git history (until a history rewrite) at the commit before the trim.

## Reference trace

Links from the post into the repo, all kept at the same path:

| post link | file |
|---|---|
| `blob/main/docs/results.md` (section "256 GB in the recipe") | docs/results.md |
| `blob/main/patches/tunix/0003-...` (section "Stop moving the weights") | patches/tunix/0003-rl_cluster-share-a-LoRA-actor-s-weights-with-a-coloc.patch |
| `blob/main/patches/tunix/0002-...` (same section) | patches/tunix/0002-peft_trainer-jit-LoRA-steps-with-the-frozen-base-as-.patch |
| `agentic-rl-v5e#reproduce` (closing section) | README.md, heading "Reproduce" |

Every number in the post comes from the `AUTO:post` block of docs/results.md (built by
analysis/post_numbers.py) or from its hand-written "Dead ends the post narrates" table. Those
name their source files; the trace below keeps each of them and the script that made it. The
post's three figures come from analysis/post_figs.py, its cover from analysis/cover.py `--one`.

## Summary

| | files | size |
|---|---:|---:|
| before | 383 | 24.2 MB |
| keep (13 of them already in archive/research-post/) | 115 | 4.1 MB |
| archive (to archive/research-post/) | 80 | 4.5 MB |
| delete | 188 | 15.6 MB |
| after (keep + archive, plus this file) | 196 | 8.6 MB |

Main deletions: 32 unchosen covers and contact sheets (5.2 MB), the rollout configuration search
and superseded runs (`spd_v2_*`, `p6_vanilla_v2`, `p5_startup`, `p4b_split_run`,
`e1e_naive_latest`, `e1e2_d2d_8x8`), per-call and KV logs of the kept runs no number reads
(`gen_calls`, `kv_stats`), 45 queue and one-off scripts (`scripts/queue_r3*.sh`,
`e3a*_start.sh`, `post_e3ap_*`, `rebuild_runtime.sh`, ...), and uncited analysis scripts.

Archived: docs/notes.md and docs/inventory.md (state), and, under
`archive/research-post/upstream-evidence/`, the runs and analysis docs/upstream.md cites for
patches and issues not all filed yet: the first shared-weight runs `e1a_v2_*` (U10 to U12,
patches 0003, 0005, 0006), the rollout probes `pq_*` and `ple_host_bench*` with
`decode_overhead.*` and the xprof outputs (U14, U15). docs/going-public.md stays in docs/
until the history rewrite has run, then moves to the archive with this file.

Edits that go with the move: analysis/post_numbers.py drops the rollout-probe table and the
failed-run rows of runs no longer in results/raw (no post number changes; the test checks the block); the
README gets a "What's here" map in place of the inventory link; docs/results.md's folder list and
links follow the new paths; docs/upstream.md names the archived paths.

## Keep (115 files, 4.1 MB)

| path | files | size | reason |
|---|---:|---:|---|
| `.gitignore` | 1 | 0 KB | repo basics, licenses |
| `LICENSE` | 1 | 1 KB | repo basics, licenses |
| `README.md` | 1 | 6 KB | repo basics, licenses |
| `analysis/cover.py` | 1 | 40 KB | post cover (--one) |
| `analysis/layouts.py` | 1 | 1 KB | post: 45 layouts (results.md Board layouts) |
| `analysis/lora_delta.py` | 1 | 2 KB | post: A/B change 0.0016, 0.019 (results.md E3a) |
| `analysis/out/e3a_lora_delta_5_10.txt` | 1 | 0 KB | post: A/B change 0.0016, 0.019 (results.md E3a) |
| `analysis/out/layouts.txt` | 1 | 0 KB | post: 45 layouts (results.md Board layouts) |
| `analysis/post_figs.py` | 1 | 6 KB | post figures memory, curve, heldout |
| `analysis/post_numbers.py` | 1 | 18 KB | builds the AUTO:post block of docs/results.md (every post number) |
| `archive/research-post/` | 13 | 180 KB | state files moved in 16cf0d7 |
| `docs/figures/cover.png` | 1 | 152 KB | post figure or chosen cover (README uses heldout) |
| `docs/figures/curve-dark.png` | 1 | 130 KB | post figure or chosen cover (README uses heldout) |
| `docs/figures/curve.png` | 1 | 130 KB | post figure or chosen cover (README uses heldout) |
| `docs/figures/heldout-dark.png` | 1 | 116 KB | post figure or chosen cover (README uses heldout) |
| `docs/figures/heldout.png` | 1 | 116 KB | post figure or chosen cover (README uses heldout) |
| `docs/figures/memory-dark.png` | 1 | 162 KB | post figure or chosen cover (README uses heldout) |
| `docs/figures/memory.png` | 1 | 162 KB | post figure or chosen cover (README uses heldout) |
| `docs/going-public.md` | 1 | 6 KB | needed for the history rewrite; archive after it |
| `docs/known_issues.md` | 1 | 0 KB | README links it |
| `docs/results.md` | 1 | 11 KB | post links it |
| `docs/upstream.md` | 1 | 27 KB | README links it |
| `patches/tunix/` | 9 | 79 KB | post links 0002, 0003; README pins 0001-0008; 0009 named in README and docs/upstream.md |
| `pyproject.toml` | 1 | 1 KB | repo basics, licenses |
| `repros/` | 3 | 5 KB | repros for docs/upstream.md issues |
| `results/README.md` | 1 | 1 KB | recipe curve the post compares against; results map |
| `results/probe/install_system_env_accident.log` | 1 | 3 KB | docs/upstream.md evidence |
| `results/probe/p0_env.txt` | 1 | 1 KB | post: 15.75 GiB, 47 GiB host |
| `results/probe/p0_freeze.txt` | 1 | 6 KB | provenance (results.md Setup) |
| `results/probe/p0_install.sh` | 1 | 1 KB | made the P0 env |
| `results/probe/p0_install_latest.sh` | 1 | 1 KB | README Reproduce step 2 |
| `results/probe/p0_latest_freeze.txt` | 1 | 6 KB | provenance (results.md Setup) |
| `results/probe/p1_param_budget.py` | 1 | 2 KB | makes p1_param_budget.txt |
| `results/probe/p1_param_budget.txt` | 1 | 1 KB | post: 4.65B, 17.31 / 51.94 GiB |
| `results/probe/p2_bf16.log` | 1 | 9 KB | post: 8.66 GiB |
| `results/probe/p2_fp32.log` | 1 | 9 KB | post: load stopped at 15.69 GiB |
| `results/probe/p2_load_actor.py` | 1 | 2 KB | makes p2 logs |
| `results/probe/p3_vllm_alone.py` | 1 | 3 KB | called by p_latest_batch.sh |
| `results/probe/p4_lora_train_step.py` | 1 | 4 KB | makes p4_r16_c1024.log |
| `results/probe/p4_r16_c1024.log` | 1 | 11 KB | post: 23.8M, 0.14 GiB, 18.8 + 8.8 = 27.6 GiB |
| `results/probe/p4b_c11776.log` | 1 | 9 KB | post: 4.77 GiB |
| `results/probe/p4b_c2048.log` | 1 | 10 KB | post: 3.25 GiB |
| `results/probe/p4b_step_memory.py` | 1 | 5 KB | makes p4b logs; docs/upstream.md |
| `results/probe/p6_vanilla_v2_alone.py` | 1 | 4 KB | docs/upstream.md repro |
| `results/probe/p_latest_batch.sh` | 1 | 0 KB | made latest_probes (post: 18.66 GB) |
| `results/probe/p_run.sh` | 1 | 0 KB | runner for the probes above |
| `results/raw/e1e_naive/` | 2 | 7 KB | post: switch 6.3 s, then the crash |
| `results/raw/e1e_naive_latest_try2_host_oom/` | 5 | 63 KB | post: 142 MiB free, guard fired |
| `results/raw/e3a_v2/` | 2 | 201 KB | post: bf16 run 25%, 21.6% |
| `results/raw/e3ap_v2/` | 4 | 1.8 MB | post: curve, 83%, 14.43 GiB, 310 s |
| `results/raw/e5_base/` | 3 | 38 KB | post: 28.1% held-out |
| `results/raw/e5_final/` | 3 | 38 KB | post: 91.4% held-out |
| `results/raw/latest_probes/` | 1 | 1 KB | post: donated step 3.25 GiB (18.66 GB without) |
| `results/reference/recipe_sample_train_curves_5d03937.png` | 1 | 243 KB | recipe curve the post compares against; results map |
| `rl/` | 9 | 89 KB | trainer and the modules it imports (README Reproduce step 4) |
| `scripts/bootstrap_runtime.sh` | 1 | 2 KB | README Reproduce steps 2-3 |
| `scripts/check_secrets.sh` | 1 | 1 KB | secret check |
| `scripts/colab_pull.sh` | 1 | 3 KB | README Reproduce steps 2-3 |
| `scripts/colab_put.sh` | 1 | 1 KB | README Reproduce steps 2-3 |
| `scripts/e3ap_resume_c.sh` | 1 | 3 KB | run record of the main run / E5 (README links) |
| `scripts/e5_then_queues_b.sh` | 1 | 3 KB | run record of the main run / E5 (README links) |
| `scripts/hostguard.sh` | 1 | 1 KB | README Reproduce steps 2-3 |
| `scripts/hostmon.sh` | 1 | 0 KB | README Reproduce steps 2-3 |
| `tests/` | 8 | 21 KB | pipeline test (test_post_numbers) and trainer unit tests |
| `uv.lock` | 1 | 199 KB | repo basics, licenses |

## Archive (80 files, 4.5 MB)

| path | files | size | reason |
|---|---:|---:|---|
| `analysis/decode_overhead.md` | 1 | 21 KB | analysis behind docs/upstream.md U14/U15 and the parked page-size thread |
| `analysis/decode_overhead.py` | 1 | 8 KB | analysis behind docs/upstream.md U14/U15 and the parked page-size thread |
| `analysis/out/pq_r2.xprof.txt` | 1 | 4 KB | analysis behind docs/upstream.md U14/U15 and the parked page-size thread |
| `analysis/out/pq_r3.xprof.txt` | 1 | 4 KB | analysis behind docs/upstream.md U14/U15 and the parked page-size thread |
| `analysis/out/probe_calls.md` | 1 | 1 KB | analysis behind docs/upstream.md U14/U15 and the parked page-size thread |
| `analysis/step_breakdown.py` | 1 | 17 KB | analysis behind docs/upstream.md U14/U15 and the parked page-size thread |
| `analysis/xprof_decode.py` | 1 | 4 KB | analysis behind docs/upstream.md U14/U15 and the parked page-size thread |
| `docs/inventory.md` | 1 | 7 KB | state file (parked threads; pre-outline inventory) |
| `docs/notes.md` | 1 | 7 KB | state file (parked threads; pre-outline inventory) |
| `probes/ple_host_bench.py` | 1 | 6 KB | analysis behind docs/upstream.md U14/U15 and the parked page-size thread |
| `results/raw/e1a_v2_8x8_b/` | 3 | 614 KB | chip checks docs/upstream.md cites for the Tunix patches |
| `results/raw/e1a_v2_8x8_c/` | 3 | 559 KB | chip checks docs/upstream.md cites for the Tunix patches |
| `results/raw/e1a_v2_8x8_d/` | 3 | 22 KB | chip checks docs/upstream.md cites for the Tunix patches |
| `results/raw/e1a_v2_8x8_e/` | 3 | 54 KB | chip checks docs/upstream.md cites for the Tunix patches |
| `results/raw/e1a_v2_small_b/` | 24 | 1.1 MB | chip checks docs/upstream.md cites for the Tunix patches |
| `results/raw/ple_host_bench.jsonl` | 1 | 1 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/ple_host_bench.log` | 1 | 2 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/ple_host_bench2.jsonl` | 1 | 1 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/ple_host_bench2.log` | 1 | 1 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/pq_m1/` | 5 | 427 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/pq_r1/` | 5 | 325 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/pq_r1b/` | 5 | 417 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/pq_r2/` | 5 | 395 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/pq_r3/` | 5 | 406 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |
| `results/raw/pq_r4/` | 5 | 194 KB | rollout probes behind docs/upstream.md U14/U15 (not filed yet) |

## Delete (188 files, 15.6 MB)

| path | files | size | reason |
|---|---:|---:|---|
| `analysis/e5_eval.py` | 1 | 2 KB | scratch, queue or one-off script; nothing kept calls it |
| `analysis/gate.py` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `analysis/kv_timeline.py` | 1 | 2 KB | scratch, queue or one-off script; nothing kept calls it |
| `analysis/out/e3ap_phase_times.txt` | 1 | 6 KB | scratch, queue or one-off script; nothing kept calls it |
| `analysis/out/e3ap_stability.txt` | 1 | 12 KB | scratch, queue or one-off script; nothing kept calls it |
| `analysis/phase_times.py` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `analysis/rollout_profile.py` | 1 | 3 KB | scratch, queue or one-off script; nothing kept calls it |
| `analysis/stability.py` | 1 | 4 KB | scratch, queue or one-off script; nothing kept calls it |
| `analysis/xprof_stream.py` | 1 | 5 KB | scratch, queue or one-off script; nothing kept calls it |
| `docs/figures/cover_*.png, covers*.png` | 32 | 5.2 MB | unchosen cover or contact sheet (cover_h2a.png duplicates cover.png) |
| `probes/m2_engine_bench.py` | 1 | 5 KB | scratch, queue or one-off script; nothing kept calls it |
| `probes/m3_rpa_bench.py` | 1 | 6 KB | scratch, queue or one-off script; nothing kept calls it |
| `probes/p7_train_variants.py` | 1 | 4 KB | scratch, queue or one-off script; nothing kept calls it |
| `results/probe/p0_install.log` | 1 | 2 KB | probe log or script no post number uses |
| `results/probe/p0_install_latest.log` | 1 | 9 KB | probe log or script no post number uses |
| `results/probe/p2_bf16_lora.log` | 1 | 9 KB | probe log or script no post number uses |
| `results/probe/p3_u0.9.log` | 1 | 86 KB | probe log or script no post number uses |
| `results/probe/p3_u0.9_run1_cold_timeout.log` | 1 | 84 KB | probe log or script no post number uses |
| `results/probe/p4_try1_no_mesh_ctx.log` | 1 | 10 KB | probe log or script no post number uses |
| `results/probe/p5_startup.sh` | 1 | 2 KB | probe log or script no post number uses |
| `results/probe/p6d_paged_check.py` | 1 | 3 KB | probe log or script no post number uses |
| `results/raw/e1e2_d2d_8x8/` | 1 | 0 KB | superseded run or config search; no post number |
| `results/raw/e1e_naive_latest/` | 2 | 92 KB | superseded run or config search; no post number |
| `results/raw/e3a_v2/` | 1 | 169 KB | per-call / KV logs no post number reads |
| `results/raw/e3ap_v2/` | 2 | 2.6 MB | per-call / KV logs no post number reads |
| `results/raw/e5_base/` | 2 | 350 KB | per-call / KV logs no post number reads |
| `results/raw/e5_final/` | 2 | 286 KB | per-call / KV logs no post number reads |
| `results/raw/latest_probes/` | 4 | 443 KB | not cited (the cited file is p2_p4b_c2048_results.txt) |
| `results/raw/p4b_split_run/` | 3 | 269 KB | superseded run or config search; no post number |
| `results/raw/p5_startup/` | 4 | 498 KB | superseded run or config search; no post number |
| `results/raw/p6_vanilla_v2/` | 15 | 2.4 MB | superseded run or config search; no post number |
| `results/raw/post_e3ap_probes.log` | 1 | 2 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c32/` | 5 | 544 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c32_b4096/` | 4 | 94 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c32_nopfx/` | 6 | 430 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c32_s4/` | 6 | 400 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c48_b4096/` | 4 | 96 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c64/` | 4 | 208 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c64_b2048/` | 7 | 420 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c64_b4096/` | 7 | 428 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c64_b8192/` | 4 | 106 KB | superseded run or config search; no post number |
| `results/raw/spd_v2_c64_host10/` | 7 | 430 KB | superseded run or config search; no post number |
| `scripts/age_guard.sh` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/b1_queue.sh` | 1 | 4 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/ckpt_pull.sh` | 1 | 2 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/colab_put_tree.py` | 1 | 3 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/colab_watch.sh` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/e3a_start.sh` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/e3al_start.sh` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/e3ap_resume_b.sh` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/e3ap_start.sh` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/e3ap_switch10.sh` | 1 | 4 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/e3ap_switch3.sh` | 1 | 5 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/e5_A_then_queues.sh` | 1 | 5 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/e5_noA_queues.sh` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/mirror_jax_cache.sh` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/post_e3ap_benches.sh` | 1 | 3 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/post_e3ap_probes.sh` | 1 | 3 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/post_e3ap_probes_b.sh` | 1 | 5 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/queue_r3*.sh` | 26 | 32 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/rebuild_runtime.sh` | 1 | 4 KB | scratch, queue or one-off script; nothing kept calls it |
| `scripts/split_by_step.py` | 1 | 1 KB | scratch, queue or one-off script; nothing kept calls it |
