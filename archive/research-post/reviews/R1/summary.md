# Repo review R1 (2026-12-05): research-repo "Review and revise", fix mode

Two reviews ran on the repo at 1c062a2: the research-repo workflow (lenses reproduce, provenance,
code, publish; merged, then each high and medium gap checked by a skeptic; all confirmed) and an
experiments-stage review of the post against the repo (method, repro, scope, text). Rows R1-1 to
R1-9 come from the first, R1-10 to R1-19 from the second. No new runs; fixes are in docs, analysis
and tests only.

| id | kind | sev | finding | action | status |
|---|---|---|---|---|---|
| R1-1 | publish | high | analysis/out/e3a_lora_delta_5_10.txt line 1 was an orbax UserWarning carrying the author's home path (/home/<user>/project/...); in history since e6e9c93; check_secrets.sh had no path pattern | Warning lines removed (the E3a checkpoints are not in the repo, so the file could not be regenerated); check_secrets.sh now greps history and publishable files for /home/ and /Users/ paths | done in tree; history rewrite of e6e9c93 waits for the owner |
| R1-2 | provenance | high | "Every number, with the run it came from, is in the repo's results" was false: the memory ladder (17.31/51.94, 15.69, 8.66, 27.58, 13.44, 3.25/4.77/8.67, 0.30/1.99 s, 23.8M, 0.14, 14.07, 0.18), layouts and the README's 13.6 -> 11.1 ms had no row in docs/results.md | analysis/post_numbers.py now emits a memory table (each row names its file; probe_numbers moved here from post_figs.py, which aliases it), the LoRA delta, layouts, learning detail (lr schedule, gain share by step 40, invalid strikes, game length), E5 temperature and failed runs; every number in the post is found in docs/results.md (checked by grep; only "v6e-8" is not) | done |
| R1-3 | provenance | high | The LoRA movement numbers (0.0016, 78.0, 0.019) have no raw file and no row | Row sourced from the committed analysis/out file; results.md says the E3a checkpoints are local only and cannot be recomputed from a clone | done (partly: not recomputable) |
| R1-4 | provenance | medium | README bolded the KV page 16 -> 128 result (13.6 -> 11.1 ms) though the two probes differ in allocator env, run once each, and the figure is one in-flight band | Row removed from the README (the post no longer cites it); docs/notes.md states the 28-39 band, one warm step each, max_num_seqs 32 vs 64, the allocator difference and the command | done |
| R1-5 | readme | medium | docs/results.md, results/README.md and analysis/summary.py were still template (placeholder headings, env.tsv and summary.py sentences, empty AUTO blocks) | Template text removed; results.md gets a Setup and provenance section (Colab TPU v5e-1, versions from p0_latest_freeze.txt, Tunix 9fab9073 + 0001-0008, 0009 only for PLE-on-host probes, md5 baseline, recipe 5d03937, how numbers are read, raw folder to runtime table); results/README.md describes the real files | done |
| R1-6 | code | medium | Template leftovers (bench/example.py, bench/harness.py, scripts/run_all.sh, analysis/summary.py, analysis/plots.py, the template test) beside the real pipeline; plain pytest failed with 6 collection errors (jax not installed); unused cover candidates committed | Template files and test removed; tests/test_post_numbers.py runs post_numbers.py on committed files and checks it equals the AUTO:post block; conftest.py skips the rl/ tests when JAX is absent; README Development section | done; cover candidates left for the owner (cover choice) |
| R1-7 | code | medium | Working notes (brief, plan, ledger, journal, reviews) and 26 queue_r3* scripts sit in the tree, no archive/; journal has local machine details | Not moved: the move to archive/ happens when the owner decides to go public (list in the R1 report) | open (publish time) |
| R1-8 | provenance | low | Failed runs not listed in docs/results.md (empty failures block) | Failures table generated from the raw dirs (last step, crash text) with causes from inventory.md and the journal: pq_r1, pq_r4, e1e_naive_latest_try2_host_oom, spd_v2_c64_b8192 | done |
| R1-9 | reproduce | low | Reproduce applies 0001-0008 without saying 0009 is left out | Verified (journal 2026-12-04, scripts/rebuild_runtime.sh: E3a' ran e3917fff = patches up to 0008); README step 1 says so; Reproduce now copies switch_flags_step5.txt to the runtime and uses `post_numbers.py --write` | done |
| R1-10 | text | high | Post's page-size sentence said 32 games in flight instead of 64 (it was max_num_seqs) and dropped the allocator caveat | The current post no longer has the sentence; caveats kept in docs/notes.md | done (post, before R1) |
| R1-11 | code | medium | Same as R1-2 (post numbers not in results.md) | See R1-2 | done |
| R1-12 | scope | medium | brief.md and plan.md still describe the engine speed-up thread | brief: speed-up clause and fix-by-fix line struck, H6 not tested (owner 2026-12-05), busy share out of the promise, Structure table = the current post; plan: O1 partial (pq_m1/r1b/r2/r3), O2, O3, E1f, E2, E4, C1 not run; E1A marked done in part, since results/raw/e1a_v2_* exist | done |
| R1-13 | text | low | The 18% per-token figure is from one band and one warm step | README row removed; notes.md gives the band and caveats | done |
| R1-14 | text | low | The 32 held-out boards are 22 distinct layouts; the held-out mix looks easier than training for both models | results.md layouts line shows 22 distinct; the per-board count over 22 layouts and any post wording are not changed here | open (post owner) |
| R1-15 | code | low | results.md template scaffolding, no provenance table | Same fix as R1-5 | done |
| R1-16 | text | low | "engine took 14.07 GiB" said to come from a mid-generation reading of e1a_v2_small_b (13.80 at engine ready) | Refuted: 14.07 is rl_engine_ready of the main run e3ap_v2 at all four process starts; the memory table says so | done (refuted) |
| R1-17 | scope | low | Brief's promise still lists the decode windows' busy share | Dropped from the promise | done |
| R1-18 | scope | low | results.md rows that back no post sentence (pq_r1, pq_r3, template) | Template removed; probe table labeled "not cited in the post" | done |
| R1-19 | scope | low | 54 scripts, many one-off queues | Deferred with R1-7 | open (publish time) |

Tests after the fixes: `.venv/bin/python -m pytest -q` 1 passed (rl/ tests skipped without JAX).
`scripts/check_secrets.sh`: no secrets (hits are header names and an empty `--ServerApp.token=`);
home paths only in history (e6e9c93, and a placeholder home path in the removed template
test).
