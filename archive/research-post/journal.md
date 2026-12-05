# Journal

## Round 0: intake and probes, 2026-12-03

- **Ran:** probes P0-P4 (results/probe/), no experiments.
- **Compute:** Colab v5e-1 `vr-dff3` (Pro; allocated by the user about 08:45 UTC, idle until 09:37).
  Probes from 09:37 UTC. The v5e-1 unit rate is not exposed by the Colab tool; assumed at most
  5 units/h (as in earlier runs).
- **Environment notes:**
  - Colab sets `UV_SYSTEM_PYTHON=true`, so the first `uv pip install` ignored the activated venv
    and installed tunix@144717f into the runtime's system Python 3.13 (jax 0.11.2 -> 0.11.0,
    libtpu 0.0.50 -> 0.0.44.1, transformers 5.23 -> 5.12.1, flax 0.11.2 -> 0.12.8). The runtime is
    ours and is reset on reallocation; all probes use the venv (`/content/rl/venv`, Python 3.12,
    the recipe's versions). Log: results/probe/install_system_env_accident.log. Install script
    now passes `--python` (results/probe/p0_install.sh).
  - `kernels` 0.19.1 in the venv breaks `import transformers.activations` (vLLM import path);
    uninstalled.
  - Cold disk reads at 15-30 MB/s: the first bf16 load took 320 s; from /dev/shm 19 s.
- **Decisions:** working repo name `agentic-rl-v5e`; recipe pinned at
  windmaple/planestrike-gemma4-rl@5d03937 with its tested versions (tunix@144717f, jax 0.11.0,
  libtpu 0.0.44, vllm-tpu 0.29.0) so the only change is the hardware and what it forces.
- **Probes after P3/P4:** LoRA step written with nnx.jit over the module needs 17.5-18.8 GB of
  temporaries regardless of length (a weight-sized copy); split state brings it to 3.25-4.77 GiB.
  vLLM warm start 388 s; decode 122-1,281 tok/s over 1-64 requests, dip at 24.
- **Review:** plan review P1: 11 gaps from 3 lenses (high 5, medium 5, low 1), all checked in this
  session against the files (no Workflow tool, no separate skeptics); 0 refuted, 1 partly
  ("recipe lr is 3e-6": the published command uses 2e-6). All folded into brief and plan.
- **Decisions:** user: one v5e-1 only, no v6e run (coordinator message); promise split into a
  train-curve pair and a held-out pair; E3 length set by the cap, not fixed at 100; E4 decides by
  policy movement; E1 adds Tunix's `offload_to_cpu=True` before any custom scheme.
- **Compute so far:** runtime up since about 08:45 UTC (user allocation); my probes 09:37-10:50
  UTC, about 1.2 h, at most about 6 units at the assumed rate (about 10.5 units since allocation).
- **Next:** Gate A.

## Round 2: experiments (E1 ladder), 2026-12-03

- **Gate A** recorded in brief.md (no unit cap, all bf16, switch-time focus, title, voice "I",
  repo private on GitHub).
- **E1 so far** (runs under /content/rl/runs on the runtime; pulled into results/raw at round end):
  - (b) LoRA r16 bf16 actor + vLLM, recipe settings at mesh (1,1): first try with the recipe's
    dummy-weight vLLM init was killed by the host OOM killer (exit 137; 47 GB RAM, 9.6 GB of it
    the /dev/shm model copy). With real-weight init: vLLM's weight load fails at
    `language_model.layers.26.mlp.down_proj.weight` (RESOURCE_EXHAUSTED, 22 MB free) with the actor
    holding 8.71 GiB.
  - (c0) + `offload_to_cpu=True`: the same failure at the same tensor; Tunix's flag does not cover
    vLLM (rl_cluster.py "TODO(linchai): maybe support offloading for vllm rollout").
  - (e) naive time-sharing (rl/timeshare.py): actor base to pinned host in 5.8 s (8.66 GiB),
    vLLM loads beside the LoRA params with a 272,880-token KV pool at util 0.85. Running.
- **Housekeeping:** an orphaned vLLM EngineCore from P3 held the TPU for 32 min (P3 exits with
  os._exit); killed. Probe and run scripts must kill engine children.

## Round 3: move to the latest releases (2026-12-03, from 11:40 UTC)

User decision: run on the latest releases instead of the recipe's pinned stack, since upstream bugs
must be checked against latest anyway. Runs on the pinned stack (venv, tunix@144717f, vllm-tpu
0.29.0) stay as records.

- Latest releases do not all install together. vllm-tpu 0.34.0 pins tpu-inference 0.34.0, which
  pins jax/jaxlib 0.11.2, libtpu 0.0.48, flax 0.12.10 (and qwix 0.1.2). google-tunix 0.1.8, the
  latest PyPI release (2026-11-20), requires jax<0.11.1. Tunix main allows jax<0.12, so the second
  venv (venv_latest) uses Tunix main @ 9fab907 (2026-12-02) with qwix 0.1.10 (Tunix needs >=0.1.6).
  Install took under 20 s from the uv cache; `kernels` is no longer pulled in.
  Script: results/probe/p0_install_latest.sh; versions: results/probe/p0_latest_freeze.txt.
- Upstream list rechecked by code reading on Tunix main (docs/upstream.md): U1, U2, U3 still there;
  U4 still reproduces (vllm-tpu 0.34.0 still pins nixl 0.3.0, no cp313 wheel); U5 not hit.
- Tunix main added `WeightPlacement` (rl_cluster.py:85): with `rollout_engine="vanilla"` on the
  actor's mesh and dtype, actor and rollout hold the same arrays (`SHARED`, sync is a no-op, LoRA
  allowed). User asked for it as a rung: E1v in plan.md.

### E1 (e) naive time-sharing, pinned stack (run e1e_naive, 11:27-11:44 UTC)

- vLLM engine ready at 478 s (8.66 GiB weights + KV at util 0.85; HBM 13.7 GiB; host RSS 28 GiB
  with the actor base parked in pinned host memory).
- Step 0 rollout: 1 board x 2 games done at 942 s (first generate call 116 s, mostly first-call
  compiles).
- `switch:to_train` worked: 6.30 s total = KV free 0.003 s + vLLM weights to host 3.85 s + actor
  base to chip 2.45 s; HBM 13.74 -> 9.06 GiB.
- Then the train step failed: `RESOURCE_EXHAUSTED ... HLO temporaries (18.08G) exceeds available
  HBM (15.75G)`. This is P4b's finding inside Tunix: `PeftTrainer` jits the step with `nnx.jit`
  over the whole module (tunix/sft/peft_trainer.py:677 on main), and the module's frozen base is
  not donated, so it is rewritten into new buffers. `switch:to_rollout` was never reached.
- The process hung after the crash and was killed (process only).
- Next, on the latest stack: P4b with the module donated (`fwd_donate`, `grad_donate`), then (e)
  again with `--donate_model 1` if donation removes the copy.

### Latest stack: first probes (11:46-11:50 UTC)

- P2 bf16 load: 8.66 GiB, 6.9 s from /dev/shm, peak 8.66 GiB (jax 0.11.2).
- P4b at 2,048 tokens: the module-level `nnx.jit` still needs 17.53 GB (forward) and 18.66 GB
  (LoRA gradient) of temporaries; with the module donated, 1.11 GiB and 3.25 GiB, the same as the
  hand-split step (3.24 GiB, 0.295 s). So the fix for the (e) crash is one donated argument in
  Tunix's train step: `--donate_model 1` (docs/upstream.md U6).
- Tunix main has its own colocated hand-off now (rl_cluster.py:366 `release_rollout_for_training`,
  :404 `maybe_restore_rollout_for_generation`, called around training by the agentic learner at
  agentic_rl_learner.py:1191). With LoRA and vLLM it would sync only LoRA leaves (U1, U3), so
  timeshare.install turns both into no-ops and keeps its own switches.

### Runtime lost (12:35 UTC)

- Runtime vr-dff3 is gone (`get_runtime`: not found; `list_runtimes`: empty), found at 12:35 UTC
  while the latest-stack probe batch was running (P4b at 11,776 tokens, then P3). Up from about
  08:45 to at most 12:35 UTC: at most 3.8 h, at most 19 units at the assumed 5 units/h.
- Lost with it: both venvs, /dev/shm model copy, the logs of runs not yet pulled (latest_probes
  full logs; the P2/P4b result lines were saved from the poll output to
  results/raw/latest_probes/). No training checkpoint existed yet.
- Re-requesting a v5e-1 every 2 min (the first requests: "operation timed out", then "service
  currently unavailable"). scripts/bootstrap_runtime.sh rebuilds the latest stack, the recipe and
  the model cache on the new runtime.

### Second runtime loss (13:12 UTC) and a guess at the cause

| runtime | up | lost (found) | lifetime | last kernel call (execute_code) | idle kernel before loss |
|---|---|---|---|---|---|
| vr-dff3 | about 08:45 | between 11:50 and 12:35 | 3.1 to 3.8 h | about 11:49 (probe launch) | at most about 45 min |
| r-ae65372d | 12:41 | between 13:00 and 13:12 | about 30 min | 12:44 (queue launch) | about 15 to 30 min |

Both times the chip and CPUs were busy with `nohup` jobs and the proxy file API was polled every
30 s; neither counts as activity, it seems. In the 3 h vr-dff3 lived, I called execute_code every
few minutes. Best guess: Colab reclaims a runtime whose Jupyter kernel is idle (no running cell, no
browser frontend) after roughly 30 to 45 min on this TPU tier, whatever background processes do.
Less likely: compute units ran out (the tier is still Pro and new v5e-1 runtimes are granted at
once, so not exhausted), or v5e capacity preemption (no notice either way).

Countermeasures on the third runtime (r-b74890c5, 13:13 UTC): a cell that never returns (writes
a timestamp to runs/keepalive.log every 60 s), so the kernel is always busy; and
scripts/colab_pull.sh mirrors /content/rl/runs every 90 s into .cache/runs_mirror/<runtime>/, so a
loss costs at most 90 s of logs. If this runtime also dies within an hour with the kernel busy,
the idle guess is wrong; stop retrying and report.
Units so far: at most 3.8 + 0.5 + running h, so at most about 22 units by 13:13 at 5 units/h.

### Third runtime loss (about 13:44 UTC): retries stopped

- r-b74890c5: created 13:10 (uptime 3 min at 13:13), last keepalive line 13:43:38, gone by 13:48.
  Lifetime about 34 min, with the kernel busy the whole time (the keepalive cell was running).
  So the idle-kernel guess is wrong.
- It died about 25 s after `e1e_naive_latest` loaded the actor (host RSS 16.6 GiB; /dev/shm holds
  the 10 GB model). r-ae65372d died during P3 (vLLM alone), not during a trainer run, so host RAM
  is not a consistent explanation either.
- What the three have in common: vr-dff3 was allocated by the user in the Colab web UI and lived
  3 to 4 h; both runtimes created through the Colab MCP API (`create_runtime`) died about 30 to 34
  min after creation, whatever ran on them. Best guess: an API-created runtime needs a client
  keepalive that the web frontend sends and the MCP tools don't (or a short lease for API-created
  TPU runtimes); `get_runtime` was not called on them between creation and death, so a token
  refresh as keepalive is untested.
- Saved before the loss by the 90 s mirror: P4b at 11,776 tokens (donated 4.78 GiB; split 4.78
  GiB, 1.98 s), the full P3 on vLLM 0.34 (results/raw/latest_probes/). Not run: (e) and E1v on
  the latest stack.
- Stopped re-requesting (third loss within an hour); reported for a user decision.
- Units: at most about 3.8 + 0.6 + 0.6 = 5 h, at most about 25 units at 5 units/h.

### Fourth request round (from 13:52 UTC)

User decision: keep Colab alive rather than give up. Colab FAQ: on Pro, idle timeouts apply even
while code runs (continuous background execution is Pro+), and "idle" means no client activity;
the API docs ask clients to refresh the token with GetRuntime before it expires. Plan for the next
runtime: get_runtime every 5 min, a small execute_code every 10 min, scripts/hostmon.sh logging
host memory each minute (to test the host-OOM explanation), the 90 s mirror, and the queue
(e) -> E1v -> P3 on 0.34 at max_model_len 12,544 (scripts/queue_r3.sh).

Requests: 13:52 to 14:09 UTC, eight `create_runtime` calls for v5e-1: seven "operation timed
out" with nothing created (`list_runtimes` empty), then "Precondition check failed"
(FAILED_PRECONDITION: no capacity, quota, or too many runtimes), while `list_runtime_specs` still
lists v5e-1 as eligible. Retrying every 2 min.

### Fourth runtime: agrl-v5e-a7 (europe-west4), granted 14:42 UTC

Series B (user: every 2 min, 30 attempts, readable runtimeIds): attempts 1 to 6 from 14:29 timed
out with nothing created; attempt 7 at 14:41 granted `agrl-v5e-a7` in europe-west4 (the earlier
runtimes were us-west4). In all, 23 requests over 1 h 50 min since the third loss.
Keepalive per skills/colab-runtime: get_runtime every 5 min (token rewritten to .cache/colab.env),
a short execute_code every 10 min, hostmon.log each minute, the 90 s mirror. Bootstrap and the
queue (e, E1v, P3 at 12,544) started at 14:43.
- API break on Tunix main: `GRPOConfig(exact_token_continuity=...)` no longer exists ("unexpected
  keyword argument"); the option is gone from the code base (no reference left on main). The
  trainer now drops options the installed config class lacks and logs them
  (`config_options_dropped`). Both queued runs stopped there at about 30 s; P3 at 12,544 runs
  first, then queue_r3b reruns (e) and E1v.

#### Dropped config keys on Tunix main, checked against its history

Only one key is dropped by `_known_kwargs` for the recipe's settings:

| key | recipe | removed in | what replaced it | main's behavior vs the recipe |
|---|---|---|---|---|
| `GRPOConfig.exact_token_continuity` | `True` | google/tunix 866ae419 ("Code update", 2026-11-09; also dropped from `RolloutConfig` in tunix/common/configs.py) | nothing: the continuity path is now unconditional. `TrajectoryCollectEngine` tracks tokens whenever both `tokenizer` and `chat_parser` are given (`_tracks_tokens`, trajectory_collect_engine.py), later turns are prompted with the recorded `prompt_token_ids`, and the GRPO learner always builds `prompt_mask`/`token_mask` by length (agentic_grpo_learner.py) | same as `True`: the agentic learner passes `tokenizer` and `chat_parser` to the engine (agentic_rl_learner.py:635-636), and the recipe sets `return_logprobs=True`, which the removed check required |

So no equivalent needs setting. The removal was a breaking constructor change with no deprecation
path (an old config raises `TypeError`), in a commit titled only "Code update"; the behavior
itself is the old default for this recipe. Logged as U7 in docs/upstream.md (low priority:
deprecate first or accept and warn). Any key dropped later gets a row here before a run whose
numbers go in the post.

### Host RAM guard (15:19 UTC)

Host RAM is the next constraint (47 GB host). During (e)'s vLLM load at 15:19: trainer process
VmRSS 35.7 GiB = RssAnon 26.1 GiB (Python, the parked pinned frozen base 8.66 GiB, vLLM's load
path, XLA) + RssShmem 8.9 GiB (the mmapped /dev/shm checkpoint, the same pages as the 9.8 GB in
/dev/shm, not extra) + file 0.7 GiB; MemAvailable 9.5 GiB.
- scripts/hostguard.sh on the runtime: if MemAvailable < 3 GiB, kill the trainer, vLLM and
  probe processes before the kernel OOM killer or Colab takes the VM, and log it
  (runs/hostguard.log); also logs the RSS split each minute.
- Events now carry `host_anon_GiB`, `host_shmem_GiB` and `host_avail_GiB`; the trainer runs
  `gc.collect()` after the engine is built (`after_gc`), and `--free_shm 1` keeps the checkpoint
  only on disk (/content/rl/hf) once the actor and vLLM have loaded (run.sh restores /dev/shm for
  the next job). To use from the next (e) attempt on.

### (e) on the latest stack, try 2: host RAM ran out at the first switch (15:26 UTC)

Run e1e_naive_latest (donated train step, Tunix main, vLLM 0.34; records in
results/raw/e1e_naive_latest_try2_host_oom/):
- vLLM engine ready at 654 s (latest stack; 478 s on the pinned stack), HBM 13.67 GiB.
- Step 0 rollout (1 board x 2 games): first generate call 83 s; all games done at 1,054 s.
- At the first `switch:to_train` (vLLM weights to pinned host, actor base to the chip) the
  trainer's RSS went from 37.0 to 45.6 GB and MemAvailable fell to 142 MiB; hostguard killed the
  trainer at 15:26:59 and the VM survived. Before the switch: RssAnon 27.4 GB (of which 8.66 GB the
  parked base), RssShmem 8.9 GB (the /dev/shm checkpoint), MemAvailable 8.3 GB: not enough for
  vLLM's 8.66 GB weights to land on host while the base's host buffers are still held.
- This is very likely what took the third runtime (r-b74890c5): it vanished about 25 s after the
  same trainer loaded its actor, with no guard; the host OOM then takes the whole VM. The first
  two losses still look like idle reclaim (no trainer running at the time of r-ae65372d's loss).
- Host budget, one v5e-1 (47 GB): checkpoint in /dev/shm 9.8 + parked frozen base 8.7 + vLLM
  weights parked during training 8.7 + about 18 GB of other anonymous memory in the trainer
  (Python, vLLM's load path, warm-up compiles with 16 workers) = more than the host has.
- Next attempt (queue_r3c, after E1v): `--free_shm 1` (checkpoint on disk only after load, frees
  9.8 GB), gc + `malloc_trim` after the engine is built, 4 warm-up compile workers instead of 16.

### Section 5 direction (user, 15:45 UTC)

Either make Tunix's engine fast with vLLM's patterns (A: `vanilla_v2`, which already has
continuous batching and a paged KV pool, with one shared copy and LoRA in the forward) or give
vLLM one weight copy (B: (e2) and (f)). One table, main-run engine = fastest full step that fits.
Found so far: vanilla_v2 is excluded from sharing for LoRA actors by one condition
(rl_cluster.py:337-343) and its runner already accepts LoRA-only updates (model_runner.py:510);
sharing also needs a train step that keeps the frozen base arrays alive (split jit), since the
donated step (`--donate_model`) replaces them every step. Plan row E1A.

### E1v first results and a queue mishap (15:45-15:50 UTC)

- E1v test size (1 board x 2 games, vanilla engine, `WeightPlacement.SHARED`): engine ready at
  36 s (no vLLM build), HBM 8.8 GiB with one copy, peak 11.5 GiB during rollout; the 2-game
  rollout took about 750 s; `update_actor` 11.06 s (donated step); then `jit__eval_step` failed
  with 18.08 GB of temporaries (Tunix's eval step copies the model too; added to U6).
- Fix: rl/split_step.py jits train and eval steps over split (frozen, rest) states (the frozen
  base is an input only, so the arrays the shared rollout holds stay alive); CPU test
  tests/test_split_step_cpu.py passes on the runtime (frozen array unchanged, LoRA updated, loss
  2.07 -> 0.80, eval ok). E1v at the recipe's size (8x8, concurrency 24) restarted with
  `--split_step 1` at 15:46.
- Mishap: killing the old E1v-8x8 queue wrote its done-flag, so the queued (e) retry, (e2) and P5
  all started at once and failed with "TPU already in use" (seconds each, no data lost; the 8x8
  run's stdout.log was truncated by one of them, its events.jsonl is intact). Replaced by one
  sequential queue (scripts/queue_r3f.sh) that waits for any trainer to exit. Also hit again:
  `pkill -f <pattern>` inside a `bash -c` whose command line contains the pattern kills that
  shell itself.
- First gen_stats of E1v 8x8 (after 3 min, includes first-call compiles): 26 calls, 10,262
  tokens in 169 busy seconds = 61 tok/s with 24 calls in flight (vLLM at 24: 737 tok/s).
- E1v 8x8 at 600 s: 172 calls, 65,698 generated tokens, 24 calls in flight; cumulative 113.5
  tok/s per busy second, 128 tok/s between 340 and 600 s (after compiles). vLLM 0.34 alone at 24
  requests: 737 tok/s (P3). HBM 10.3-12.5 GiB in use, peak 14.2 GiB (shared copy 8.8 + 24
  per-call caches); host available 13-15 GB. 382 tokens per call so far.

### Legacy vanilla out; vanilla_v2 first (16:00-16:20 UTC)

- User decision: the legacy `vanilla` engine is out of the study (not in the post or the table);
  only `vanilla_v2` (Tunix's current native engine, tunix/experimental/generate) and vLLM are
  compared. E3a = vanilla_v2, E3b = vLLM. E1v 8x8 was stopped at 784 s of rollout (252 calls,
  88,612 tokens, 116 tok/s per busy second at 24 in flight); its logs stay as a superseded note.
  queue_r3f (vLLM (e) retry, (e2), P5) was stopped before it started; vanilla_v2 goes first.
- Fixes to make vanilla_v2 run go on a local Tunix branch, not monkeypatches: `../tunix-v5e`,
  branch `v5e-fixes` off main @ 9fab9073, push disabled, patches exported to `patches/tunix/`,
  installed on the runtime with `uv pip install --no-deps` (docs/upstream.md, "Tunix fix branch").
- P6 (vanilla_v2 alone on a Tunix-built Gemma 4 E2B, no LoRA, hbm_utilization 0.9, max length
  12,544) failed on the first engine step: `PydanticSerializationError` from Tokamax's autotuning
  cache-miss log (no entry for "TPU v5 lite"; Tunix passes `out_dtype` as a numpy dtype and the
  op types it `Any`). Fix 0001 (U8, Tokamax side U9): leave `out_dtype` None when it is the query
  dtype. With it the engine runs; the LoRA variant failed the same way before the fix.
- Fix 0002 (U6 as a Tunix change, replacing rl/split_step.py's monkeypatch): PeftTrainer jits
  LoRA train and eval steps with the frozen base as input only. Whole tests/sft/peft_trainer_test.py
  passes on CPU (91 tests, new test included).
- P6 first numbers after fix 0001: concurrency 24, first call 446.8 s (compiles included), and
  only 88 tokens generated in total (3.7 per request): outputs look truncated or wrong. Diagnosing
  with sample texts at concurrency 2 before measuring throughput.
- P6d (16:20-16:26): greedy (top_k 1), one short chat prompt, max length 1024. Tunix's legacy
  sampler, vanilla_v2 with Tunix's pure-JAX paged attention, and vanilla_v2 with the Tokamax kernel
  give the same 24 tokens ("Here are three colors of the rainbow: **Red, Orange, and Blue**...").
  So the forward is right in that setting; P6's 3-4 token replies (`<turn|><turn|>\n<eos>`) come
  from something P6 had and P6d did not: sampling at temperature 0.7 with `top_k=0` (the run's
  setting), the long prompt, or the 12,544-token / 64-sequence engine. P6e isolates them, after a
  TPU test of the Tokamax kernel against the JAX path at Gemma 4 E2B's layer shapes.
- Fix 0003 (U10): a LoRA actor shares its weights with vanilla_v2 when the shardings already match
  (one chip) instead of loading a second copy; unit test passes, chip check pending.
- Fix 0004 (U1, coordinator request): exact path match in the Gemma 4 vLLM mapping; unit test
  fails before, passes after. PR ready.
- rl/train_v5e.py: `--rollout_engine vanilla_v2` with server mode (the agent loop's concurrent
  games share one batch), `--v2_hbm_utilization`, `--v2_max_num_seqs`, `--v2_max_batched_tokens`.
- TPU kernel test (16:28-16:41, tests/models/paged_attention_test.py `PagedAttentionTpuTest`, the
  GPU test's cases run against the Tokamax kernel, plus Gemma 4 E2B layer shapes): 21 pass, 17 fail
  at rtol/atol 0.02. 16 of the 17 differ in 0.2-2.8% of elements by at most 0.06-0.28 on N(0, 1)
  bf16 inputs: bf16 rounding inside the kernel, not a wrong result (the GPU test's tolerance assumes
  fp32 accumulation). The 17th, `test_padding_and_inactive`, differs in 49% of elements: the rows
  of padding tokens and the inactive sequence, whose outputs are unspecified. No kernel bug found.
- P6e (16:29-16:44): vanilla_v2 is token-exact with the legacy sampler for the long Plane Strike
  prompt at max length 12,544 with the Tokamax kernel, and `top_k=0`, temperature 0.7 samples a
  sensible reply. So neither sampling, the prompt nor the 12,544 length breaks it; left: more than
  one sequence per batch, or P6's engine sizes (64 sequences, 2,048 batched tokens, 512-token
  prefill chunks, 0.9 HBM). P6f tests those.
- P6f (16:45-16:55): two identical greedy requests in one batch, and the P6 engine sizes (64
  sequences, 2,048 batched tokens, 512-token chunks, 0.9 HBM, 12,544 max length), both give the
  same correct tokens. The P6 "garbage" was my probe: it appended " (game i rep)" after the chat
  template's generation prompt, i.e. into the model's own turn, so the model closed the turn at
  once (`<turn|>`). P3 (vLLM) built prompts the same way but set `ignore_eos=True`, which hid it.
  P6 now hides EOS from the engine too (every request decodes 2,048 tokens, as in P3) so the two
  engines' tok/s compare at the same lengths. vanilla_v2 itself showed no correctness problem.
- Queue r3h (on the runtime): P6 throughput (no LoRA, LoRA r16; concurrency 24, 64), then E1A at
  1 board x 2 games, then the recipe's 8x8, both with `--rollout_engine vanilla_v2`.
- P6 vanilla_v2 alone, no LoRA, 0.9 HBM, max length 12,544, 64 sequences, EOS ignored (2,048 tokens
  per request, as P3), num_scheduler_steps 1 (17:00-17:11): concurrency 24: 123.6 tok/s on the
  first call (compiles), 404.7 on the second; concurrency 64: 587.0 first, 3,677.8 second
  (131,072 tokens in 35.6 s). HBM 14.17 GiB in use after engine build (weights 8.7 + pool), peak
  14.37. Engine build 0.4 s (no separate load: it runs the model it is given). vLLM 0.34 alone at
  12,544: 737 (24) and 1,276 (64). The 64 number is far above vLLM's and above vanilla_v2's own 24
  number per step, so I don't trust it yet: two reps are too few when the first one compiles; the
  NSTEPS=8 run repeats both. Host RSS of the probe grew to 20.6 GB by the end (outputs kept).
- P6 again with num_scheduler_steps 8 (17:11-17:40). No LoRA, two reps: c24 121.8 then 526.2;
  c64 833.2 then 3,660.0. LoRA r16 in the forward, three reps: c24 98.8, 392.7, 2,006.2; c64 640.6,
  3,623.0, 3,622.5. So the first two calls at a new concurrency still compile (about 500 s and
  100 s at c24; the persistent compile cache did not remove it), and the steady state is the third
  rep at c24 and the second and third at c64, which agree to 0.1%. Steady vanilla_v2 with LoRA:
  about 2,000 tok/s at 24 and 3,620 at 64, against vLLM 0.34's 737 and 1,276 (P3, same model,
  length 12,544, 2,048 tokens per request with EOS ignored). The c64 numbers with and without LoRA
  are within 1%. HBM: 14.17 GiB in use after engine build, peak 14.40 GiB. Host RSS of the probe
  process grows during the runs (22.7 GB at the end of the LoRA run), to watch in E1A.
- P6 no LoRA, num_scheduler_steps 32 (17:40-17:56), three reps: c24 99.3, 410.1, 2,050.6; c64
  636.8, 3,664.5 (and a third). Scheduler steps 1, 8 and 32 give the same steady state (c64 3,678,
  3,660, 3,665; c24 2,051 at 32, 2,006 with LoRA at 8); what changes is nothing measurable, so
  E1A uses 8.
- E1A small (1 board x 2 games, vanilla_v2, Tunix branch with fixes 0001-0004) started 17:55: the
  RL engine was ready 1.3 s after `before_rl_engine` (28 s into the run), HBM 8.71 GiB before
  (actor, one copy) and 14.17 GiB after (+5.46 GiB KV pool, no second weight copy: placement
  SHARED).
- E1A small, first try (17:55-18:09): killed by hostguard (host MemAvailable under 3 GiB) before
  the step finished. The rollout ran at 0.6-0.9 tok/s: 581 tokens in 680 s. Every new step shape
  compiled (8 compiles, about 90 s each: token buckets 1, 2, 8, 64, 128, 256, 512 and the decode
  loop), and host RSS grew about 2.6 GB per compile, from 11 GB to 34 GB. The persistent cache did
  not help because the KV page count is part of every compiled shape and it changes per run
  (19,561 here, 19,237 in the 8x8 run, 19,884 and 20,084 in P6): the budget subtracts the HBM in
  use at start. E1A 8x8 started 18:09 hit the same pattern (new cache entries, RSS 11 to 23 GB in
  5 min); I stopped it at 18:16.
- Fix 0005 on the Tunix branch (U11): `rollout_vanilla_v2_device_size_gib` pins the KV size, so the
  shapes and cache keys repeat. `--v2_device_size_gib 5.0` in the trainer (the util-0.9 pool was
  5.46 GiB). Queue r3j (18:20): E1A small then 8x8 with the fixed pool, `--free_shm 1` (9.6 GB of
  host RAM back), and tcmalloc preloaded to test whether the per-compile RSS growth is glibc heap
  retention.
- E1A small with the fixes (`e1a_v2_small_b`, 18:15-18:47): **the first full GRPO step with
  vanilla_v2 on one chip, exit 0.** One model copy (placement SHARED, U10): HBM 8.71 GiB with the
  actor and LoRA, 13.80 GiB with the engine and its fixed 5 GiB KV pool (18,204 pages), peak
  14.08 GiB through `update_actor`. The run played 4 train games (the step's board and the next one, which
  the rollout starts ahead) and an initial eval of 16 games (`eval_every` does not skip the step-0
  eval), 112,068 tokens in all. Wall time 27 min, nearly
  all compiles: 12 model-step shapes and the decode loop at about 1.5 min each, then the train and
  eval steps; `update_actor` took 94 s with its compile. Once the shapes were compiled the rollout
  ran about 520 tok/s with 16 games in flight. With tcmalloc, host RSS grew about 1.5 GB per
  compile (2.6 GB with glibc), to 33 GB at the end; `--free_shm 1` kept 14 GB available. U10 marked
  PR ready. E1A 8x8 (`e1a_v2_8x8_b`) started 18:47 on the same cache: its new cache files will show
  whether 0005 makes the cache hit.
- E1A 8x8 (`e1a_v2_8x8_b`, 18:47-19:14): the rollout finished, then the run crashed in
  `update_actor`. Rollout: 128 games (64 train for the step's 8 boards, 64 eval for the step-0 eval)
  and 691,461 tokens in 1,499 s busy, 24 games in flight. After the warm-up it ran 800 to 1,340
  tok/s between compile stalls (540-830 s: 233k tokens in 290 s; 1,280-1,521 s: 324k in 241 s).
  HBM peak 14.19 GiB. Cache check for fix 0005: this run traced 9 step shapes in its first 10 min
  and wrote one new cache file, against 13 compiles in `e1a_v2_small_b`, so the cache hits now. A
  hit still costs about 70 s per shape (20 s of tracing the 35 attention layers, then lowering and
  loading), so the warm-up went from about 20 min to about 9. A few new shapes still compiled
  mid-rollout (1,056-1,280 s: 19k tokens in 224 s).
- The crash: `RESOURCE_EXHAUSTED ... HLO temporaries (16.98G) exceeds available HBM (15.75G). HLO
  module: jit_pure_eval_step.` Tunix runs the step-0 eval (0 % eval_every is 0) and its loss pass
  takes a whole group of 8 eval games at once, not micro-batches; the small run had groups of 2
  and fit. In-training eval is off for E3 by plan, so `--eval_every 0` now passes no eval set
  (Tunix then skips the step-0 eval). Logged as a candidate upstream gap (eval loss not
  micro-batched). E1A 8x8 relaunched as `e1a_v2_8x8_c` at 19:20 (queue r3k).
- E1A 8x8 third try (`e1a_v2_8x8_c`, 19:20-19:41, no in-training eval): the rollout of the step's
  64 games finished in 20 min (generate from 22 s to 1,221 s; 369,786 tokens; about 8 min of it the
  warm-up, the cache hitting as in the run before). 16 of 64 games won, mean length 21.5 turns, 50
  of 64 at the 23-turn cap. HBM peak 14.17 GiB. Then `update_actor` failed in the train step itself:
  `RESOURCE_EXHAUSTED ... HLO temporaries (31.07G) exceeds available HBM (15.75G). HLO module:
  jit_pure_train_step.` Tunix's agentic learner slices the batch into micro-steps of
  `train_micro_batch_size * num_generations` sequences
  (tunix/rl/agentic/agentic_rl_learner.py:1253-1272), so the smallest micro-step is one whole group
  of 8 games, up to 8 x 12,544 tokens. The small run's groups of 2 fit (peak 14.08 GiB). This is
  not about the rollout engine: the recipe's 8-game groups have never been through a train step on
  one chip with any engine (the vLLM runs stopped earlier). Getting past it needs micro-steps
  smaller than a group (a Tunix change: slice by sequences and scale gradient accumulation to
  match), or shorter groups. Stopped here to report (about 2 h of Tunix changes so far).
- Coordinator (19:46): go with sequence-level micro-batches, exact, recipe's 8x8 unchanged, then
  the 8x8 step on vanilla_v2 and on vLLM (e2) for a measured full-step time each.
- Tunix fix 0006 (U12, a726061a): `train_micro_batch_splits` slices each group into equal slices
  of games and scales gradient accumulation. No normalizer has to be passed in: Tunix's GRPO loss
  already returns an unreduced sum and a denominator, the trainer divides the summed gradients by
  the summed denominators, and every aggregation mode's denominator is additive over sequences.
  CPU test (34 cases, grads allclose against the whole-group step) passes on the runtime.
  Trainer flag `--train_micro_batch_splits`; E1A 8x8 with 8 one-game micro-steps
  (`e1a_v2_8x8_d`) started 19:52.
- 0006 regression check on the runtime (CPU, each file in its own process): agentic_rl_learner_test
  14 passed (two mocked configs gained the new field), agentic_grpo_learner_test 44 passed,
  rl_learner_test 13 passed, rl_cluster_test 53 passed and the same 2 known failures as before.
  Queue r3m (vLLM (e2) d2d at 8x8 with the same splits) waits behind r3l.
- `e1a_v2_8x8_d` (vanilla_v2, splits 8): rollout of the 64 games 550 s of generation (HBM peak
  14.16 GiB), then the 8 `update_actor` calls (one per group, 8 one-game micro-steps each): 88 s for
  the first (compile), 16.0 s each after (2 s per one-game micro-step). Then it hung: no weight
  sync. py-spy: the main thread waited on the data queue for more groups. Cause, in my 0006: the
  learner counts micro-steps to decide when a mini-batch is done, one per `update_actor` call, so
  with 8 slices per call it waited for 64 calls instead of 8. Fixed (count one per slice) and folded
  into 0006 with two end-to-end splits cases in `test_micro_batch_training` (they hang on the old
  code, pass on the new; the GRPO learner file 46 passed). Killed the run (exit 143) and queue
  r3m; queue r3n reruns the 8x8 step on vanilla_v2 (`e1a_v2_8x8_e`) then vLLM (e2)
  (`e1e2_d2d_8x8`), started 20:31.
- `e1a_v2_8x8_e` (vanilla_v2, the recipe's 8x8, 8 one-game micro-steps, concurrency 24): first
  full steps on one v5e-1. exit 0 after 3 steps. Global step 0: 1316 s (rollout includes the
  engine's warm-up compiles; the first generate call took 362 s), step 1: 459 s, step 2: 416 s.
  Step 1 breakdown: rollout 327 s (all 64 games, last group done 20:58:52), then the 8 update_actor
  calls back to back, 133 s (16 s each, one 21 s). Training only starts once the last group is in.
  HBM peak 14.17 GiB, host RSS 23.8 GiB. Rollout rate while games run ~1,200 tok/s at 24 in flight
  (P6 isolated: 2,006 tok/s at 24); about 890 tok/s over the whole rollout of step 1.
  vanilla_v2 shares the actor's weights, so Tunix never calls sync_weights and `--stop_after_steps`
  (which hooks it) never fires; the run ends at num_steps.
- Coordinator (21:00): make the step faster; find where the rollout gap goes. Added a per-call
  generate log (`gen_calls.jsonl`: start, end, calls in flight, tokens). Queue r3o after r3n:
  `spd_v2_c64` (64 games in flight, same KV), then `spd_v2_c64_s4` (plus 2 games per micro-step).
- Coordinator (21:13): the stale prefix cache is a correctness bug, fix it in 0003. Folded into
  0003 (now f1bff0dd; later patches rebased: 0004 1a844094, 0005 28b32e10, 0006 a726061a):
  `update_actor` resets the rollout's KV whenever the optimizer stepped and weights are SHARED.
  New VanillaRollout test shows the stale generation without the reset and the fresh one with it.
  Steps 1-2 of `e1a_v2_8x8_e` used stale prefix KV (system prompt and any shared prefix); they
  still count as timing data. `--stop_after_steps` no longer needs sync_weights: with shared
  weights a step ends at the learner's per-step metrics call (`step_end` event), which also fixes
  the `step` field in events (it stayed 0 on vanilla_v2). New flag `--v2_prefix_caching`; queue r3o
  now also runs prefix caching off (`spd_v2_c64_nopfx`) to price caching on + flush against off.
- `e1e2_d2d_8x8` (vLLM, d2d time-share, 8x8, splits 8): engine ready after 674 s (warm-up
  compiles), then crashed at the first generate call: vLLM re-reads the model config by path for
  its generation-config sampling defaults, and `--free_shm` had deleted that /dev/shm copy. The
  trainer now leaves a symlink to the disk copy in its place (run.sh removes it before the next
  run). Retry `e1e2_d2d_8x8_b` queued after r3o (queue r3p).
- `spd_v2_c64` (64 games in flight, 5 GiB KV, prefix cache flushed per optimizer step): worse.
  After the warm-up (~400 s at the first call), 1,200-2,600 tok/s for a minute, then 200-300 tok/s
  with 50-64 calls in flight, 25-50 tok/s near the end with 16-30 in flight; one turn (~100 tokens)
  took ~30 s. [Unverified guess, see the correction below the c32 entries:] 5 GiB holds 291k tokens (18,204 pages of 16); 64 game histories don't fit, so the
  prefix cache cannot keep them and each turn re-prefills its whole game through a 2,048-token
  prefill budget. Also 4 new compiles (64-sequence buckets) during the rollout. Killed at the end
  of step 0's rollout (21:43) to save the time; profile in results/raw/spd_v2_c64. Queue r3q
  replaces r3o at 32 in flight (decode buckets already compiled by the 24 runs): `spd_v2_c32`
  (3 steps), `spd_v2_c32_nopfx`, `spd_v2_c32_s4`. analysis/rollout_profile.py reads gen_calls.
- Coordinator (21:45): KV capacity caps multi-turn concurrency; try rung (g), PLE off the chip
  (4.38 GiB lookup-only table) and give the space to KV; log preemptions and KV occupancy.
  Done so far: `rl/engine_stats.py` wraps the vanilla_v2 scheduler (prefill/decode/prefix-hit
  tokens, preemptions, KV pages used per pool, host tier) into kv_stats.jsonl every 10 s, for
  every vanilla_v2 run from `spd_v2_c32_nopfx` on. Found that vanilla_v2 already has a host-RAM
  tier for evicted KV pages (`rollout_vanilla_v2_host_size_gib`, numpy pages), flag
  `--v2_host_size_gib`: cheaper to try than moving PLE, no compile change. `probes/ple_host_bench.py`
  times PLE row lookups with the table on the chip, in pinned host memory read inside jit, and
  gathered by numpy. Queue r3r (after r3q, replaces r3p): the PLE bench, the vLLM (e2) retry,
  then `spd_v2_c64_host10` (64 in flight, 5 GiB on chip + 10 GiB host tier).
- Mirror fix (coordinator noticed it stalled at 21:41): each pass listed and fetched the
  per-trajectory tensorboard folders (one small metrics.json per game, thousands per run), so a
  pass took over 15 min. Now skipped (games.jsonl has the same records); live runs first; growing
  files extended with Range requests; temp file + rename. A pass takes ~80 s; loop every 30 s.
- Lost: the runtime's `spd_v2_c64/stdout.log`. I had uploaded a new run.sh while that run's
  run.sh was still executing; when its trainer was killed, bash went on reading the new file at
  the old offset, ran a garbled line and truncated the log. The copy fetched at 21:42 (before the
  kill) is the one in results/raw/spd_v2_c64. Rule from now on: never overwrite a shell script
  that is running; write a new name.
- `spd_v2_c32` step 0: 1202 s of rollout; new compiles keep landing during it (traces at 21:55,
  21:58, 21:59-22:02, ~70-90 s each), including in the tail, where < 8 calls in flight ran at
  12-50 tok/s for 177 s. Compiles depend on (batch bucket, page-count) shapes the 24/64 runs did
  not hit; later steps reuse them in-process.
- `spd_v2_c32` (32 games in flight, 5 GiB KV, prefix cache on + flushed per optimizer step,
  splits 8): steps 1370 / 407 / 397 s. Step 1 = rollout 278 s (388k tokens, 1,397 tok/s, 26 in
  flight on average, tail with < 8 in flight 27 s) + training 128 s; step 2 = 269 + 128 s. Against
  `e1a_v2_8x8_e` (24 in flight, no flush): 459 / 416 s, rollout ~300 s. About 8 % per warm step,
  all from the rollout. HBM peak 14.20 GiB. Training (8 x 16 s) is now a third of the step.
- `spd_v2_c32_nopfx` (same as c32, prefix cache off): steps 1692 / 919 s. Step 1 rollout 790 s
  (383k generated tokens, 484 tok/s) against 278 s with the cache on and flushed per optimizer
  step: 2.8x the rollout, 2.3x the step. Without the cache every turn re-prefills the whole game
  so far: the scheduler prefilled 7.74M tokens in step 1 for 383k generated (20 prefill tokens
  per generated one), and tok/s falls within the step from ~1,760 to ~280 as games get longer.
  KV occupancy peaked at 34-36 % of the 5 GiB pool, zero preemptions: at 32 in flight the pool
  is not the limit. So on+flush keeps nearly all the cache's value: with on-policy steps the
  flush runs after the step's rollout is done, when no game is in flight, so it only drops the
  shared system-prompt pages carried over from the previous step.
- Correction to the `spd_v2_c64` note ("64 game histories don't fit"): that was a guess, the run
  had no KV counters. `spd_v2_c32_nopfx` measured the pool at 34-36 % peak with zero
  preemptions at 32 in flight, so 64 should reach ~70 %, not overflow. Other candidates for the
  c64 slowdown: compiles of new 64-sequence shapes landing mid-rollout, and the 2,048-token
  per-step budget shared by 64 sequences (long-history prefills queue behind it). Queue r3s
  (replaces r3r; host tier and PLE on hold until occupancy hits 100 % or preemptions appear):
  `spd_v2_c64_b2048`, `_b4096`, `_b8192`, 2 steps each with kv_stats; step 1 runs with every
  shape compiled in-process, so it is the measurement. Then the PLE bench and the vLLM retry.
- `spd_v2_c32_s4` (c32, splits 4: 2 games per micro-step instead of 1): steps 1398 / 410 s; step 1
  = rollout 277 s + training 133 s (8 groups x 16.7 s) against splits 8's 278 + 128 (8 x 16.0 s).
  Fits (HBM peak 14.20 GiB) but gains nothing: the tokens per group are the same, and the
  per-micro-step overhead is not where training time goes. Splits 8 stays.
- `spd_v2_c64_b2048` step 0: kv_stats shows device "used" at 100 % by t=572 s with zero
  preemptions. "Used" counts pages the prefix cache keeps after their request let go (freed
  lazily, LRU, when space is needed), so it saturates without any pressure. engine_stats now also
  logs `device_pages_live` (pages referenced by a running request, per cache manager), checked on
  the runtime with a CPU toy manager (6 taken, 4 cached-unreferenced: used 0.6, live 0.2). From
  `spd_v2_c64_b4096` on. For b2048 (and c32_nopfx) the evidence is preemptions = 0.
- `spd_v2_c64_b2048` (64 in flight, 2,048-token budget): steps 1529 / 656 s; step 1 = rollout
  ~525 s + training ~130 s, worse than c32's 407 s. Step 1 has no new compiles, so compiles are
  not the cause. kv_stats in step 1 (30 s windows): while the pool fills (0 -> 100 % in ~90 s),
  3,000 tok/s and ~240k prefix-hit tokens per window; from the moment it is full, hits fall to
  ~8k per window, prefill pins at ~105k per window (the 2,048-token budget, every step) and
  generation drops to 200-270 tok/s for the remaining ~7 min. Zero preemptions throughout.
  Mechanism: a game between turns (waiting for the env or for its next request) holds no
  request, so its history pages are unreferenced cache; once the pool is full, LRU eviction
  takes exactly those pages, and each next turn re-prefills its whole game. So the KV pool is
  the cap after all, but it shows up as prefix-cache eviction, not preemption, and the counter
  "occupancy" alone could not tell (cached pages count as used). Step 1 totals: prefill 4.27M
  tokens, hits 3.25M, for 377k generated. The c32 occupancy (34-36 %) was measured with the cache
  off, i.e. live pages only; 32 histories fit in 291k tokens, 64 do not. The host tier
  (`--v2_host_size_gib`) targets exactly this: evicted pages go to host RAM and swap back in
  instead of being re-prefilled. Larger budgets (r3s b4096, b8192) speed the re-prefill itself.
- Coordinator agreed with the eviction diagnosis; main-run setting = fastest of b4096, b8192 and
  c64 + host tier against c32 (407 s/step); PLE on host only if the host tier doesn't beat c32.
  Queue r3s's bash killed at 00:18 (PID; its b4096 trainer left running); queue r3t takes over:
  b8192, then `spd_v2_c64_host10` (4,096 budget, 10 GiB host tier), then the PLE bench and the
  vLLM retry. Figure: live vs cached vs pool pages over time.
- `spd_v2_c64_b4096` (64 in flight, 4,096-token budget, live-page counter on): steps 1564 / 512 s;
  step 1 = rollout 385 s + training 128 s. Faster than b2048 (656 s) because the re-prefill runs
  twice as wide (post-fill ~400 tok/s against ~250), still slower than c32 (407 s). Step 1:
  prefill 3.89M tokens, hits 3.52M, zero preemptions. Live pages (global-attention pool) peak at
  17,965 of 18,204 (98.7 %): at 64 in flight the running requests alone nearly fill the pool, and
  after the fill live drops to 5-9k while cached pages (9-13k) are the wrong ones (hits ~10k per
  10 s window). HBM peak 14.33 GiB. analysis/kv_timeline.py writes kv_timeline.tsv per run
  (pool, live, cached, prefill, hits, preemptions, tok/s) for the figure.
- Coordinator (00:50): also c32 at the 4,096 budget and one in-between concurrency (c48, 4,096)
  for the knee where histories stop fitting; main-run setting = fastest warm step of all. Queue
  r3t's bash killed by PID at 00:50 (its b8192 trainer left running); queue r3u: host tier
  (`spd_v2_c64_host10`), `spd_v2_c32_b4096`, `spd_v2_c48_b4096`, then the PLE bench and vLLM retry.
- `spd_v2_c64_b8192`: out of HBM at 800 s into step 0, in a rollout model call: "the total memory
  required for HLO temporaries (16.37G) exceeds available HBM (15.75G)". An 8,192-token step
  does not fit beside the 5 GiB pool and the shared weights; 4,096 is the largest budget here.
  Error text in results/raw/spd_v2_c64_b8192/error.txt.
- `spd_v2_c64_host10` (64 in flight, 4,096 budget, 5 GiB chip pool + 10 GiB host tier): steps
  1338 / 414 s; step 1 = rollout 281 s + training 134 s. The host tier removes the re-prefill:
  step 1 prefill 0.18M tokens (b4096: 3.89M), prefix hits 7.58M, host pages peak 16,182 of 36,408.
  But it only ties c32 (407 s): after the first ~80 s (3,000 tok/s) generation settles at
  ~800-1,100 tok/s, with live pages at 18,197 of 18,204 (the running requests alone fill the chip
  pool) and 2 preemptions. Host RSS peak 33.5 GiB, HBM 14.21 GiB. So 64 games are now limited by
  the chip pool holding the live set (plus swap-in traffic), not by re-prefill; a bigger chip pool
  (PLE off the chip, ~9.3 GiB of KV) is the remaining lever if c32_b4096 / c48_b4096 don't win.
- User decision (01:40, via coordinator): after `spd_v2_c32_b4096` and `spd_v2_c48_b4096`, start
  E3a with vanilla_v2 at the fastest warm-step setting; PLE on host and vLLM e2 after E3a, before
  E3b. Queue r3u's bash killed by PID (c32_b4096 trainer left running); queue r3w: c48_b4096,
  then picks the fastest step 1 (step_end events) among spd_v2_c32 (407 s), c32_b4096, c48_b4096,
  c64_b4096 (512 s), c64_host10 (414 s), logs it to runs/e3a_pick.log, and starts `e3a_v2`.
- E3a setting: vanilla_v2, the 5 GiB fixed pool, 8 scheduler steps, prefix cache on + flush
  (0003), splits 8, 8 boards x 8 games, seed 42 (train boards 43,000,000 + 8k ...; same flags and
  seed reusable for E3b), recipe hyperparameters as in train_v5e.py defaults (LoRA r16, lr 3e-6
  cosine from step 40), `--num_steps 100` (hard cap), `--stop_rule 1`, `--save_every 5`
  (LoRA + optimizer, ~100 MB each; the mirror now copies `ckpt/` of runs named e3*),
  `--eval_every 0`. On eval: plan.md says "eval interval above the step count"; in the agentic
  learner an interval of 1000 still evaluates at train step 0 (0 % 1000 == 0), so 0 (no eval
  dataset) is what turns it off. Stopping rule now in rl/events.py (`install_stop_rule`): after
  each step, win rate per step from games.jsonl (step from board seed; policy_version stays 0 with
  shared weights), completed steps = leading steps with all 64 games; from 30 steps, stop if the
  10-step MA rose < 2 points over the last 15 steps or is >= 90 %, after saving the actor's LoRA
  + optimizer at the current step. tests/stop_rule_test.py (synthetic games: < 30 steps, flat,
  rising, 90 %, partial step) passes on the runtime CPU.
- Expected E3a time at ~407 s/step: step 0 ~1,370 s (compiles) + 29 x 407 s = ~3.7 h to the
  30-step minimum; ~11.6 h to the 100-step cap. Games get shorter as the policy wins more, so
  steps may get faster. The runtime was created at 14:41 UTC on Dec 3; checkpoints every 5 steps
  are mirrored so a runtime loss costs at most 5 steps plus the restart compile.
- Coordinator (01:50): Colab runtimes run at most 12 h, so agrl-v5e-a7 (created 14:41 UTC) is
  expected to go around 02:41 UTC. My call: E3a does not start on this runtime (c48_b4096 would end
  about then, and step 0's compiles would be paid twice); queue r3w killed by PID before E3a,
  queue r3x runs only `spd_v2_c48_b4096` (kept if it finishes in time). E3a starts on the next
  runtime. Prepared for that:
  - `--resume 1` in train_v5e.py: Tunix restores LoRA + optimizer + the global step (checkpoint
    metadata; for a save without metadata the step number, one optimizer update per global step
    here) and fast-forwards that many board-seed batches; the vLLM re-sync is skipped for
    vanilla_v2 (shared weights). A run dir with a checkpoint now refuses to start without
    `--resume 1`. The stop rule's final save carries the global step. Sampling RNG is not
    restored (new keys after a resume). tests/resume_test.py (Tunix rl Trainer, toy LoRA model,
    CPU): with and without metadata, step 3, LoRA weights and Adam state restored exactly, and the
    seed fast-forward lands on step 3's boards; passes on the runtime CPU.
  - Mirror: `scripts/mirror_jax_cache.sh` copies the persistent compile cache (2.8 GB, immutable
    files; ~9 MB/s) to `.cache/jax_cache_mirror/` every 5 min; colab_pull now copies `ckpt/` of
    e3* runs. The model is re-downloaded from the Hub on the new runtime (faster than the proxy).
  - `scripts/colab_put_tree.py`: binary-safe upload, 40 MB chunks, 8 files at a time (~10 MB/s;
    one stream is ~1.2 MB/s); checked byte-exact (md5) on a 48 MB file.
  - `scripts/rebuild_runtime.sh small|big` (laptop) + `scripts/bootstrap_runtime.sh` (venv, the
    Tunix branch tarball with --no-deps, recipe, model into /content/rl/hf, host guards) +
    `scripts/e3a_start.sh` (waits for BOOTSTRAP_DONE and JAX_CACHE_UPLOADED, resumes if a
    checkpoint was uploaded). E3a flags in `.cache/e3a_flags.txt` -> probe/e3a_flags.txt.
- spd_v2_c32_b4096 (01:30-02:03): step 0 1,329.6 s, step 1 403.8 s (rollout 273 + training 132),
  HBM peak 14.20 GiB, live KV peak 11,724 of 18,204 pages. Against c32 at 2,048 tokens (407 s):
  the same within noise; at 32 in flight the prefill budget is not what limits the step. E3a flags
  (fastest warm step so far, by the rule): c32, 4,096 tokens; c48_b4096 still running.
- Coordinator (02:00): don't leave the chip idle. queue r3y (after r3x's c48 run): PLE-on-host
  lookup bench, P5 vLLM start cold then warm compile cache, train-step time and peak HBM vs
  completion length (p4b split_run at 2,048 / 6,144 / 12,032), P5 small-shape cold; each skipped
  past 03:00 UTC. If the runtime is still here at 03:00 the 12 h cap does not apply here, and r3y
  starts E3a on this runtime with the pick rule's flags (via e3a_start.sh).
- spd_v2_c48_b4096 (02:03-02:34): step 0 1,332.1 s, step 1 476.7 s (rollout 350 + training 128),
  HBM peak 14.25 GiB, live KV peak 15,818 of 18,204. Slower than c32 (404-407 s) and c64+host10
  (414 s): at 48 in flight the 5 GiB pool still evicts the games' prefixes between turns (live
  15.8k leaves ~2.4k pages of cache for 48 histories), so the re-prefill comes back. The knee is
  at or below 32; E3a stays at c32, 4,096 tokens (403.8 s).
- PLE-on-host bench, first try (02:34-02:35, results/raw/ple_host_bench.jsonl): table on the chip
  0.21-1.30 ms for 8-12,544 rows; numpy gather on the host + device_put 0.23 ms (8 rows), 2.8 ms
  (512), 13.3 ms (2,048), 72.4 ms (12,544), all exact. The two in-jit variants failed on jax
  0.11.2: `inject` with "Sublane slicing size must be multiple of element packing factor" (one
  bf16 row cannot be sliced on the host; two bf16 share a 32-bit sublane) and `host_gather` because
  compute_on is now `compute_on(f, compute_type=..., out_memory_spaces=...)`. Fixed in the probe
  (uint32 view of the table, rows bitcast back on the chip; new compute_on call) and rerun as
  ple_host_bench2 by queue r3z, which replaced r3y (killed by PID during P5 cold16, the probe left
  to finish) and keeps the rest of r3y's order and the 03:00 E3a rule.
- PLE-on-host bench 2 (02:46, results/raw/ple_host_bench2.jsonl): with the uint32 view, `inject`
  (rows copied from the pinned-host table inside jit, the form that works in the fused decode loop)
  runs and is exact: 0.23 ms for 8 rows, 0.57 (64), 3.1 (512), 11.5 (2,048), 78.6 (12,544),
  against 0.17-1.35 ms with the table on the chip; numpy + device_put is the same as inject. A
  decode step at 32 in flight looks up 32 rows: about +0.3 ms per step, small against the step
  itself; a 4,096-token prefill chunk about +20 ms. That would free 4.38 GiB of HBM for the KV
  pool (5 -> ~9 GiB), the lever against the c48/c64 eviction. `host_gather` (compute_on) still
  fails on jax 0.11.2 (jnp.take's bounds check mixes host and device operands); not needed.
- P5 cold16 (02:35-02:46): vLLM 0.34 alone, hbm 0.9, max length 12,544, 16 compile workers, empty
  cache: init 635.2 s, 20,084 KV blocks, lowest host MemAvailable 30.1 GiB. warm16 running.
- The runtime is still up at 02:53 (uptime 12 h 12 min), past the expected 12 h reclaim.
- P5 warm16 (02:47-02:55): same cache as cold16, new process: init 459.6 s against 635.2 s cold.
  The persistent compile cache cuts vLLM's start by 176 s (28%); 460 s remain (model load, KV
  allocation and the shapes it does not cache). Lowest MemAvailable 29.0 GiB.
- p4b split_run (02:55-03:00, results/raw/p4b_split_run/): the LoRA r16 train step (split jit,
  frozen base an input only) on one 512+C sequence, warm: C=2,048 0.295 s, 6,144 0.926 s, 12,032
  1.998 s (about 0.16 ms per token, near-linear); peak HBM 9.47 GiB at every length, temporaries
  3.24 / 3.91 / 4.81 GiB; compile 46-49 s per length. So E3a's ~130 s training phase is mostly
  the token count, not compile or HBM.
- P5 cold16_small (02:59-03:08): only the shapes E3a-sized runs use (max_num_seqs 32, 2,048
  batched tokens), empty cache: init 498.1 s against 635.2 s for the full shape set (-22%).
- E3a started on agrl-v5e-a7 at 03:08 UTC (runtime alive past 03:00, so the 12 h cap did not hit
  here): `e3a_v2`, vanilla_v2, c32, 4,096 batched tokens, 5 GiB KV, 8 scheduler steps, prefix
  cache on + flush, batch 8 x 8 games, micro-batch splits 8, seed 42, stop rule on, eval off,
  checkpoint every 5 steps (mirrored). RL engine ready 03:09; step 0 rollout began then. Expected:
  step 0 ~1,330 s (compiles), then ~404 s per step: 30 steps (first stop-rule check) ~03:10 +
  3.6 h = ~06:45 UTC; 100 steps ~12.4 h = ~15:30 UTC.
- E3a steps 0-4: 1,405.2 / 398.0 / 385.0 / 394.3 / 415.2 s; step 0 win rate 25% (16/64). Host
  RSS flat at 26.6-26.9 GiB after step 0 (MemAvailable ~19 GiB). Checkpoint 5 (103 MB) mirrored
  with `custom_metadata {"global_step": 5, "role": "actor"}`, so a resume continues at step 5.
- E3a steps 0-9 (03:09-04:32): win rate per step 25.0, 25.0, 9.4, 25.0, 28.1, 21.9, 25.0, 9.4,
  21.9, 25.0% (64 games each); MA10 21.6%, no trend yet. Steps 1-9 average 403.6 s (382-476; the
  476 s step 5 includes the first checkpoint save). Checkpoint 10 mirrored.
- Coordinator (04:35): step 0 (before any update) was already 25%, so steps 0-9 show no learning.
  Checks while E3a runs:
  - Updates per step: Tunix's agentic learner takes mini_batch_size = batch_size = 8 groups =
    the whole step's batch, so one optimizer update per step; train_micro_batch_size 1 x splits 8
    is exact accumulation inside it (checkpoint step 5 after 5 steps confirms). The recipe runs
    the same code, so it also makes one update per step (its lr schedule comment assumes
    batch_size updates per step, so its cosine decay "from step 40" starts at update 320 and never
    within 100 steps; same in E3a).
  - Advantage: of 80 complete groups in steps 0-9, none has identical rewards (the shaped reward,
    hits and step cost, varies within every group; std median 3.2), so RLOO advantages are non-zero
    everywhere; 25 groups had no win, 1 all wins, 54 mixed.
  - LoRA movement (analysis/lora_delta.py, checkpoints 5 and 10): ||B|| 0.0289 -> 0.0419,
    ||B10 - B5|| 0.0188, but ||A10 - A5|| 0.0016 against ||A|| 78.0: A has almost not moved.
    Cause: the LoRA params are bfloat16 (qwix gives LoRA the base param's dtype, and E3a's actor is
    bf16). An Adam step is about lr = 3e-6 per element; A's elements are ~1e-2 (bf16 spacing there
    ~6e-5), so A's updates round to zero; B started at 0 and moves while its entries are tiny
    (q B mean |b| 8.8e-6), and will stall once they pass ~4e-4. The recipe kept the actor in fp32
    for exactly this reason ("bf16 would round lr~1e-6 Adam updates away"); the LoRA port lost it.
- Correction to the bf16 decision: the base stays bf16 (HBM), but the LoRA adapter's optimizer
  path must be fp32. bf16 LoRA (qwix gives LoRA the base dtype) does not train at lr 3e-6 (U13).
  Fix: `rl/fp32_master.py` (`--fp32_master 1`): an fp32 copy of the LoRA params and fp32 Adam
  moments in the optimizer state; each update runs AdamW on the fp32 copy and writes
  round_bf16(copy) into the model through an fp32 step, so the model, the forward and the shared
  vanilla_v2 rollout keep exactly their bf16 dtypes (no mixed dtypes reach the rollout kernels).
  Extra optimizer state ~0.2 GiB. tests/fp32_master_test.py (runtime CPU, Tunix rl Trainer, toy
  bf16 model + qwix LoRA): plain AdamW at 3e-6 for 20 steps changes 0.2% of A entries; with the
  wrapper the fp32 A moves ~lr per step (4.6e-5 after 20), the model equals round(master) exactly,
  params and forward stay bf16, and a checkpoint restores the fp32 copy and Adam moments exactly
  with the next step identical. The rl/events.py hook `install_train_metrics` writes one
  `train_metrics` event per update (loss, grad_norm before clipping, pg_loss, pg_clipfrac,
  entropy, log-ratio stats, lr, ||dA||, ||dB|| of the fp32 step).
- User decision (04:42): stop E3a, keep it as the "bf16 LoRA doesn't learn" control, start E3a'.
  E3a killed by PID at 04:43 after 11 steps (0-10; checkpoints 5 and 10 kept, mirrored). E3a'
  (`e3ap_v2`) started 04:43:56: as E3a plus `--fp32_master 1 --learning_rate 3e-5` (lr_end scaled
  the same, 3e-6; the decay does not start within 100 updates either way), same seed 42 and
  boards. The short chip probe is the run's first steps: the model stays bf16, so the rollout's
  dtypes are unchanged and the only new chip-side quantity is the optimizer state; early check
  after 3 steps: clipfrac > 0 and ||dA|| clearly non-zero, else report before continuing.
- E3a' first try (04:44-05:06, kept as runs/e3ap_v2_crash1): rollout of step 0 finished (64
  games), then the first train step failed: "Attempt to donate the same buffer twice in Execute()
  (flattened argument 2048 ... first use: 2047)". The wrapper's two logging scalars were created
  from one `jnp.zeros(())` array, and the train step donates the optimizer state. CPU had not caught
  it (no donation in the test). Fix: each leaf its own buffer (`jnp.array(..., copy=True)` for the
  fp32 copy, two separate zeros); the test now checks that all optimizer-state buffers are
  distinct and runs a donating jit over them; passes. HBM peak before the crash 14.38 GiB (+0.18
  GiB against E3a, the fp32 copy and moments). E3a' restarted 05:08 (same flags, fresh dir).
- Correction (05:35): E3a's clipfrac = 0 is structural, not a symptom. With one optimizer update
  per step (num_iterations 1, mini_batch = batch) Tunix skips the old-logp forward
  (agentic_grpo_learner `can_fuse_in_loss`) and uses old = stop_gradient(current logp) inside the
  loss (algo_core.py:554-574), so the PPO ratio is exactly 1 and nothing clips; the recipe has the
  same setup. The bf16 diagnosis rests on ||dA|| alone (0.0016 against ||A|| = 78 between
  checkpoints 5 and 10). E3a' gate, agreed with the coordinator: per-update ||dA|| near
  lr x sqrt(#A elements) (~1e-2 to 1e-1), and ||A_ckpt5 - A_init|| against E3a's 0.0016;
  pg_loss / grad_norm / entropy as information.
- Logging note: Tunix writes an update's metrics one update late, so in E3a' steps 0-4 the
  train_metrics event with train_step n holds update n's loss but update n+1's LoRA norms. From the
  step-5 resume on, `lora_update_norms` is logged right after each update with its own count.
- Speed breakdown of E3a (analysis/step_breakdown.py): warm 405 s = rollout 274 + train 131.
  Decode 19.8 ms per forward at 32 in flight against a 6.6 ms weight+KV bandwidth floor (34 %),
  still 12.8 ms at 4 in flight: per-forward overhead, not bandwidth. Two-wave rollout (64 games in
  32 slots) loses ~40 s per step in the second-wave tail. Host/env idle ~0. Train pads every
  sequence to 12,288 (mean real 8,305, 28 % padding): Tunix patch 0008 cuts it per micro-step to
  2,048-token buckets (exact), est. -35 to -47 s per step.
- E3a' steps 0-4 (05:08-05:58, config of E3a): win 18.8 / 25.0 / 10.9 % (steps 0-2), step time
  1,363 (compile) / 400 / 383 / 422 / 408 s. Gate (a): per-update ||dA|| 0.054, 0.049 (updates 2, 3).
  Gate (b), checkpoint 5 against E3a's checkpoint 5 (same init; E3a's A barely moved):
  ||A5(E3a') - A5(E3a)|| = 0.150 against E3a's ||A10 - A5|| = 0.0016; ||B5|| 0.302 against 0.029.
  The fp32 master moves the adapter as intended. Stopped at the step-5 checkpoint (05:58, by PID,
  exit 143) for the config switch (scripts/e3ap_switch3.sh): patches 0007 (PLE on host) and 0008
  (train padding cut) installed; actor HBM with PLE on host 4.34 GiB (was 9.0).
- Step-5 switch, what happened (06:00-06:05):
  - P7 (train step, PLE on host): actor arguments 4.29 GiB (was 8.67). The 12,032-token remat
    variants all hit the persistent compile cache (2-3 s compiles, identical times 2.08 s), so the
    remat setting did not change the compiled step for that shape, for a reason not found
    (tests/remat_config_test.py shows model.config is the one object every layer reads, after qwix
    too, and that the train_v5e build order puts checkpoint primitives into the LoRA gradient, so
    the main runs do train with DECODER remat); the one variant that did recompile, dots_with_no_batch_dims_saveable
    at 6,144 tokens, needs 29.95 GiB of temporaries. Lighter remat does not fit at these lengths;
    dropped (the analysis put it at -10 s at best). 2 sequences per micro-step at 6,144: 0.99 s
    per sequence against ~1.0 for one, no gain.
  - c48 probe with PLE on host + 9 GiB KV: OOM allocating the KV pool (709 MiB free) at 4.34 GiB
    of weights. Cause: rl_cluster's weight placement checks every Param's dtype and sharding; the
    uint32 host table failed both, so the LoRA vanilla_v2 rollout fell back to SEPARATE and took
    its own weight copy. Fixed in Tunix patch 0009 (host-resident params skipped; CPU test).
    The switch script picked a remat flag from the invalid P7 numbers, so it was stopped by PID
    before the c64 probe got anywhere.
  - E3a' resumed at 06:04 from checkpoint 5 with the steps 0-4 rollout config (c32, b4096, 5 GiB
    KV, PLE on chip) plus the exact train padding cut (--train_completion_bucket 2048) and a 4 s
    xprof trace 60 s into the second step after the resume. PLE-on-host and c48/c64 move to the
    step-10 checkpoint window.
- First xprof trace (06:06, 4 s, step 5 after the resume): useless. It caught a Pallas kernel
  lowering (the resumed process compiles on its first rollout) with the default Python tracer on:
  5M Python events, and no TPU plane in the converted trace. --xprof_at now sets
  python_tracer_level 0, host_tracer_level 1; the clean warm-decode traces come from the
  step-10 probes (fresh processes, step counter from 0, trace 60 s into step 1).
- The step-5 resume (06:05) recompiled everything: decode stalled for whole minutes in kv_stats
  and the step's rollout ran past 20 min. Patch 0007 edits tunix/models/gemma4/layers.py, which
  shifts source lines in the HLO metadata, so every persistent-compile-cache key missed (step 0
  costs ~1,360 s for the same reason); the first use of each train bucket (up to 6) compiles too.
  One-time: later processes on the same sources hit the cache. Lesson: a mid-run switch that
  patches Tunix sources costs a stop, a resume and a full recompile (~20 min), not 5 min.
- Decision (coordinator, 06:27): switch10 cancelled (watcher stopped by PID, gate files removed).
  Each Tunix source patch invalidates the compile cache, so a mid-run switch costs ~70-80 min
  without training against 30-60 s per step saved. E3a' stays on c32 b4096 + padding cut to its
  end (one config from step 5 on). The PLE-on-host (0007 + 0009) c48/c64 probes and the clean
  xprof run after E3a' ends, before E3b; the winner becomes E3b's rollout config, with a 2-step
  timing check of both configs so the E3a'/E3b comparison stays fair.
- E3a' steps 0-9 (07:09): win 18.8 / 25.0 / 10.9 / 12.5 / 26.6 / 23.4 / 23.4 / 32.8 / 31.2 /
  25.0 %, MA10 23.0 % (E3a 21.6 %). Padding cut from step 5: steps 6-9 take 391 / 364 / 357 /
  376 s (mean 372) against 403 for steps 1-4 (-31 s, -8 %); the one logged update_actor call
  (8 sequences) 10.5-11.9 s against 16.0. Per-update ||dA|| 0.038 -> 0.033 (updates 7-10),
  grad_norm 0.0056, entropy 0.322. Host RSS steady at 31.8 GiB after the recompile.
- Published reference (recipe @5d03937 sample_train_curves.png, full FT on v6e-8, lr 2e-6, read
  by eye from the smoothed line; copy in results/reference/): win ~0.21 / 0.27 / 0.39 / 0.45 at
  steps 0 / 10 / 20 / 30 (flat 0.42-0.47 over 25-40, ~0.6 at 45, ~0.95 at 100); invalid strikes
  per game ~1.0 / 0.4 / 0.15 / 0.03; repeats ~0.55 / 0.4 / 0.25 / 0.22. Ours per step (64
  games): E3a' invalid 1.61 at step 0 -> 0.11 / 0.27 / 0.06 at steps 8-10 (mean 0.31 over 6-10)
  while the bf16 control E3a stays 0.59-1.67 (mean 0.91); E3a' win 0.30 over steps 7-10. The
  first thing the recipe learns (stop invalid strikes) is reproduced; win rate is not yet
  separable from noise. Step-20 gate: MA(10-19) >= MA(0-9) + 5 points (>= 28 %).
- HANDOFF NOTE (07:16, in case the agent's context runs out). Exact next actions:
  1. Keepalive on runtimes/agrl-v5e-a7 (session s-8d2bdb75-...): get_runtime every 5 min then
     `.cache/settok.sh '<token>'`; a short execute_code every 10 min (new executionId each time);
     a background `sleep 300` timer always running. Mirror loop: `scripts/colab_pull.sh 30`
     (background, writes .cache/pull_loop.log); keep it running.
  2. E3a' runs as PID 365552 (`scripts/e3ap_resume_b.sh`, run dir /content/rl/runs/e3ap_v2,
     flags in e3ap_v2/switch_flags_step5.txt). Do not stop it. Per-step numbers:
     `python3 analysis/phase_times.py <mirror>/e3ap_v2/events.jsonl`; win/invalid/repeats per 64
     games from games.jsonl; norms from `lora_update_norms` events.
  3. Step-20 gate (~08:15): MA(win, steps 10-19) >= 28 % (MA(0-9) = 23.0 %), invalid <= 0.3.
     Report to the coordinator either way; if it fails, keep the run going until the user picks A
     (restart from step 0 at LoRA lr 1e-4) or B (resume ckpt 20 at lr 1e-4).
  4. Reports every 10 steps (win, MA10, step time) and any crash. Runtime loss: re-request v5e-1
     every 2 min x30 then every 5 min, `scripts/rebuild_runtime.sh`, resume E3a' with the
     flags of e3ap_v2/switch_flags_step5.txt and `--resume 1` (Tunix in the venv must carry
     patches 0007 + 0008; 0009 only for the PLE probes).
  5. After E3a' ends: install patch 0009 (probe/rl_cluster.py into the venv's tunix/rl/), run
     the c48/c64 PLE-on-host probes (as in scripts/e3ap_switch10.sh, steps 3-4, with
     --xprof_at 1:60:4; the trace now has no Python tracer) and analyse the trace with
     `.cache/xprof_venv/bin/python analysis/xprof_decode.py <run>/xprof`; report the decode
     overhead breakdown (kernels per layer, sampling, host gaps) before changing anything; then
     E3b with the winning rollout config, same seed, plus a 2-step same-config timing check.
- Decode overhead (coordinator's analysis, analysis/decode_overhead.md + .py, reviewed and
  committed): per-call regression gives 17.3 ms per forward + 0.61 s per turn at 28-39 in flight;
  the bandwidth floor is ~8.3 ms once all 35 attention layers' KV reads count (step_breakdown.py
  fixed: 7 global + 28 sliding). Candidate fixes, measured only after E3a' ends: KV page 16 -> 128
  (new flag --v2_page_size), --v2_max_num_seqs = max_concurrency, skip empty MIXED RPA kernels
  (upstream U15).
- Post-E3a' probe queue (each fix separable; every rollout probe 2 steps, seed 42, fp32 master,
  lr 3e-5, padding cut 2048, fresh run dir, --stop_rule 0 --save_every 1000):
  M1 baseline + clean trace: E3a' config (page 16, seqs 64, c32, PLE on chip), --xprof_at 1:60:3
     (python tracer off). Also the same-config timing reference for E3b. Install 0009 first
     (rl_cluster only, not in the jitted forward, so cache hits stay).
  R1 seqs: as M1 with --v2_max_num_seqs 32 (isolates fix 2).
  R2 page: as R1 with --v2_page_size 128 (R2 vs R1 isolates fix 1; one recompile).
  R3 PLE+c48: R2's best page/seqs + --ple_host 1 --v2_device_size_gib 9.0 --max_concurrency 48
     --v2_max_num_seqs 48 (R3 vs R2 isolates host PLE + concurrency).
  R4 PLE+c64: as R3 with c64 / seqs 64.
  M3 kernel bench (page 16/64/128, empty MIXED call) and M2 engine bench (seqs 4/16/32 x page
  16/128 x max_num_seqs 64/32) run between rollout probes when scripts are ready; M4 host timing
  via an rl-side wrapper. Winner (lowest warm step, same algorithm) becomes E3b's config.
- User decision (07:40) for the step-20 gate: if MA(win, steps 10-19) < 28 %, option A: stop
  E3a' at its step-20 checkpoint (kept, mirrored) and restart from step 0 with LoRA lr 1e-4
  (cosine to 1e-5), same seed and config, fp32 master on (scripts/e3al_start.sh, run e3al_v2);
  E3a' at 3e-5 becomes the lr control; watch entropy for collapse. If the gate passes, E3a'
  continues unchanged. The post-E3a' probe queue (M1, R1-R4) runs after whichever run ends.
- Step-20 gate (08:08): PASS regardless of step 19. Win steps 10-18: 31.2, 37.5, 32.8, 45.3, 31.2,
  37.5, 42.2, 37.5, 67.2 % (sum 3.63 > 2.80 needed for MA(10-19) >= 28 %); MA over 9 steps 40.3 %
  vs MA(0-9) 23.0 %. Invalid strikes per game 0.00-0.33 (recipe smoothed ~0.15 at step 20), repeats
  0.08-0.47. On track with or ahead of the recipe (smoothed ~0.27-0.39 at steps 10-20). E3a'
  continues unchanged; option A (e3al_start.sh) not used. Step times steps 10-19: 327-466 s.
  Final MA(10-19) with step 19 complete: 40.2 %. Step 20: win 60.9 %, invalid 0.02.
- E3a' steps 20-29 (09:03): win 60.9, 51.6, 68.8, 57.8, 60.9, 46.9, 56.2, 54.7, 62.5, 56.2 %;
  MA(20-29) 57.7 % (MA(10-19) 40.2, MA(0-9) 23.0). Invalid 0.02-0.31 per game, repeats 0.02-0.22.
  Recipe smoothed ~0.45 at step 30, so E3a' is ahead. Step time 334-381 s (mean ~346).
  ||dA|| = ||dB|| ~0.024 per update, steady; entropy 0.30 (no collapse sign).
- HANDOFF NOTE 2 (09:08, agent context nearly full). State: E3a' PID 365552 at step 31, healthy
  (host avail 12.7 GiB), gate passed, MA(20-29) 57.7 %. Keepalive last: get_runtime + settok 09:07:00,
  execute_code 09:07:04. Mirror loop running (pull_loop.log). Next actions are those of HANDOFF NOTE
  (07:16) items 1, 2, 4, 5, plus: report every 10 steps with `python3 analysis/gate.py
  <mirror>/e3ap_v2/games.jsonl` (win/invalid/repeats per step) and `lora_update_norms` / entropy from
  events.jsonl; after E3a' ends run the probe queue M1, R1-R4 (entry "Post-E3a' probe queue"; new
  flag --v2_page_size); scripts/e3al_start.sh is unused (gate passed).
- Takeover (09:10, third agent). Keepalive continued (get_runtime 09:07:38, execute_code 09:07:48
  in session s-aa8b2614). Step 30: win 67.2 %, MA10 57.7 %, stop rule false (MA10 15 steps ago
  31.4 %). The runtime's train_v5e.py lacked --v2_page_size (Tunix's RolloutConfig has
  rollout_vanilla_v2_kv_cache_page_size); the current trainer is staged as probe/train_v5e_pg.py
  and copied in only after E3a' exits. scripts/post_e3ap_probes.sh (started 09:10, nohup) waits for
  E3a' to exit, installs 0009 + the trainer, then runs M1, R1, R2, R3 (page = faster of R1/R2),
  R4 as pq_* run dirs (T=3600 each); `touch runs/POST_E3AP_HOLD` stops it before the next probe.
  M2/M3/M4 bench scripts do not exist yet.
- M2/M3/M4 scripts (09:17): probes/m3_rpa_bench.py (Tokamax RPA through Tunix's paged_attention at
  Gemma shapes, page 16/64/128 x table rows 64/32, decode-32-at-3,300 / one-page / empty calls,
  per-call time from a jitted fori_loop at N=10 vs 60; CPU-tested through the JAX path),
  probes/m2_engine_bench.py (engine alone, LoRA r16, 5 GiB KV, distinct ~3,300-token prompts, EOS
  hidden; ms per forward = (t(G=1024) - t(G=256)) / 768 at 4/16/32 seqs; one process per page x
  max_num_seqs; not runnable on CPU), rl/host_timing.py + --host_timing N (M4: class-level wrappers
  on LLMEngine step / schedule / prepare / execute / consume with the device_get wait split out,
  `between` steps and engine-thread GC pauses, a host_timing event every N engine steps; CPU test
  tests/host_timing_test.py). scripts/post_e3ap_benches.sh (started 09:17) waits for the probe
  queue to end, then M3, M2 (16/64, 16/32, 128/32, 128/64), M4 (pq_m4: M1 config + --host_timing
  200). The trainer with --host_timing is staged as probe/train_v5e_m4.py and installed only then.
- User decision (09:37): E3a' unchanged to its stop rule or step 100 (--num_steps and lr schedule
  untouched: 3e-5 to step 39, cosine to 3e-6 by 100). E3b (vLLM) = fixed 50 steps, same seed /
  config / lr schedule, compared against E3a' steps 0-49; go-ahead from the user after the probes
  and benches. (brief.md decision log updated.)
- User decisions (09:40, 09:45; supersede 09:37): E3a' to the full 100 steps regardless of the stop
  rule; E3b dropped; after step 100, E5 then the probe/bench queues; the post's second half becomes
  making vanilla_v2 fast (O1 probes/benches -> gate -> O2 patches -> O3 E3a-opt 10 steps). Done:
  `runs/POST_E3AP_HOLD` set 09:38 (both queues exit untouched when E3a' exits, before installing
  0009 or any trainer); scripts/e3ap_resume_c.sh armed 09:39 (on a `stop_rule_exit`, resumes from
  the saved checkpoint with --stop_rule 0, flags of switch_flags_step5.txt, no --xprof_at; refuses
  if the md5 of Tunix's *.py + v5e/*.py + run.sh differs from the 09:39 baseline
  b004ead9...). plan.md: E3b/E6 dropped, E5 on the step-100 adapter (vanilla_v2), rows O1-O3,
  engine comparison cut to a note; brief.md decision log updated.
- Structure approved (09:42, user via coordinator): brief.md promise, Structure (wall 3 "One set of
  weights" + short "why not vLLM" with P3/P5; wall 4 "Making the Tunix engine fast" as the core;
  payoff 100 steps + E5) and Gate A item 3 updated.
- Consistency pass (09:45): brief Main question and "What this post adds" rewritten around the
  approved promise; H4b checks steps 30/45/100; H5 dropped (E3b removed); new H6: result-preserving
  fixes cut the warm step by >= 15% (about 310 -> <= 265 s; low end of decode_overhead.md's 15-36%
  of decode) with E3a-opt steps 0-9 within 0.06 of E3a' in 10-step mean win rate. plan.md: vLLM
  rungs E1e2/E1sh/E1g/E1h dropped, E3a running as E3a' to 100, vLLM-eval paragraph superseded.
  Ledger has no open vLLM-switch items.
- E3a' steps 30-39 (09:58): win 67.2, 68.8, 73.4, 57.8, 70.3, 64.1, 68.8, 57.8, 59.4, 68.8 %;
  MA(30-39) 65.6 % (published smoothed ~0.45 over 30-40). Invalid 0.00-0.16, repeats 0.02-0.08 per
  game. ||dA|| = ||dB|| 0.022-0.024, entropy 0.290-0.302, grad_norm 0.003-0.006 (0.0134 at step 38,
  train 19.7 s that step). Step time 309-347 s (mean ~325). Stop rule at n=39: ma10 64.4 % vs 49.4 %
  15 steps ago, no stop. Host avail 12.4 GiB. Cosine lr decay starts at step 40; step 100 ~15:25 UTC.
- E5 prepared (10:00): --eval_only 1 in train_v5e.py (no training; the learner's own eval path,
  _orchestrator_producer over the eval boards, without the train producer and the eval loss pass;
  games to games.jsonl as split eval; not testable on CPU, first real use is e5_base). Engine:
  vanilla_v2 (training engine, LoRA in the forward, no merge, no vLLM start-up). Base = the
  zero-initialised LoRA (B = 0, so the base model's outputs). scripts/e5_then_queues.sh (started
  10:00) waits for E3a' to end with ckpt 100 committed, installs probe/train_v5e_e5.py, runs e5_base
  and e5_final (ckpt 100 copied, --resume 1), 32 boards x 4 games, temperature 0.7, E3a' rollout
  config; then clears POST_E3AP_HOLD and starts the probe queue and the bench queue. `touch
  runs/E5_HOLD` stops it. v5e/ stays untouched until then (resume_c's source check).
- E5 guards (10:03, coordinator review): eval_only_start now logs the global norms of all LoRA A and
  B leaves and one B leaf's sum, the eval seed offset (10,000,000; 32 boards) and the training seed
  range (43,000,000-43,000,799); the run fails unless the restored step equals --eval_expect_step
  (0 for e5_base in a fresh dir, 100 for e5_final), ||B|| is 0 exactly at step 0 and nonzero when
  restored, and eval and train seeds don't overlap. Flags match E3a' (--fp32_master 1, default LoRA
  r16 / alpha 32, --stop_rule 0). The waiting e5_then_queues.sh was replaced by
  e5_then_queues_b.sh (trainer staged as probe/train_v5e_e5b.py; also stops if a run lacks
  eval_only_end). Lesson: `pgrep -f PATTERN` inside `bash -c` matches that shell's own command
  line; kill by PID only after excluding it.
- E3a' steps 40-49 (10:51): win 73.4, 70.3, 70.3, 68.8, 62.5, 82.8, 71.9, 67.2, 60.9, 70.3 %;
  MA(40-49) 69.8 % (published smoothed ~0.6 at 45). Invalid 0.00-0.19, repeats 0.03-0.12.
  ||dA|| 0.022-0.023, ||dB|| 0.023-0.024, entropy 0.279-0.299, grad_norm 0.004-0.005 (0.013 at 47).
  Step time 283-328 s (mean ~306). Stop rule n=50: ma10 69.8 % vs 61.4 %, no stop (resume_c armed).
- HANDOFF NOTE 3 (11:24, written early as insurance; the agent may still be active, check with
  main). Runtime runtimes/agrl-v5e-a7, my session s-aa8b2614-baa7-43f7-a9ea-8760a215d1fa.
  Keepalive: get_runtime every <= 5 min then `bash .cache/settok.sh '<token>'` (never print it);
  execute_code every <= 10 min (subprocess list args, `date; free -g; ps -p 365552`); helper
  `.cache/wait.sh <secs> [token]` (stores the token, sleeps, prints the last gate line);
  `.cache/status.sh N` prints the last N steps' win/invalid/repeats, step times, norms, entropy,
  stop-rule rows. Foreground waits are capped near 180 s. Mirror loop `scripts/colab_pull.sh 30`
  (PID 1077989) passes take ~280 s.
  On the runtime, waiting in order: (1) E3a' PID 365552 (resume_b.sh) to step 100, ~15:10 UTC;
  (2) e3ap_resume_c.sh: on a stop_rule_exit resumes with --stop_rule 0 (verify the resume event's
  step, lr = schedule(Adam count), no recompile); (3) e5_then_queues_b.sh: after ckpt 100, e5_base
  + e5_final (--eval_only, guards), then removes POST_E3AP_HOLD and starts post_e3ap_probes.sh and
  post_e3ap_benches.sh; the two old queue instances (PIDs 426467, 428781) exit on E3a''s exit
  because of the hold file. Reports every 10 steps to main in Korean (next: step 60 ~11:45,
  70 ~12:35, 80 ~13:25, 90 ~14:15, 100 ~15:10). After E5: report win rates with 95% intervals;
  after the probes/benches: analysis/xprof_decode.py (local .cache/xprof_venv) and
  decode_overhead.py per probe, per-fix breakdown to main before any Tunix patch (gate).
- E3a' steps 50-59 (11:34): win 71.9, 68.8, 75.0, 73.4, 75.0, 73.4, 71.9, 73.4, 62.5, 71.9 %;
  MA(50-59) 71.7 % (+1.9 over 40-49: the curve is flattening). Invalid 0.00-0.16, repeats
  0.05-0.23. ||dA|| 0.021-0.022, ||dB|| 0.023-0.024, entropy 0.275-0.288, grad_norm 0.0035-0.008.
  Step time 266-302 s (mean ~280). Stop rule n=60: 71.7 % vs 66.4 %, no stop.
- Stability diagnostics (11:50, analysis/stability.py, logs only, steps 0-61): per-step win wobble is
  sampling noise: detrended SD / binomial SE (64 games) = 1.07, 1.47, 0.97, 0.88, 1.02, 0.63 per
  decade (SE 5.3-6.2 pt); steps 58/60 (62.5/60.9) are within 2 SE of 72 %. No zero-advantage groups
  at any step (rewards are continuous: step cost, game length), so every game and turn carries a
  nonzero advantage; groups with all 8 won rise 0 -> 1-3 of 8 after step 30 (their signal is game
  length only); groups with a win/loss contrast 5-8 of 8. Within-group reward SD falls 4.8 -> 1.8.
  pg_clipfrac = 0 and IS ratio = 1.000 at every step: structural (one update per step, old logp =
  stop_gradient(current)), so epsilon 0.003/0.005 never acts. lr constant 3e-5 to step 39, then
  2.99e-5 (42) -> 2.26e-5 (61); MA10 gains +17.2, +17.5, +7.9, +4.2, +1.9 per decade: the
  flattening starts at steps 20-40, before the decay. Loss and pg-loss are zero-mean (+-3e-4,
  +-3e-7: normalised advantages at ratio 1), grad_norm 0.004-0.006 flat, entropy 0.32 -> 0.28,
  sampler/trainer seq KL ~5e-4.
- Stop rule fired (11:47:05) at n=63: MA10 70.6 % vs 69.5 % 15 steps earlier (< 2 points); ckpt 63
  saved; resume_c resumed at 11:47:22 (sources matched the baseline), resume event ckpt_step 63,
  train_steps 63, global_steps 63; lr at 63 by the schedule = 2.13e-5. The two old queue instances
  exited on the hold file as designed.
- Mirror gap found (11:52): colab_pull.sh skips files over 200 MB, and every E3 checkpoint's
  optimizer state (fp32 master + Adam) is one 262 MB file, so local ckpts 5-60 hold model params
  only (37 MB of 287 MB). New scripts/ckpt_pull.sh (loop every 300 s, curl, 262 MB in 25 s) copies
  the big ckpt files of e3* runs and /content/rl/ckpt_keep; ckpt 60's optimizer file fetched.
  The run keeps only its last two checkpoints on the runtime, so ckpt 60 was copied to
  /content/rl/ckpt_keep/e3ap_v2_actor/60 at 11:51 for A.
- Proposal A approved (11:55): scripts/e5_A_then_queues.sh replaced e5_then_queues_b.sh (PID
  kill from Python, no shell self-match): E5 -> A (e3ap_lrA from the kept ckpt 60, --learning_rate
  1e-4 --lr_end 1e-4 --lr_decay none, --num_steps 80, all else as E3a', A_HOLD stops it) -> queues.
- Local crash (12:06): the local WSL machine froze at 11:56 UTC (20:56 KST) and was restarted at
  11:59 UTC (20:59 KST). Cause: host memory pressure (Windows 15.8 GB RAM nearly full, WSL capped
  at 8 GB). The runtime and the training survived: last keepalive calls 11:53 UTC, next 12:03 UTC
  (a 10 min gap, inside the 30 min reclaim window seen on 12-03). Lost: the driving agent and the
  local mirror loops (colab_pull.sh, ckpt_pull.sh); main restarted the loops (colab_pull.sh 90,
  ckpt_pull.sh 300) and a memory watchdog (~/.local/bin/memwatch.sh), refreshed the token at
  12:03, and a new agent took over the keepalive at 12:05 (get_runtime, execute_code in session
  keepalive-rl). On the runtime at 12:05: E3a' PID 481865 (resumed from ckpt 63) and
  e5_A_then_queues.sh PID 484182 waiting; 23 GiB available. Local rules from now on: no local
  model runs, no extra parallel downloads, at most one headless Chrome, light analysis only.
- HANDOFF NOTE 4 (12:12, planned WSL shutdown for the sparse-disk conversion, gap 10-20 min).
  Last keepalive calls: get_runtime 12:11 UTC (token stored with settok.sh, expires 13:11),
  execute_code 12:11 UTC in session runtimes/agrl-v5e-a7/sessions/keepalive-rl (mine; use new
  executionIds). Next ones due by 12:16 (get_runtime) and 12:21 (execute_code).
  On the runtime: E3a' PID 481865 (--resume 1 from ckpt 63, --stop_rule 0) has finished the rerun
  of step 63 (games.jsonl 4096 lines = 64 steps x 64 games) at ~12:10; ~280 s per step, so step
  70 ~12:43, 80 ~13:30, 90 ~14:17, step 100 ~15:05 UTC. Note: the step counter after the resume
  is at 63-64 now, not 65. e5_A_then_queues.sh PID 484182 waits for E3a' to exit, then E5
  (e5_base, e5_final), then A (e3ap_lrA from ckpt_keep 60, lr 1e-4 const, to 80), then the probe
  and bench queues. Host available 17-23 GiB.
  Local: colab_pull.sh 90, ckpt_pull.sh 300 and memwatch.sh were started by main (they die with
  WSL; main restarts them). Mirror games.jsonl tail lags by a few minutes; gate.py on a partial
  last step shows n<64. Next reports to main: step 70, then every 10 steps (.cache/status.sh 10).
- Planned WSL restart (12:17 UTC, 21:17 KST, sparse-disk conversion) done; runtime and E3a' (PID
  481865, step 65 in progress) and e5_A_then_queues.sh (PID 484182) unaffected; a new agent took
  over the keepalive at 12:23 UTC (get_runtime 12:23, execute_code 12:23 in session keepalive-rl2).
- Second WSL restart (12:31 UTC, 21:31 KST, disk compaction); main kept the keepalive (12:32 UTC,
  session keepalive-main); runtime, E3a' and the queue unaffected; keepalive back with the agent at 12:33.
- E3a' steps 60-69 (12:46): win 60.9, 71.9, 71.9, 56.2, 67.2, 76.6, 84.4, 79.7, 78.1, 75.0 %;
  MA(60-69) 72.2 % (+0.5 over 50-59; steps 65-69 average 78.8 %). Invalid 0.00-0.06, repeats
  0.08-0.23. ||dA|| 0.021-0.023, ||dB|| 0.023-0.025, entropy 0.293 -> 0.270, grad_norm
  0.0036-0.011. Step time 256-301 s (mean ~274) except step 63, 1,407 s (stop at 63, resume and
  recompile). Bookkeeping: stop_rule's n counts completed steps (n=k reports step k-1) and
  lora_update_norms' train_step is step+1; gate.py step numbers are the game steps.
- E3a' steps 70-79 (13:27): win 81.2, 98.4, 75.0, 78.1, 70.3, 70.3, 70.3, 79.7, 87.5, 71.9 %;
  MA(70-79) 78.3 % (+6.1 over 60-69, after +0.5 and +1.9: the plateau at ~72 % did not hold);
  MA(60-79) 75.2 % (proposal A's reference). Invalid 0.00-0.05, repeats 0.00-0.16. ||dA||
  0.021-0.023, ||dB|| 0.023-0.025, entropy 0.265 -> 0.247, grad_norm 0.0033-0.011. Step time
  213-316 s (70-78 mean ~262). Host avail 16.1 GiB. (Checked: train_metrics' train_step = step,
  lora_update_norms' train_step = step+1.)
- Proposal A dropped (owner, 13:35): MA(70-79) rose to 78.3 % while the lr was decaying, which
  weakens the update-size hypothesis; a stability paragraph went to docs/notes.md (repo, not the
  post). e5_A_then_queues.sh (PID 484182) can't be edited live and A_HOLD alone would also skip the
  queues (it exits before them), so: runs/A_HOLD created at 13:34 and scripts/e5_noA_queues.sh
  started (PID 518052): waits for PID 484182 to exit, then, if E5_DONE exists, no E5_HOLD and no
  e3ap_lrA dir, removes POST_E3AP_HOLD and starts post_e3ap_probes.sh, then post_e3ap_benches.sh.
  E3a' and the E5 part are untouched. Order now: E3a' to 100 -> E5 -> probes M1, R1-R4 -> benches.
- E3a' steps 80-89 (14:20): win 76.6, 73.4, 81.2, 89.1, 81.2, 87.5, 76.6, 71.9, 76.6, 81.2 %;
  MA(80-89) 79.5 % (+1.2 over 70-79). Invalid 0.00-0.08 except 0.20 at step 81, repeats
  0.00-0.19. ||dA|| 0.021-0.024, ||dB|| 0.024-0.026, entropy 0.254 -> 0.244, grad_norm
  0.0037-0.0058. Step time 272-363 s (mean ~293). Host avail 16.1 -> 15.4 GiB (slow drift).
  H4b check ahead: published smoothed ~0.95 at 100, E3a' ~0.80 at 80-89.
- Framing (owner, 14:20): the goal is not the published score. Core claim: the eight-v6e recipe
  runs on one v5e chip and learns (E5: base vs step-100 adapter, 128 held-out games), plus the
  Tunix engine changes that make it fit and run fast. H4b is now a context line (gap reported with
  its causes: LoRA r16 vs full fine-tune, lr, chip memory; no chasing). brief.md promise, main
  question, H4b and decision log, and plan.md (E3a and O1 metrics, A row, a Framing section)
  updated. Checked that what the claim needs is logged: events.jsonl has hbm_peak_GiB, gen_tokens
  and tok_per_busy_s per gen call and global_step_time_s per step, for E3a' and every probe; the
  reference setup publishes no step time, throughput or memory figures, so that comparison is by
  configuration only.
- Runtime lost (14:43 UTC): agrl-v5e-a7 returned NOT_FOUND to execute_code at ~14:43:55 and to
  get_runtime; list_runtimes empty. Last calls: get_runtime 14:40:44, execute_code 14:37:50 (both
  fine; keepalive cadence kept). Created 2026-12-03 14:41 UTC, so it lived ~24 h 02 min: most
  likely the Pro lifetime cap, not idle reclaim. E3a' was in step 95 (26 of 64 games). Local
  mirror: games.jsonl steps 0-94 complete + 95 partial; ckpt 90 complete (params + optimizer,
  300 MB); ckpt 95 optimizer state only (params not yet mirrored, incomplete); ckpts 5-85, the
  kept ckpt 60 and the compile-cache mirror. E5, probes and benches had not started. Asked main
  how to proceed (re-request a v5e-1 and resume from ckpt 90, or end at 90); no create_runtime
  until then. E3a' steps 90-94: win 85.9, 78.1, 90.6, 90.6, 75.0 % (MA 84.1 %).
- analysis/e5_eval.py: E5 summary (Wilson 95% intervals, game length, invalid/repeats, per-board
  paired view, eval-seed range check); tested on synthetic data.
- Rebuild on runtimes/agrl-v5e-b1 (coordinator: option (a)). list_runtimes empty, create_runtime
  v5e-1 at 14:44 (two DEADLINE_EXCEEDED retries of the same requestId), granted 14:46:48 UTC in
  us-west4 (24 h mark 2026-12-05 14:46, 22 h warning 12:46). Keepalive from 14:47 (session
  keepalive-rl2). colab.env points at b1; colab_pull/ckpt_pull re-read it each pass and mirror to
  .cache/runs_mirror/agrl-v5e-b1 (a7 mirror kept as the record of steps 0-94). ckpt_pull now loops
  every 120 s (resume-work.sh updated) so a new checkpoint is local within ~5 min.
  scripts/rebuild_runtime.sh: TUNIX_REF (E3a' ran Tunix e3917fff = patches up to 0008; 0009 only
  for the probes, staged as probe/rl_cluster.py from c2a7f2ed) and an `e3ap CK` mode that stages
  e3ap_v2 with only ckpt 90 and the queue files. scripts/split_by_step.py cut games/events/gen_calls/
  kv_stats at step 90; the rows of steps 90-95 (346 games, 59 events) are kept in the a7 mirror
  as pre_loss_*_steps90plus.jsonl; the curve uses the rerun. Local ckpt 95 (params never mirrored)
  renamed 95_incomplete_params_missing. Checks on b1: ckpt 90 md5 identical (18 files); the venv's
  Tunix .py tree hashes to e2ab5a36..., the same as e3917fff locally. Trainer = rl/ at HEAD, which
  differs from the 09:40 one only by the --eval_only path (git diff 3721e3d..HEAD). Compile cache
  not uploaded (the mirror predates patches 0007/0008, so its keys miss); expect ~20 min of
  compiles on the first steps.
  scripts/b1_queue.sh (started 14:58:37): E3a' --resume 1 from ckpt 90 with the resume_c flags ->
  E5 base/final with the guards -> probes -> benches; refuses a stage that would end past 23 h of
  age, logs "WARN 22h"; B1_HOLD stops it. Locally .cache/wait.sh prints the b1 age and the warning.
- Host memory on b1 after the cold-compile resume (coordinator request, 15:40). The train process
  sits at ~40.6 GB RSS against ~29 GB on a7 after its step-63 resume. Sampled every 60 s
  (probe/memsample2.sh -> runs/memsample.jsonl: VmRSS, VmHWM, RssAnon/File, smaps_rollup,
  majflt, MemAvailable, vmstat):

  | step | RSS GiB (step_end) | avail GiB | step s (b1) | step s (a7, same step) |
  |---:|---:|---:|---:|---:|
  | 90 | 39.22 | 5.82 | 2,041 (cold compile) | 260 |
  | 91 | 39.65 | 5.37 | 394 (train-bucket compiles) | 291 |
  | 92 | 39.65 | 5.38 | 285 | 272 |
  | 93 | 39.64 | 5.39 | 284 | 283 |
  | 94 | 39.67 | 5.38 | 322 | 317 |
  | 95 | 39.66 | 5.37 | 308 | - (lost) |

  The process is all anonymous memory (RssFile 0.64 GB, no swap on the VM, pswpin 0). VmRSS
  15:40-16:04: 40,601 -> 40,617 (VmHWM) -> 40,578 -> 40,621 at the step-95 checkpoint save ->
  40,611 MiB, so flat within 45 MiB. MemAvailable 5.46-5.53 GiB, majflt +64 over the window (the
  checkpoint save). Steps 92-95 average 300 s against 293 s for a7's steps 80-89. Decision (a):
  harmless, left alone. The extra ~11 GB stays from the cold compile and does not grow (tcmalloc
  most likely keeps the compile-time allocations; not verified). Hostguard stays at 3 GiB. Not tried: TCMALLOC_RELEASE_RATE, a
  restart at ckpt 95. Rerun win rates 90-95: 85.9, 75.0, 84.4, 90.6, 68.8, 84.4 % (pre-loss
  90-94: 85.9, 78.1, 90.6, 90.6, 75.0). ckpt 95 committed at ~16:04.
  Compile cache: scripts/mirror_jax_cache.sh takes JAX_MIRROR; a loop (600 s) mirrors b1's cache
  (the e3917fff sources) into .cache/jax_cache_mirror_b1 (20 files at 15:46), and
  rebuild_runtime.sh `e3ap` uploads it, so a later loss avoids the cold compile.
- E3a' reached step 100 (16:24:17 UTC, exit 0, ckpt 100 committed; b1 run time 1.3 h from ckpt
  90). Steps 90-99 (rerun on b1): win 85.9, 75.0, 84.4, 90.6, 68.8, 84.4, 82.8, 90.6, 79.7,
  87.5 %; MA(90-99) 83.0 % (+3.5 over 80-89). Invalid 0.00-0.14, repeats 0.00-0.11. ||dA||
  0.020-0.022, ||dB|| 0.023-0.025, entropy 0.254 -> 0.281 -> 0.271 (the pre-loss 90-94 rose the
  same way, 0.251 -> 0.269, so not a resume artifact), grad_norm 0.0033-0.005. Step time 278-322 s
  (92-99), 2,041 s at 90 (cold compile) and 394 s at 91.
  Whole run, decade means: 23.0, 40.2, 57.7, 65.6, 69.8, 71.7, 72.2, 78.3, 79.5, 83.0 %.
  5-step means against the published curve (context only, H4b): 26-30 59.4 % (published ~0.45
  at 30), 41-45 70.9 % (~0.6 at 45), 96-99 85.2 % (~0.95 at 100). H4a: 0-4 18.8 % -> 16-20
  49.4 % (+30.6 points, holds). The queue moved on to E5 (e5_base started 16:24:22).
- E5 (b1, 16:24-17:20 UTC; analysis/e5_eval.py on the mirrored games.jsonl): 32 held-out boards
  (seeds 10,000,000-10,000,031) x 4 games, temperature 0.7, vanilla_v2 with LoRA in the forward.
  | | win (95% Wilson) | game length | invalid / game | repeats / game |
  |---|---|---:|---:|---:|
  | base (zero LoRA) | 28.1 % [21.1, 36.5] (36/128) | 21.04 | 0.91 | 1.06 |
  | E3a' step 100 | 91.4 % [85.3, 95.1] (117/128) | 16.70 | 0.01 | 0.06 |
  Per board: the adapter is better on 29 of 32, worse on 1, tied on 2. The intervals do not
  overlap, so H4c holds. Guards: e5_base restored step 0, ||B|| = 0, ||A|| 77.99 (the random
  init); e5_final restored step 100, ||B|| 1.163, ||A|| 78.01, first B leaf sum -0.0336; eval and
  train seeds disjoint (43,000,000-43,000,799); both runs ended with eval_only_end (128 batches;
  1,409 s and 1,264 s). Note: the base model wins 28.1 % here against the recipe's 9.4 % on 32
  games with 22.44 strikes; not chased (different boards and game count; our base loses
  mostly by running out of 23 strikes, length 21.0). Training win rate at 96-99 was 85.2 %;
  the held-out 91.4 % is in line (4 games per board instead of 8, other boards).
  The probe queue started at 17:20:27 and the bench queue at 17:20:57 (runtime age 2.57 h).
- Probes on b1: pq_m1 done (step 0 1,747 s, step 1 397 s; RSS 15 -> 33.2 GB over the cold
  compile, +1.4 GB at the xprof stop, min avail 12.5 GiB). pq_r1 killed by the host guard at
  18:28:08 (exit 137): RSS 34.8 GB at step 0's end, 36.8 GB during step 1, then avail 9.3 ->
  2.5 GiB in 20 s at the xprof trace stop (xprof_start + 25 s); only step 0 is left (1,703 s).
  Each probe is a fresh process with its own cold compile, and the compile memory stays.
  Fix (coordinator approved 18:3x): POST_E3AP_HOLD set at 18:31 so the first queue stops after
  pq_r2 (still running), and scripts/post_e3ap_probes_b.sh (PID 81718) waits for the old probe and
  bench scripts (PIDs 54766, 56262) and any trainer to exit, removes the hold, then runs pq_r1b
  (rerun, warm cache), R3, R4 and the benches M3, M2 x4, M4. All of these get
  TCMALLOC_AGGRESSIVE_DECOMMIT=true TCMALLOC_RELEASE_RATE=10. The runtime's libtcmalloc.so.4
  (gperftools 4.5.16) has both variables. Trainer runs preload it through run.sh. M3/M2 run python
  without the preload (glibc malloc), so the variables can't affect them and all M2 variants use
  the same allocator. M4 (= M1's config + host timing, tcmalloc + the variables) is checked
  against M1's step time. Hostguard stays at 3 GiB. No age check per stage in _b; projected end at
  ~9 h of age, watched by wait.sh and b1_queue's WARN.
- scripts/age_guard.sh started on b1 (18:3x): sets POST_E3AP_HOLD at 21.5 h of runtime age (each
  _b stage is capped at 2,400-3,600 s, so nothing started ends past 23 h) and logs WARN 22h. This
  replaces an in-script check, because _b is already running and can't be edited. Bench allocator
  note added to docs/notes.md: M2/M3 on glibc, probes/M4 on tcmalloc, no cross-group comparison.
- pq_r2 (page 128, seqs 32, no TCMALLOC env) done at 18:56: step 0 1,025 s, warm step 1 273 s
  (pq_m1's warm step was 397 s); RSS 26.8 GB at step 0's end, 30.1 GB after the xprof stop
  (+3.3 GB), min avail 14.9 GiB. The first queue then skipped R3/R4 on the hold as planned; its
  bench script exited on the hold (18:56:38). _b started pq_r1b at 18:56:41.
- pq_r1b (R1 rerun with the TCMALLOC variables; confirmed in /proc/<pid>/environ, libtcmalloc
  4.5.16 mapped) done at 19:32: step 0 1,461 s, warm step 1 426 s. RSS against pq_r1 (no env, same
  config): end of rollout 18.66 vs 24.96 GB, start of update 22.38 vs 31.99 GB, end of step 0
  26.44 vs 34.84 GB (avail 18.6 vs 10.2 GiB). The xprof stop added nothing (26.73 GB, 3 s). The
  variables return the compile memory. Warm step 1 so far: M1 397 s (seqs 64, page 16), R1b 426 s
  (seqs 32, page 16), R2 273 s (seqs 32, page 128). One step each; game lengths differ, so this is
  not yet a per-fix number (decode_overhead/xprof analysis next). _b chose page 128 for R3/R4;
  pq_r3 started 19:32:26.
- Correction (19:40): pq_r1b's xprof trace has no TPU plane (13 KB, 1,296 events, planes
  '/host:CPU' and 'Megascale Trace' only; stop took 3 s against 25 s in pq_m1). So "the xprof stop
  added nothing" above says nothing about the allocator; the RSS cut before the trace stands.
  Cause not known; it is the first run with the TCMALLOC variables. Watching pq_r3's trace.
  pq_m1's trace is 971 MB of JSON once unzipped: too big for the local WSL; analyse on the runtime
  host after the benches.
- pq_r1b's empty trace explained (19:45): no profiler warnings in its log; kv_stats show the
  engine idle (0 scheduled requests) from s=1,505 to 1,585 of step 1, with decode resuming at 1,595.
  The --xprof_at 1:60:3 window (s=1,546-1,549) fell in that gap, while pq_m1's window
  (1,830-1,855) had 1,900-2,200 scheduled requests per 10 s sample. Not the allocator; the
  variables stay. Empty traces get a later trace-only rerun (window moved into decode, pending
  approval); the per-op analysis starts from pq_m1 and pq_r2.
- Re-trace design (coordinator, 19:47): start xprof on activity (scheduled_requests > 0 in two consecutive kv_stats samples after the step starts; fixed-offset fallback after N s) and log the window's scheduled-request counts beside the trace; plan to be brought for approval after the benches.
- pq_r3 (PLE host, 9 GiB KV, seqs 48, page 128, TCMALLOC variables): step 0 1,415 s, RSS 27.6 GB
  at its end (avail 17.4 GiB). Its xprof window (s=1,509-1,548) produced a full trace (68 MB gz,
  319 MB xplane) with no RSS change across the stop: the variables do not break the profiler.
- pq_r3 done at 20:03: warm step 1 291 s, RSS flat at 27.55 GB (avail 17.4 GiB). pq_r4 (PLE host,
  9 GiB KV, seqs 64, page 128) started 20:03:19.
- b1 lost at 20:16-20:18 UTC (age 5.5 h): get_runtime and execute_code return NOT_FOUND,
  list_runtimes is empty, the proxy returns 404. Not the age cap, not memory (pq_r4 step 0 at
  s=663, RSS 19.3 GB, avail ~9 GiB free + cache in the last sample). Saved locally: E3a' ckpts 90/95/100,
  E5 base/final, probe runs pq_m1/r1/r1b/r2/r3 with the M1/R2/R3 traces, the JAX cache mirror
  (2.1 GB, 81 entries). Lost: pq_r4 (in its step 0) and all benches (M3, M2 x4, M4) not yet run.
  No new runtime created; waiting for the coordinator.
- b1 loss, details (20:30): last good keepalive get_runtime 20:14:50 and execute_code 20:14:53
  (pq_r4 s=577 then); first failure at 20:18 (both NOT_FOUND). Not the 24 h cap (age 5.5 h), not
  memory (RSS 19.3 GB, hostguard silent). Second unexplained loss of a v5e-1 at about 5.5 h in this
  project; recorded as a Colab-side reclaim.
- Compute-unit check before a rebuild (coordinator's condition): get_subscription only returns the
  tier (Pro), no balance. list_runtime_specs now marks A100 (both shapes), G4, L4 and V6E1 as not
  eligible; earlier in this project all of them were eligible (H100 never was). T4, CPU and V5E1
  remain eligible. Losing the premium accelerators is consistent with the compute units being used
  up or nearly so, which would also explain the reclaim. The balance can't be read through the
  API, so whether ~5 h of v5e-1 (about 25 units at an assumed 5 units/h, plus margin) fits is not
  known. No runtime created; reported to the coordinator.
- Local (b), within the WSL limits: analysis/xprof_stream.py stream-parses a trace.json.gz (RSS
  about 20 MB, MemAvailable stayed above 3.7 GB). Outputs in analysis/out/pq_r{2,3}.xprof.txt. Both
  3 s windows sit inside decode: TPU busy 100.0% (R2) and 98.6% (R3, one 37 ms gap), so the host
  is not starving the chip there. jit__decode_loop_fn takes 81.4 ms per call (R2, seqs 32) and 95.6 ms
  (R3, seqs 48). The ragged paged-attention decode kernels (rpad-*-p128) take 21% (R2) and 23% (R3)
  of the op time, which double-counts ops nested in the while loop. decode_overhead.py calls gives
  ms/token in the busiest band: M1 17.8 (seqs 64, page 16), R1b 13.6, R2 11.1 (both seqs 32, at 28-39
  calls in flight), and R3 13.5 (40-55 calls in flight). At the same band and seqs, page 128 against
  page 16 is 11.1 against 13.6 ms/token. M1 not parsed, per the coordinator.

## Round D1: draft (2026-12-05, owner decision: no more runs, compute units used up)

- docs/inventory.md written before outlining: every result with file, run tag, measure and n, and
  the planned items with no data (R4, M3, M2 x4, M4, R1b trace, O2, O3, A, E1f, E4, C1, held-out
  curve, per-probe HBM by component, the lost E1 (b)/(c0) logs). None of them is in the post.
- Main run, E5 and probe data copied from the local mirrors into results/raw (e3ap_v2 is the
  canonical 100-step record: a7 steps 0-89 + b1 steps 90-99; gen_calls gzipped).
  analysis/post_numbers.py recomputes every post number into docs/results.md (AUTO:post);
  analysis/post_figs.py draws memory, curve and heldout from results/raw and results/probe;
  analysis/cover.py draws three cover candidates (ruler, chips, board). New outputs in
  analysis/out: e3ap_stability.txt, e3ap_phase_times.txt, e3a_lora_delta_5_10.txt (recomputed
  from the local E3a checkpoints: ||A10 - A5|| 1.6289e-03, ||A|| 77.994), probe_calls.md.
- Claims not traceable to a repo file were cut from the draft: the E1 (b)/(c0) vLLM failures
  (logs lost with vr-dff3), the rollout/train split of a step (only in the E3a journal entry,
  stdout and tensorboard not in raw), "boards repeat" (they don't: 800 distinct training boards).
- Caveat carried into the post's measurement note: pq_r1b (page 16) ran with the tcmalloc
  decommit variables and pq_r2 (page 128) without them.
- Brief: promise and draft structure updated to the owner's framing (2026-12-05).
- Draft on blog branch post-agentic-rl-v5e, _posts/2026-12-09-agentic-rl-v5e.md (date chosen after
  the scheduled 12-07 post; the user decides). Review round D1 running (facts, blind reader, craft,
  scope).

## 2026-12-05 Rounds D1 fixes and D2 (draft)

- D1 fixes applied (docs/reviews/D1/summary.md). Layout check: the recipe's generator makes 45
  plane layouts; the 800 training boards cover all 45 and the 32 held-out boards use 22 of them
  (analysis/layouts.py, analysis/out/layouts.txt). Post says held-out games, not new positions.
- Curve figure: bf16 line removed (confound). Cover: B (chips) chosen; images moved to
  img/posts/20261209 to match the post date.
- D2 (blind reader + facts, last round): 10 accepted, 1 declined (docs/reviews/D2/summary.md).
  Added patch 0006 (single-sequence micro-batches) and the donation alternative; page-size
  sentence names max_num_seqs 32. Review rounds stop here (max 2).
- README rewritten with Results at a glance and Reproduce.

## 2026-12-05 Fresh-reader rounds and checker (blog-post step 5.3)

- Owner caught two skipped steps: cover messages without numbers (decided 2026-12-03) and the
  blog-post fresh reader on the rendered page, up to 3 readers. Both run now; also a skill audit
  against blog-post and research-post (missed: experiments-stage review, research-repo R round,
  preview themes, re-review of the PR, LinkedIn/X drafts, full Gate B).
- Patch references in prose replaced by descriptive link text.
- Covers: chip map, weight copies, held-out games drawn (numbers removed after owner's note); owner
  asked for a cover matching the title: `one_chip` (analysis/cover.py --one) is the post cover.
- Readers 1-3 on the rendered preview (ledger F1-F3): reader 3 reads it mostly straight through and
  remembers the promise. Cuts parked in notes.md. Checker (C1): cover message and seven sentences
  corrected to the material.
- Figures: source notes in words, third memory bar labeled.
- Next: experiments-stage review (repo/text gaps only, no runs), research-repo R round, cover
  candidate sheet with the new cover, preview themes, PR re-review, LinkedIn/X, Gate B.


## 2026-12-05 Repo review R1 (research-repo, fix mode)

- Two reviews (repo workflow with skeptics; experiments-stage review), 19 rows in
  docs/reviews/R1/summary.md and the ledger.
- docs/results.md now holds every number the post quotes: analysis/post_numbers.py adds the memory
  ladder, LoRA delta, layouts, learning detail, E5 temperature and the failed runs, each row with
  its source file; a Setup and provenance section replaces the template text.
- Template leftovers removed (bench/, run_all.sh, summary.py, plots.py, template test); new CPU
  test tests/test_post_numbers.py; rl/ tests skipped without JAX.
- Home path stripped from analysis/out/e3a_lora_delta_5_10.txt; check_secrets.sh greps for
  home paths. The path stays in history (e6e9c93) until the owner decides on a rewrite.
- README: KV-page row removed, patch set 0001-0008 stated, Reproduce copies the switch flags.
- brief and plan: engine speed-up thread closed. Moving state files to archive/ waits for the
  owner's go-public decision.

## 2026-12-05 Experiments-stage review (round 4), repo round R1, PR re-review

- Experiments review (no runs possible): KV page-size sentence had the probe setup wrong (max_num_seqs
  32 vs 64, both 32 games in flight) and lost the allocator caveat; sentence cut from the post and
  parked. "29 of 32 boards" counted repeated layouts (22 distinct); clause cut. Stale engine-speed
  plan threads closed in brief/plan (R1).
- R1 (research-repo fix mode): see docs/reviews/R1/summary.md. Open for the owner: local home path
  in commit e6e9c93 and the personal email in commit and patch headers (history rewrite before going
  public); archive/ move at go-public time.
- Blog PR #75 /code-review (medium): repo private (links 404 until public, owner decision); median
  310 s (warm steps), 47 GiB, leave-one-out baseline wording fixed; unused cover candidates kept in
  the image folder as the blog-post skill asks.
- LinkedIn and X drafts written (Gate B). Preview themes and phone width not checked locally:
  headless Chrome hangs on this machine; owner checks on the Mac.

## 2026-12-05 Restructure: the walls in the order they were hit (owner request)

- Owner: the post lacked the story of the struggle. Approved structure: vLLM has no room, taking
  turns finds the nnx.jit copy (fixed first by donation), the host runs out of RAM, stop moving the
  weights (vanilla_v2 sharing; split step replaces donation), the adapter that did not move,
  results with the runtime losses in one paragraph. Facts only, no first-person feelings.
- Dead-end records added to results.md ("Dead ends the post narrates"); vLLM (b)/(c0) cited from
  the journal (logs lost). Fresh reader on the new draft: reads straight through. Checker: order of
  the copy fix, the runtime-loss cause, the dropped retry and the resume causes corrected.

## 2026-12-05 New cover: cardboard TPU with a paper plane (owner pick H2)

- Owner wanted the "poor man" idea in the picture rather than in text. Rounds on the cover page:
  A to C (band-aids on the v5e chip, a ghosted v6e-8, an eight-socket board), then D to G with no
  chip comparison (paper plane, overpacked carry-on, three games across training, cardboard TPU),
  then H1/H2 combining G and D. Owner picked H2.
- H2: cardboard chip with "TPU" in marker, tape, a coin for a heat sink, the board doodled on it
  (a plane layout the recipe's generator makes; misses off the plane), an orange paper plane taking
  off from a hit along a dashed path, on squared paper. No numbers, no message line.
- `analysis/cover.py --one` now writes docs/figures/cover.png (H2); the old cover is `--one-v5e`;
  every candidate round has its own flag. The blog's cover is a single PNG with no dark pair.
- Surface change (owner): H2's cream matched the 12/6 post's cover next to it. Three surfaces drawn
  (green cutting mat, pale blue drafting pad, dark slate) and checked beside the 12/6 card; owner
  picked H2a, the green cutting mat with a ruler edge. `--one` renders it; H2 stays as `--takeoff`.

## 2026-12-05 Story rewrite (owner request)

- Owner (Korean, paraphrased): make the post smell human, built on the story of struggling through
  it, with how each problem got solved along the way; restructure. Earlier owner notes kept: read
  straight through, few side comparisons, verification in the repo behind one link. Also approved:
  results name Google's further run (about 95% after 100 steps, full fp32 fine-tune on a v6e-8)
  against ours (83.0% training MA(90-99), 91.4% held-out) and call ours a result to be happy with
  for one chip and a small adapter; the Colab Pro subscription and its compute units used up; the
  ending "Eight chips are optional" in place of the three-lessons heading.
- Outline in brief.md ("Structure update, story rewrite"). Human moments only from this journal:
  the fp32 load failing, the walls in the order hit, three runtimes lost between 12:35 and 13:44 UTC
  and 23 requests over 1 h 50 min before the fourth, the host guard at 142 MiB, the flat bf16 run,
  the fp32 restart's donate-twice crash, planned stops at 5 and 63 and the runtime loss at 95, the
  google/tunix PRs #3601-#3605, compute units used up.
- Blog work rides on the cover PR (bzantium/bzantium.github.io#78, branch agentic-rl-cover-h2) so
  cover and text land together.
- Owner-provided (2026-12-05, via the coordinator), for the post's opening: the motive is personal.
  The owner read Google's post and wanted to reproduce it; renting a v6e-8 on Google Cloud was too
  expensive for them. Colab Pro lists TPU v6e, but a v6e runtime was never available whenever they
  tried, so they decided to try a single v5e-1. No price is stated in the post.
- Reader rounds 0-3 (independent subagents on the rendered text, rounds 1-3 with the LinkedIn draft;
  docs/reviews/S/). Changes: donation and sharing explained in plain terms, HBM and XLA defined,
  runtime timeline cut and the section now leads into the shared-weights fix, the 5-step comparison
  with the published curve cut (starting points kept in one sentence), "I thought ... It wasn't."
  removed. Kept against reader advice: the owner-approved closing line and heading.
- Blog: commits on bzantium/bzantium.github.io#78 (branch agentic-rl-cover-h2), retitled to cover
  both. LinkedIn draft in brief.md (no earlier draft was saved in either repo).

## Trim after the post (2026-12-05)

- Post final on blog main (bbe9bff). Reference trace: the post links docs/results.md,
  patches/tunix/0002 and 0003, and README#reproduce; every number comes from the AUTO:post block or
  the hand table "Dead ends the post narrates" in docs/results.md. Table in docs/trim.md
  (committed first on branch trim-after-post).
- 383 tracked files, 24.2 MB -> keep 115 (4.1 MB), archive 80 (4.5 MB), delete 188 (15.6 MB).
  Deleted: unchosen covers, the rollout config search and superseded runs, gen_calls and kv_stats of
  kept runs, queue and one-off scripts, uncited analysis. Archived: notes, inventory, and the runs
  and analysis docs/upstream.md cites (upstream-evidence/).
- post_numbers.py drops the rollout-probe table and failed rows of runs no longer in results/raw;
  no post number changed. rl/train_v5e.py left byte-identical (tunix_md5_baseline covers it).
- Verify: pytest (pipeline test) passed; post_numbers.py output equals the AUTO block; post_figs.py
  and cover.py --one regenerate identical figures; check_secrets.sh shows only the known harmless
  hits; README Reproduce step 1 dry-run (patches 0001-0008 apply on 9fab9073, tarball builds);
  every post and README link resolves on the branch.
- docs/going-public.md and docs/trim.md stay in docs/ until the history rewrite, then move here.
