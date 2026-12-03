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
