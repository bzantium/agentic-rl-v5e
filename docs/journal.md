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
- **Next:** Gate A.
