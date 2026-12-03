# Upstream bugs and gaps

Found during this run; nothing has been filed. Each entry: project and version, what happens,
where, the workaround here, whether it still reproduces upstream, and a proposed fix.

## U1. Tunix: Gemma 4 vLLM mapping splits LoRA tensors as if they were the fused kv weight

- **Project:** google/tunix @ 144717f (2026-10-07), with vllm-tpu 0.29.0
- **Repro:** `repros/tunix_gemma4_lora_kv_split.py` (CPU); on the chip, any LoRA actor passed to
  `VllmRollout` (run `e1e_naive_try1_lora_sync_bug`).
- **Observed:** `RLCluster` -> `VllmRollout.__init__` (tunix/rl/rollout/vllm_rollout.py:96) calls
  `load_checkpoint(state)` with the whole actor state, LoRA included; `preprocess_src_state`
  (tunix/models/gemma4/mapping_vllm_jax.py:173) matches `'attn.kv_einsum.w' in src_key`, so
  `kv_einsum.w_lora_b` (16, 2, 1, 256) is split into k/v; transfer fails in
  tunix/generate/utils.py:773 with `ShapeMismatchError: Cannot shrink dimension 1 for
  layers.0.attn.k_einsum.w: 2 -> 1`. The same substring test at :181 (`'mlp.gate_proj.kernel'`)
  would put `gate_proj.kernel_lora_*` into the gate/up dictionaries.
- **Expected:** LoRA leaves are not treated as base weights (exact key match on the last path
  element), and the initial sync either filters to `nnx.Param` minus `nnx.LoRAParam` or merges.
- **Workaround here:** the initial `load_checkpoint` is skipped (vLLM already loaded the same
  checkpoint and LoRA B starts at zero); later syncs pass a merged, LoRA-free state
  (rl/timeshare.py).
- **Latest:** by code reading, still present on Tunix main @ 9fab907 (2026-12-02): same substring tests at mapping_vllm_jax.py:173 and :181, `load_checkpoint(state)` with the full state now at vllm_rollout.py:101. Runtime confirmation on the latest stack pending.
- **Proposed fix:** PR: compare the final path elements (`keys[-2:] == ('kv_einsum', 'w')`,
  `keys[-2:] == ('gate_proj', 'kernel')`) instead of substrings, and filter LoRA leaves in
  `VllmRollout.__init__` when the mapping has no LoRA entries.

## U2. Tunix: `offload_to_cpu=True` does not cover the vLLM rollout

- **Project:** google/tunix @ 144717f
- **Repro:** recipe at mesh (1,1) with a LoRA bf16 actor and `ClusterConfig(offload_to_cpu=True)`
  on one 16 GB v5e chip (run `e1c0_offload`).
- **Observed:** vLLM's weight load fails exactly as without the flag (RESOURCE_EXHAUSTED at
  `language_model.layers.26.mlp.down_proj.weight`, 22 MB free): the actor stays on the chip while
  vLLM loads, and nothing moves vLLM's weights or KV pool off the chip during training.
  tunix/rl/rl_cluster.py:344: `# TODO(linchai): maybe support offloading for vllm rollout.`
- **Expected:** with `offload_to_cpu`, the actor is on host while vLLM is built and rolls out,
  and vLLM's weights and KV pool leave the chip while the actor trains.
- **Workaround here:** rl/timeshare.py (per-phase moves of both sides).
- **Latest:** by code reading, still present on Tunix main @ 9fab907: the TODO is now at rl_cluster.py:695. Main added `WeightPlacement` (rl_cluster.py:85), which shares or swaps one copy for the `vanilla`/`vanilla_v2` engines only; vLLM is always `SEPARATE` (rl_cluster.py:323-327).
- **Proposed fix:** issue first (design: where the phase boundaries are in the agentic learner,
  which overlaps rollout and training inside a step), then a PR built on `delete_kv_cache` /
  `reinitialize_kv_cache` plus moving the runner state between memory kinds.

## U3. Tunix: no LoRA mapping from a Gemma 4 actor to vLLM

- **Project:** google/tunix @ 144717f
- **Observed:** `LORA_TO_HF_MAPPINGS: Dict[str, MappingEntry] = {}`
  (tunix/models/gemma4/mapping_vllm_jax.py:143); `RLCluster.sync_weights` with a LoRA actor sends
  only `nnx.LoRAParam` leaves (rl_cluster.py, `sync_weights`), which have nowhere to go.
  vllm_sampler.py:204 notes LoRA "not taking effect until vLLM Jax backend support lora".
- **Expected:** a LoRA actor's update reaches the rollout engine, as adapters or merged.
- **Workaround here:** merge W + (alpha/r) A B from the frozen base on every sync and send a full
  LoRA-free state (rl/timeshare.py).
- **Latest:** by code reading, still present on Tunix main @ 9fab907 (`LORA_TO_HF_MAPPINGS = {}` at mapping_vllm_jax.py:143).
- **Proposed fix:** PR: a merge-on-sync path in `sync_weights` for models without LoRA mappings
  (merge from the frozen base, never cumulatively in bf16).

## U4. vllm-tpu 0.29.0 can't install on Python 3.13 (nixl==0.3.0 has no cp313 wheel)

- **Project:** vllm-tpu 0.29.0 on PyPI
- **Observed:** `uv pip install vllm-tpu==0.29.0` on Colab's Python 3.13: "nixl==0.3.0 has no
  wheels with a matching Python ABI tag (cp313)" (results/probe/install_system_env_accident.log).
- **Workaround here:** Python 3.12 venv.
- **Latest:** still reproduces: vllm-tpu 0.34.0 (latest, 2026-12) still requires `nixl==0.3.0`, whose wheels are cp39-cp312 only (checked on PyPI; nixl itself is at 1.5.2). Worth an issue: Python 3.13 is the default on Colab TPU runtimes.
- **Proposed fix:** issue only if it still reproduces on the latest release.

## U5. `kernels` 0.19.1 breaks `import transformers.activations` in transformers 5.12.1

- **Project:** huggingface transformers 5.12.1 with kernels 0.19.1 (pulled into the vllm-tpu
  0.29.0 venv, required by nothing)
- **Observed:** importing vLLM fails in transformers/integrations/hub_kernels.py:105
  (`LayerRepository(...)` without a revision) with "Either a revision or a version must be
  specified." (results/probe/p3_u0.9_run1_cold_timeout.log history; first P3 attempt).
- **Workaround here:** `uv pip uninstall kernels`.
- **Latest:** not hit on the latest stack: the vllm-tpu 0.34.0 install does not pull `kernels` (results/probe/p0_latest_freeze.txt). Drop unless it shows up again.
- **Proposed fix:** issue only if it reproduces with the latest transformers and kernels.

## Candidates (not confirmed as upstream bugs yet)

- **NNX module-level jit copies the frozen base:** a LoRA step written as `nnx.jit` +
  `nnx.value_and_grad` over the whole module needs 17.5-18.8 GB of temporaries regardless of
  length (P4, P4b), against 3.25-4.77 GiB when the frozen state is split out. To check: whether
  Tunix's trainer path does the same on one chip (E1), and the minimal flax repro.
- **vLLM init with `load_format=dummy` on host RAM:** the recipe's random-weight vLLM init was
  OOM-killed on a 47 GB host (run `e1b_lora_vllm_randinit_hostoom`); to check how much host RAM
  the dummy init takes and whether it is expected.
