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

## U6. Tunix: the PEFT/RL train step copies the whole frozen base every step (module not donated)

- **Project:** google/tunix @ 144717f and main @ 9fab907, flax 0.12.8 and 0.12.10
- **Repro:** `results/probe/p4b_step_memory.py 2048 fwd fwd_donate grad grad_donate` (one v5e chip,
  Gemma 4 E2B bf16 + LoRA r16); results in results/probe/p4b_c2048.log (pinned) and the latest-stack
  log under results/raw/latest_probes/.
- **Observed:** `nnx.jit` over the module returns every module variable as an output, so without
  donation the 8.7 GiB frozen base is written to new buffers: HLO temporaries 17.53 GB (forward
  only) and 18.66 GB (LoRA gradient) at 2,048 tokens, OOM on a 15.75 GiB chip. Donating the module
  (`donate_argnums=0`) aliases it: 1.11 GiB and 3.25 GiB, the same as a hand-split
  `jax.jit` over (LoRA, frozen) states (3.24 GiB). Inside the recipe this is the failure of run
  `e1e_naive`: "HLO temporaries (18.08G) exceeds available HBM (15.75G)" in `update_actor`.
  tunix/sft/peft_trainer.py:677 (main): `nnx.jit(train_step, donate_argnames=("optimizer",
  "grad_accumulator"))`; the eval step at :680 has no donation either.
- **Expected:** a LoRA step over a frozen base needs about the base plus activations, not twice
  the base.
- **Workaround here:** `--donate_model 1` in rl/train_v5e.py adds "model" to the donated names.
- **Latest:** still reproduces on Tunix main @ 9fab907 with flax 0.12.10 (2026-12-03).
- **Proposed fix:** PR: donate the model in the train step (and the eval step), or jit over split
  (trainable, frozen) states so frozen leaves are inputs only. Possibly also a flax issue: `nnx.jit`
  could skip outputting variables that the function did not change.

## U7. Tunix: `exact_token_continuity` removed from the configs without a deprecation path

- **Project:** google/tunix, removed in 866ae419 (2026-11-09, "Code update"); present at 144717f
- **Observed:** `GRPOConfig(..., exact_token_continuity=True)` (as the Plane Strike recipe sets it)
  raises `TypeError: GRPOConfig.__init__() got an unexpected keyword argument
  'exact_token_continuity'` on main @ 9fab907. The behavior it enabled is now always on when a
  tokenizer and chat parser are given, so old configs that set it to `True` mean the same thing.
- **Expected:** accept the key for a release with a deprecation warning (ignore `True`, raise on
  `False` since that path is gone).
- **Workaround here:** the trainer drops config keys the installed class lacks and logs them
  (`config_options_dropped`); checked by hand that main's behavior equals `True` (journal, round 3).
- **Latest:** reproduces on main @ 9fab907.
- **Proposed fix:** small PR (accept and warn) or an issue; low priority.

## Candidates (not confirmed as upstream bugs yet)

- **vLLM init with `load_format=dummy` on host RAM:** the recipe's random-weight vLLM init was
  OOM-killed on a 47 GB host (run `e1b_lora_vllm_randinit_hostoom`); to check how much host RAM
  the dummy init takes and whether it is expected.
