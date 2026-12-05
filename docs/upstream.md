# Upstream bugs and gaps

Gate B priority (user, 2026-12-03): U6 as a PR (now branch commit fcafb7aa), U1 as a PR, U3 as an issue then a merge-on-sync
PR if ours works, U2 as a design issue later, U4 as a vllm-tpu issue. Filed 2026-12-05: google/tunix#3601-#3605 (see the table).

Found during this run. Runs named below (`e1a_v2_*`, `pq_*`) and `analysis/decode_overhead.md`
are under `archive/research-post/upstream-evidence/` since the trim (archive/research-post/trim.md); the rest is
in the tree. Each entry: project and version, what happens,
where, the workaround here, whether it still reproduces upstream, and a proposed fix.

## Tunix fix branch

Fixes are small commits on a local branch, not monkeypatches: `../tunix-v5e` (sibling of this
repo), branch `v5e-fixes` off google/tunix main @ 9fab9073 (the commit `venv_latest` pins). Push is
disabled on its remote. The runs install it with `uv pip install --no-deps` over the pinned main;
the patches are exported to `patches/tunix/` (`git am` onto 9fab9073 reproduces the branch).
Nothing pushed or filed.

| Patch | Commit | Entry | Status |
|---|---|---|---|
| 0001 paged_attention: leave out_dtype to Tokamax when it is the query dtype | 854211ad | U8 | google/tunix#3603 |
| 0002 peft_trainer: jit LoRA steps with the frozen base as input only | fcafb7aa | U6 | google/tunix#3601 |
| 0003 rl_cluster: share a LoRA actor's weights with a colocated vanilla_v2 rollout | f1bff0dd | U10 | google/tunix#3602 |
| 0004 gemma4 vLLM mapping: match whole path elements, not substrings | 1a844094 | U1 | google/tunix#3604 |
| 0005 vanilla_v2: optional fixed KV cache size per device | 28b32e10 | U11 | google/tunix#3605 |
| 0006 agentic RL: train micro-batches smaller than one group | a726061a | U12 | CPU test passes; chip check pending |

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
- **Latest:** confirmed at runtime on Tunix main @ 9fab907 (2026-12-03, CPU, venv_latest):
  `repros/tunix_gemma4_lora_kv_split.py` returns only `layers.0.attn.k_einsum.w (2, 1, 256)` and
  `layers.0.attn.v_einsum.w (2, 1, 256)`: the LoRA B tensor (16, 2, 1, 256) was split as the kv
  weight and its pieces replaced the real k/v weights (which should be (1, 1536, 256)); the base
  weight and LoRA A are gone from the output.
- **Fix (branch commit 1a844094, PR ready):** `preprocess_src_state` compares the last three path
  elements exactly (`('attn', 'kv_einsum', 'w')`, `('mlp', 'gate_proj', 'kernel')`,
  `('mlp', 'up_proj', 'kernel')`); other leaves, LoRA included, pass through. Test:
  `tests/models/gemma4/mapping_vllm_jax_test.py` (2 tests; the LoRA one fails on 9fab907 and
  passes with the fix, CPU on the runtime). Left for a follow-up (U3): filtering LoRA leaves in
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

## U6. Tunix: the PEFT/RL train step copies the whole frozen base every step (module not donated)

- **Project:** google/tunix @ 144717f and main @ 9fab907, flax 0.12.8 and 0.12.10
- **Repro:** `repros/tunix_peft_train_step_copies_model.py` (CPU, minimal); on the chip
  `results/probe/p4b_step_memory.py 2048 fwd fwd_donate grad grad_donate` (one v5e chip,
  Gemma 4 E2B bf16 + LoRA r16); results in results/probe/p4b_c2048.log (pinned) and the latest-stack
  log under results/raw/latest_probes/.
- **Observed:** `nnx.jit` over the module returns every module variable as an output, so without
  donation the 8.7 GiB frozen base is written to new buffers: HLO temporaries 17.53 GB (forward
  only) and 18.66 GB (LoRA gradient) at 2,048 tokens, OOM on a 15.75 GiB chip. Donating the module
  (`donate_argnums=0`) aliases it: 1.11 GiB and 3.25 GiB, the same as a hand-split
  `jax.jit` over (LoRA, frozen) states (3.24 GiB). Inside the recipe this is the failure of run
  `e1e_naive`: "HLO temporaries (18.08G) exceeds available HBM (15.75G)" in `update_actor`.
  tunix/sft/peft_trainer.py:677 (main): `nnx.jit(train_step, donate_argnames=("optimizer",
  "grad_accumulator"))`; the eval step at :680 (`nnx.jit(eval_step)`, nothing donated) does the
  same: run `e1v_vanilla_shared` trained one step with the donated train step and then died in
  `jit__eval_step` with "HLO temporaries (18.08G) exceeds available HBM (15.75G)".
- **Expected:** a LoRA step over a frozen base needs about the base plus activations, not twice
  the base.
- **Workaround here:** `--donate_model 1` in rl/train_v5e.py donates the model in both steps;
  `--split_step 1` (rl/split_step.py) jits both over split (frozen, rest) states so the frozen
  base is an input only and its arrays survive (needed when a rollout engine shares them).
- **Latest:** confirmed at runtime on Tunix main @ 9fab907 with flax 0.12.10 (2026-12-03):
  `repros/tunix_peft_train_step_copies_model.py` (CPU, `PeftTrainer` itself, toy LoRA model with
  a 64 MiB frozen weight): as built by Tunix, the compiled step outputs 64.3 MiB with 0 MiB
  aliased (a fresh copy of the frozen weight every step); with the module donated, 64.3 MiB
  aliased. On the chip (P4b, Gemma 4 E2B, 2,048 tokens) the same difference is 18.66 GB of
  temporaries vs 3.25 GiB.
- **Fix (branch commit fcafb7aa, PR ready):** for LoRA models `PeftTrainer` jits train and eval
  steps over split (frozen base, rest) states; the frozen base is an input only, the rest, the
  optimizer and the accumulator are donated and written back. Non-LoRA models keep `nnx.jit`.
  Donating the whole module was not chosen: it aliases the memory but replaces the arrays, which
  breaks a colocated rollout sharing them. Test:
  `tests/sft/peft_trainer_test.py::test_lora_training_keeps_frozen_base_arrays` (base arrays are
  the same live objects after training; the `nnx.jit` path replaces every one; LoRA weights match
  between the two paths). The whole file passes on CPU (91 tests). Replaces rl/split_step.py.
  Possibly also a flax issue: `nnx.jit` could skip outputting variables the function did not
  change.

## U8. Tunix: vanilla_v2 (paged attention) fails every Gemma 4 step on TPU v5e

- **Project:** google/tunix main @ 9fab907, tokamax 0.0.18.dev20261116, pydantic 2.14.4, TPU v5e-1
- **Repro:** `results/probe/p6_vanilla_v2_alone.py 0.9 12544` (run `p6_vanilla_v2_try1_tokamax_dtype`);
  kernel-level: `repros/tokamax_rpa_out_dtype_cache_miss.py` (U9).
- **Observed:** the first engine step raises `PydanticSerializationError: Unable to serialize
  unknown type: <class 'ml_dtypes.bfloat16'>` from gemma4 `paged_block` ->
  `tunix/models/paged_attention.py:293` -> `tokamax.ops.ragged_paged_attention`. Tunix passes
  `out_dtype=out_dtype or queries.dtype`, a numpy dtype; Tokamax has no autotuned entry for
  "TPU v5 lite" at these shapes, and its cache-miss path logs the key with
  `_get_arg_spec_adapter(op).dump_json`, where `out_dtype` is typed `Any` (U9).
- **Expected:** the native engine runs on a chip with no autotuning entry; a cache miss only logs.
- **Fix (branch commit 854211ad, PR ready):** on TPU, pass `out_dtype=None` when it equals the query
  dtype (Tokamax's default is the query dtype). Test:
  `tests/models/paged_attention_test.py::PagedAttentionTpuDispatchTest` (CPU, mocks the Tokamax
  op; 3 tests: all pass on the patched module, the two same-dtype tests fail on 9fab907).
- **After the fix:** P6 runs past the first step and logs the expected "Autotuning cache miss"
  warnings instead.

## U9. Tokamax: an autotuning cache miss raises when `out_dtype` is a numpy dtype

- **Project:** openxla/tokamax 0.0.18.dev20261116 (`tokamax/_src/ops/op.py:602`,
  `batched_rpa/base.py:71` `out_dtype: Any = None`)
- **Repro:** `repros/tokamax_rpa_out_dtype_cache_miss.py` on any TPU without a cached entry for
  the shape; root cause on CPU: `pydantic.TypeAdapter(Any).dump_json(np.dtype("float32"))` raises
  the same error (float32 too, not only bfloat16).
- **Expected:** a cache miss only logs a warning.
- **Proposed fix:** issue + PR: annotate `out_dtype` as `jax.typing.DTypeLike | None` in the
  batched RPA op signatures (Tokamax's adapter already maps DTypeLike to a serializable type), or
  catch serialization errors in the cache-miss log line.

## U10. Tunix: a LoRA actor always gets a second model copy with vanilla_v2

- **Project:** google/tunix main @ 9fab907
- **Observed:** `RLCluster._get_weight_placement` (tunix/rl/rl_cluster.py:337-343) returns
  `WeightPlacement.SEPARATE` for any LoRA actor with `rollout_engine="vanilla_v2"`, so the rollout
  loads its own full copy of the model (`_load_model` reshards onto the ('dp', 'tp') rollout mesh).
  The reason is sound for SWAPPED (swapping donates the frozen base the reference shares), but on
  one device the actor's weights already have the rollout's shardings, and the second copy of
  Gemma 4 E2B (8.7 GB) does not fit a 16 GB v5e chip next to a KV pool.
- **Expected:** when the shardings already match, the rollout runs the actor's own arrays (LoRA in
  the forward pass; the model runner already accepts LoRA-only updates, model_runner.py:510-521).
- **Fix (branch commit f1bff0dd):** SHARED when every actor param's sharding is equivalent to the
  sharding the vanilla_v2 rollout mesh would give it; otherwise SEPARATE as before. Training then
  frees only the KV cache, and `sync_weights` sends LoRA params. Needs U6's fix so the train step
  keeps the frozen arrays. Test: `tests/rl/rl_cluster_test.py::
  test_colocated_vanilla_v2_lora_on_one_device_shares_weights` (placement SHARED, rollout leaves are
  the actor's arrays, release frees no weights, reference intact); the rest of the file still
  passes on CPU (2 failures there are absl flag parsing under pytest, unrelated).
- **Fix, part 2 (same commit, added after `e1a_v2_8x8_e`):** with shared weights the learners skip
  `sync_weights` (`should_sync_weights` is False when actor and rollout share state), so nothing
  told the engine its weights changed and its prefix cache kept KV computed under the previous
  policy after every optimizer step. `RLEngine.update_actor` now calls the rollout's
  `reinitialize_cache` (prefix cache cleared, requests in flight re-prefill) whenever the trainer's
  `train_steps` advanced and the placement is SHARED. Tests: the placement test above also checks a
  reset after an update that steps the optimizer and none after one that does not;
  `tests/experimental/rollout/vanilla_rollout_test.py::
  test_shared_model_updated_by_its_owner_needs_cache_reset` updates the caller's module with
  `nnx.update` (as the trainer does) and shows the rollout sees the new weights, generates from
  stale prefix KV without the reset, and from the new weights after it (25 passed in that file;
  rl_cluster_test 53 passed with the same 2 unrelated failures).
- **Status:** PR ready. Verified on the chip (run `e1a_v2_small_b`, 18:15-18:47 UTC): a full GRPO
  step with LoRA and vanilla_v2 on one v5e-1, one model copy (HBM 8.71 GiB before the engine, 13.80
  after it with a 5 GiB KV pool, peak 14.08 GiB through `update_actor`), exit 0.

## U11. Tunix: vanilla_v2 recompiles every step shape in every run (KV page count varies)

- **Project:** google/tunix main @ 9fab907
- **Observed:** `utils.resolve_max_device_size_gib` (tunix/experimental/generate/utils.py:70-133)
  budgets the KV cache as `int(bytes_limit * hbm_utilization) - bytes_in_use`. `bytes_in_use` at
  engine start differs by a few hundred MB between runs, so the number of KV pages differs too:
  19,561, 19,237, 19,884 and 20,084 pages in four runs here with the same config. The page count is
  a dimension of the donated cache in every jitted `_model_step_fn` and `_decode_loop_fn`, so every
  persistent compilation cache key changes and nothing is reused across runs. On a v5e-1 with
  Gemma 4 E2B each step shape (one per power-of-2 token bucket, plus the decode loop) takes about
  90 s to compile, so every run pays several minutes of compiles at each new batch shape.
- **Expected:** a way to pin the KV size, like vLLM's `kv_cache_memory_bytes`, so a repeated run
  hits the cache.
- **Fix (branch commit 28b32e10):** `RolloutConfig.rollout_vanilla_v2_device_size_gib` (default
  0.0, off); when positive it is the per-device KV size and the utilization budget is skipped. The
  dist_rl constructor goldens gain the field. Test:
  `tests/experimental/generate/utils_test.py::
  test_to_cache_config_fixed_device_size_skips_hbm_utilization` (fails before the change, the
  file's 78 tests pass after it, CPU).
- **Minimal repro:** start two `VanillaRollout`s with the same config in two processes with
  `JAX_COMPILATION_CACHE_DIR` set; the second recompiles every step (new `jit__model_step_fn-*`
  cache files, and the `kv_cache` shape in the Tokamax autotuning log lines differs).
- **Status:** PR ready. Chip check: the next run with the same config (`e1a_v2_8x8_b`) traced 9
  step shapes in its first 10 min and wrote one new cache file, against 13 compiles in the run
  before it.

## U12. Tunix: agentic RL cannot train on micro-batches smaller than one group

- **Project:** google/tunix main @ 9fab907
- **Observed:** `AgenticRLLearner._train_impl` slices each train micro-batch into micro-steps of
  `train_micro_batch_size * num_generations` sequences
  (tunix/rl/agentic/agentic_rl_learner.py:1253-1272), and `train_micro_batch_size` counts prompt
  groups, so one micro-step always holds at least a whole group. With Gemma 4 E2B, LoRA r16 and
  the Plane Strike recipe's groups of 8 games of up to 12,544 tokens, the train step needs
  31.07 GiB of HLO temporaries on a 16 GiB v5e (run `e1a_v2_8x8_c`), and no setting goes lower.
- **Expected:** micro-steps of a few sequences with gradient accumulation, giving the same update
  as the whole group.
- **Fix (branch commit a726061a):** `RLTrainingConfig.train_micro_batch_splits` (default 1) splits
  every micro-batch into that many equal slices of sequences and multiplies
  `gradient_accumulation_steps` by the same factor. It is exact: `grpo_loss_fn` returns the loss as
  an unreduced sum plus a denominator, `PeftTrainer` accumulates the gradients of the sums and
  divides by the summed denominators (`GradientAccumulator`), and every `loss_agg_mode`'s
  denominator is a sum over sequences or tokens (valid tokens, non-empty sequences, rows), so the
  slices' denominators add up to the group's. Computing the normalizer before splitting is not
  needed, and would be wrong when sampler-agreement filtering masks sequences inside the loss.
  The learner's own micro-step count (which decides when a mini-batch is complete and weights
  sync) counts one per slice, not one per `update_actor` call; the first chip run without that
  trained all 64 slices and then waited for a sync that never came (`e1a_v2_8x8_d`).
  The slicing moves into `split_train_example()`; `RLLearner` (non-agentic) and sub-batch
  checkpointing raise if splits > 1.
- **Test:** `tests/rl/agentic/micro_batch_splits_test.py` (CPU, 34 tests): one SGD step on a group
  of 8 sequences of mixed lengths with off-policy old logps, as one micro-step and as 2, 4 and 8
  accumulated slices, for `grpo` and `gspo-token` and all five `loss_agg_mode`s; parameter updates
  allclose (rtol 1e-5). A negative control shows that a mean of per-slice normalized gradients
  differs from the group gradient, and config tests check the accumulation factor and the
  validation.
  `agentic_grpo_learner_test.py::test_micro_batch_training` gains two end-to-end cases with splits
  2 and 4 that sync once like the baseline (they hang without the counter fix). Regression: the
  agentic learner, agentic GRPO learner and RL learner tests pass; rl_cluster_test has the same 2
  failures with and without the patch.
- **Status:** CPU test passes; chip check (the recipe's 8x8 step with `--train_micro_batch_splits 8`)
  running.

## Not bugs (kept as notes)

- **Tunix removed `exact_token_continuity`** (866ae419, 2026-11-09): intentional. Tunix PR #3254
  removed the legacy re-tokenize path and kept only token-in-token-out, which is what `True`
  selected; old configs that pass the key get a `TypeError`. Handled by dropping the key (journal,
  round 3).
- **`kernels` 0.19.1 vs transformers 5.12.1 import error** (pinned stack only): not pulled in by
  the vllm-tpu 0.34.0 install; dropped.

## Candidates (not confirmed as upstream bugs yet)

- **Tunix PEFT eval step is not micro-batched:** in RL, `update_actor` runs the actor trainer's eval
  loss over each eval example as one batch (a whole group of `num_generations` games), while
  training honors `train_micro_batch_size`. With 8 games of up to 12,544 tokens on a v5e-1 the
  eval step needs 16.98 GiB of temporaries and fails (run `e1a_v2_8x8_b`). To check whether the
  eval path is meant to micro-batch, and with the stock (nnx.jit) step as well as patch 0002.

- **vLLM init with `load_format=dummy` on host RAM:** the recipe's random-weight vLLM init was
  OOM-killed on a 47 GB host (run `e1b_lora_vllm_randinit_hostoom`); to check how much host RAM
  the dummy init takes and whether it is expected.

## U13. qwix / Tunix: a bf16 base model silently gets a bf16 LoRA adapter that does not train at RL learning rates

- **Project:** qwix 0.1.10 (`qwix/_src/providers/lora.py`, `_get_or_create_lora_params`: the LoRA
  dtype is the adapted param's dtype), used by Tunix main @ 9fab907 through
  `qwix.apply_lora_to_model`; `PeftTrainer` then builds AdamW over those params as they are.
- **Observed:** E3a (Gemma 4 E2B, bf16 base, LoRA r16, AdamW lr 3e-6, 11 steps): LoRA params and
  Adam moments are bfloat16. An Adam step is ~lr per element, while LoRA A's entries are ~1e-2,
  where bf16's spacing is ~6e-5, so A's updates round to zero: ||A10 - A5|| = 0.0016 against
  ||A|| = 78.0; B (initialized at 0) moves only while its entries stay tiny. Training metrics
  match: entropy flat at 0.31-0.32, grad_norm 0.007-0.018, and no learning (clipfrac 0.0 and a
  ratio of 1 are structural here, not symptoms: one update per step, old logp fused as
  stop_gradient of the current one), and no learning (win rate MA10 21.6%, step 0 alone 25%). Nothing warns.
  Repro: `tests/fp32_master_test.py` (CPU, toy model): 20 AdamW steps at lr 3e-6 change 0.2% of a
  bf16 adapter's A entries.
- **Expected:** LoRA params (and the optimizer state) in fp32 by default, or a `param_dtype`
  option on `LoraProvider`, or at least a warning when the adapter would be bf16; Tunix could keep
  fp32 master weights for bf16 LoRA params.
- **Workaround here (not an upstream change):** `rl/fp32_master.py` wraps the optimizer to keep an
  fp32 copy of the trained params and fp32 Adam moments in the optimizer state, and writes
  round_bf16(fp32 copy) back to the model, so the forward and the vanilla_v2 rollout that shares the
  actor's arrays keep their bf16 dtypes. Tested on CPU through Tunix's rl Trainer, including
  checkpoint save and restore (`tests/fp32_master_test.py`).
- **Status:** candidate issue (qwix: default LoRA params to fp32 or add `param_dtype`; Tunix: warn
  or keep fp32 masters). Not filed.

## U14. Tunix: host-resident params make a LoRA vanilla_v2 rollout take its own weight copy

- **Project:** Tunix main @ 9fab907, `tunix/rl/rl_cluster.py`, the weight placement decision
  (`same_rollout_dtype` over every `nnx.Param`, then `_has_vanilla_v2_rollout_shardings`).
- **Observed:** with the Gemma 4 per-layer-input table moved to pinned host memory (our patch
  0007: uint32 pairs, 4.38 GiB freed), the actor sat at 4.34 GiB of HBM, but the rollout engine
  then failed to allocate a 9 GiB KV pool ("Attempting to allocate 1.00G ... 709.10M free"). The
  one host-resident leaf fails both the dtype check (uint32, not the rollout's bf16) and the
  sharding check (memory kind pinned_host), so placement falls from SHARED to SEPARATE and the
  rollout builds its own copy of the weights. Nothing says so.
- **Expected:** params placed in host memory are read in place by actor and rollout alike and
  should not decide the placement (or the decision should be logged).
- **Fix here:** Tunix patch 0009 (`patches/tunix/0009-...`): `is_host_resident()`; such leaves are
  skipped by the dtype check and compared with the rollout sharding in their own memory kind.
  CPU test in `tests/models/gemma4/ple_host_test.py`; chip test at the step-10 window.
- **Status:** local patch; candidate PR together with 0007 (host-memory PLE table). Not filed.

## U15. Tunix / Tokamax: decode-only batches still launch the MIXED ragged paged attention kernel

- **Project:** Tunix main @ 9fab907 (`tunix/models/.../paged_attention.py:124`, `:299-304`;
  `experimental/generate/model_runner.py:808`) and Tokamax ragged paged attention
  (`wrapper.py:828-832`).
- **Observed (from the compiled HLO, archive/research-post/upstream-evidence/analysis/decode_overhead.md section 4):** every decode
  forward runs 70 RPA calls, 35 of them the MIXED case with no work (the batch is decode-only and
  Tunix knows it statically), each paying page-table prefetch, VMEM zeroing and the schedule DMA.
  Estimated 0.3-1.0 ms of a ~17 ms forward at 28-39 sequences.
- **Expected:** a `decode_only` switch in Tokamax, or Tunix calling only the DECODE case when the
  batch has no prefill.
- **Related:** the sliding-window block starts at a 512-token block boundary
  (`schedule.py:711`), loading 512-1,023 tokens for a 512 window (~1/3 extra sliding KV reads).
- **Status:** candidate; to be priced by the M3 kernel benchmark after E3a'. Not filed.

## Filing log (2026-12-05)

google/tunix#3601-#3605 opened from branches on bzantium/tunix, then put back to draft for review
on the fork (local /code-review twice, then the fork's Claude review workflow) and marked ready
after two fix rounds. The upstream versions differ from `patches/tunix/0001-0005` (which are what
the runs used): #3601 now wraps `nnx.jit` and donates only optimizer and accumulator; #3602 adds a
reader-writer guard, a policy_version bump and a full-state sharding check; #3603 keeps passing a
non-query `out_dtype`; #3604 raises on any LoRA leaf; #3605 checks the fixed size against the
utilization headroom.

Follow-ups to the gemini-code-assist review (2026-12-05), one small commit per branch, replies in
each inline thread:
- #3601 `ae59cc3`: `_frozen_base_variables` takes `nnx.Module`; the step wrappers are typed with
  `ParamSpec` (`Concatenate[nnx.Module, P]`, `Callable[P, _R]`). Two older comments were on the
  removed `_JittedStep` / `_jit_lora_steps` and were answered as outdated.
- #3602 `f406018`: the rollout lock's per-thread mode is a `threading.local` subclass starting at
  `None` (no `getattr`). Not changed, with a reply: the `isinstance(value, jax.Array)` fallback
  (unchecked leaves keep `SEPARATE`), and the `getattr` calls in `_eval_actor` (moved unchanged from
  main). The `reinitialize_cache` comment was already addressed in b7e90e0.
- #3603: no comments.
- #3604 `04c4e0f`: gate/up grouped by `keys[:-2]` (the MLP block), no `str()` on the suffix,
  paths typed as `tuple[str | int, ...]`.
- #3605 `bc6f796`: `resolve_max_device_size_gib` rejects bool and non-real values like
  `RolloutConfig`; tests add True, False, np.True_, "4". No call-site negative check: the function
  already raises on negative, inf and NaN and is tested.
