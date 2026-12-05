# Agentic RL on one TPU v5e chip: Google's Tunix + Gemma 4 Plane Strike recipe

Google's multi-turn GRPO recipe (Tunix, Gemma 4 E2B, Plane Strike), published on a TPU v6e-8,
moved to a single 16 GB TPU v5e chip on Colab. Four changes make it fit; 100 training steps take
about five minutes each, and on 128 held-out games the base model wins 28.1% and the step-100 LoRA
adapter 91.4%. The story is in [the blog post](https://bzantium.github.io/posts/agentic-rl-v5e/).
This is a record of one study (scripts, Tunix patches, raw logs), not a library.

## Results at a glance

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/heldout-dark.png"><img alt="Held-out win rate on 128 games: base model 28.1% [21.1, 36.5], step-100 adapter 91.4% [85.3, 95.1]; the intervals do not overlap." src="docs/figures/heldout.png"></picture>

Win rate on 32 held-out boards x 4 games (temperature 0.7), base model vs the step-100 adapter,
TPU v5e-1.

| what | value |
|---|---:|
| peak HBM over 100 training steps (of 15.75 GiB) | 14.43 GiB |
| training win rate, steps 0-9 -> 90-99 (64 games per step) | 23.0% -> **83.0%** |
| held-out win rate, base -> step-100 adapter (128 games) | 28.1% -> **91.4%** |
| warm step time, median (steps 6-99) | 306 s |

One training run (not repeated). Every number, with the file it came from, is in
[docs/results.md](docs/results.md) (`python3 analysis/post_numbers.py`), along with the setup, the
software versions and the dead ends the post narrates. [What's here](#whats-here) maps each part
of the post to its script and raw files.

## Reproduce

Needs a Colab TPU v5e-1 runtime (15.75 GiB HBM, 47 GB host RAM) and about 10 hours of it for the
100 steps, plus a Linux machine with the [GitHub CLI](https://cli.github.com/) or git for the setup.
These are the commands the runs used, gathered here; they were not rerun end to end from a fresh
clone in this form.

```bash
# 1. On your machine: Tunix main at 9fab907 with patches 0001-0008, as a tarball for the runtime.
#    The recorded runs used exactly these; 0009 is only needed with --ple_host 1 (PLE-on-host probes).
git clone https://github.com/bzantium/agentic-rl-v5e && cd agentic-rl-v5e
git clone https://github.com/google/tunix ../tunix-v5e
git -C ../tunix-v5e checkout -b v5e-fixes 9fab9073 && git -C ../tunix-v5e am "$PWD"/patches/tunix/000[1-8]-*.patch
mkdir -p .cache && git -C ../tunix-v5e archive --format=tar.gz -o "$PWD/.cache/tunix-v5e.tar.gz" v5e-fixes
# 2. Copy to the runtime: results/probe/p0_install_latest.sh, scripts/bootstrap_runtime.sh,
#    scripts/hostguard.sh, scripts/hostmon.sh and .cache/tunix-v5e.tar.gz into /content/rl/probe/,
#    rl/* and results/raw/e3ap_v2/switch_flags_step5.txt into /content/rl/v5e/
#    (scripts/colab_put.sh copies a file through the runtime proxy).
# 3. On the runtime: venv with the latest releases, patched Tunix, the recipe at 5d03937, the model.
bash /content/rl/probe/bootstrap_runtime.sh
# 4. The training run (E3a'): the flags of results/raw/e3ap_v2, from scripts/e3ap_resume_c.sh.
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=86400 bash /content/rl/v5e/run.sh /content/rl/runs/e3ap_v2 \
  --num_steps 100 --stop_rule 0 --eval_every 0 --save_every 5 --seed 42 \
  --fp32_master 1 --learning_rate 3e-5 --lr_end 3e-6 \
  --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 \
  $(cat /content/rl/v5e/switch_flags_step5.txt)   # KV pool, concurrency, prefill budget, padding cut
# 5. Back on your machine, with the run's logs in results/raw/<run>: numbers and figures.
python3 analysis/post_numbers.py --write   # rewrites the AUTO:post block of docs/results.md
uv run python analysis/post_figs.py
```

The held-out evaluation is the same command with `--eval_only 1` on step 0 (base) and on the step
100 checkpoint (`--resume 1`); see scripts/e5_then_queues_b.sh. Steps 0-4 of the recorded run used
the default padding (the `--train_completion_bucket 2048` cut in switch_flags_step5.txt started at
step 5).

## What's here

| post section | script | raw files |
|---|---|---|
| 256 GB in the recipe, 16 on my chip (memory figure) | results/probe/p1_param_budget.py, p2_load_actor.py, p4_lora_train_step.py, p4b_step_memory.py (run by p_run.sh) | results/probe/p0_env.txt, p1_param_budget.txt, p2_*.log, p4_r16_c1024.log, p4b_c*.log |
| LoRA fit the model, then vLLM had nowhere to go | (logs lost with the first runtime) | archive/research-post/journal.md "Round 2" |
| Taking turns, and a copy I never asked for | rl/train_v5e.py, rl/timeshare.py; results/probe/p_latest_batch.sh | results/raw/e1e_naive, results/raw/latest_probes |
| Three runtimes in an hour, then the host ran out | scripts/hostguard.sh, hostmon.sh | results/raw/e1e_naive_latest_try2_host_oom |
| Stop moving the weights | rl/split_step.py; patches/tunix/0001-0008 | results/raw/e3ap_v2 (engine ready, HBM peak) |
| Ten steps that went nowhere | rl/train_v5e.py (bf16 adapter); analysis/lora_delta.py | results/raw/e3a_v2, analysis/out/e3a_lora_delta_5_10.txt |
| 83% in training, 91% on games it never saw | rl/fp32_master.py; scripts/e3ap_resume_c.sh, e5_then_queues_b.sh; analysis/layouts.py | results/raw/e3ap_v2, e5_base, e5_final; analysis/out/layouts.txt |
| Ten hours, three restarts | scripts/e3ap_resume_c.sh | results/raw/e3ap_v2/events.jsonl |

Numbers: `analysis/post_numbers.py` -> docs/results.md. Figures: `analysis/post_figs.py` and
`analysis/cover.py --one` -> docs/figures/. The two run scripts are records of what ran on the
runtime; the probe and bench queues they start afterwards were removed in the trim
([archive/research-post/trim.md](archive/research-post/trim.md)). Working notes, the review records and runs the post does not cite
(kept for [docs/upstream.md](docs/upstream.md)) are in [archive/research-post/](archive/research-post/).

## Development

`uv sync --group dev && uv run pytest -q` runs the CPU check that `analysis/post_numbers.py`
reproduces docs/results.md from the committed files. The tests of `rl/` need the runtime's JAX and
Tunix stack (step 3) and are skipped without it.

## Known issues

See [docs/known_issues.md](docs/known_issues.md) and the upstream notes in
[docs/upstream.md](docs/upstream.md).

## Acknowledgments

Built on [Tunix](https://github.com/google/tunix), JAX and the recipe in
[windmaple/planestrike-gemma4-rl](https://github.com/windmaple/planestrike-gemma4-rl) (its
license: rl/LICENSE.recipe). The Tunix changes are in [patches/tunix](patches/tunix); 0001 to
0005 are filed upstream as google/tunix [#3601](https://github.com/google/tunix/pull/3601),
[#3602](https://github.com/google/tunix/pull/3602), [#3603](https://github.com/google/tunix/pull/3603),
[#3604](https://github.com/google/tunix/pull/3604) and [#3605](https://github.com/google/tunix/pull/3605)
(mapping in [docs/upstream.md](docs/upstream.md); the upstream versions have changed in review and
differ from the patches the runs used), and 0006 to 0009 are not filed.

## References

- [The blog post](https://bzantium.github.io/posts/agentic-rl-v5e/)
- [Multi-turn agentic RL with Tunix and Gemma 4 on Google TPUs](https://developers.googleblog.com/multi-turn-agentic-reinforcement-learning-with-tunix-and-gemma-4-on-google-tpus/)
- [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) (model weights, own license)

## License

MIT, see [LICENSE](LICENSE). Code adapted from the recipe
([windmaple/planestrike-gemma4-rl](https://github.com/windmaple/planestrike-gemma4-rl) @ 5d03937:
`rl/train_v5e.py`, and the board layouts in `analysis/layouts.py`) stays under Apache-2.0, see
[rl/LICENSE.recipe](rl/LICENSE.recipe); the patches in [patches/tunix](patches/tunix) follow
Tunix's Apache-2.0. Gemma 4 weights have their own terms.
