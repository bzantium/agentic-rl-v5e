# Brief

- **Topic:** Shrink Google's multi-turn agentic RL recipe (Tunix + Gemma 4 E2B + vLLM on a TPU
  v6e-8, Plane Strike win rate 9.4% -> ~95% in 100 GRPO steps) to one TPU v5e chip with 16 GB of
  HBM, and find out whether it still learns.
- **Environment:** Colab Pro TPU v5e-1 runtime (1 chip, 15.75 GiB HBM, 24 vCPU, 47 GB host RAM,
  23 GB /dev/shm, Python 3.12 venv); local WSL with RTX 3060 Ti for CPU-side tests; GitHub
  (bzantium).
- **Reader:** ML engineers who know GRPO and LoRA and have used JAX or vLLM, and who want to try
  agentic RL without an 8-chip TPU host. They have seen the Google post, not its code.
- **Promise:** The Plane Strike recipe runs on one 16 GB v5e chip after <N> changes, and here is
  what each one cost and bought; trained that way, Gemma 4 E2B goes from <x>% to <y>% win rate in
  <k> steps (<h> hours), against 9.4% -> ~95% in 100 steps on the v6e-8. <!-- FINAL -->
- **Main question:** What has to give to fit a full-weight, 8-chip agentic RL recipe on one
  16 GB chip, and is what is left still a recipe that learns?
- **Prior work:**
  - [Google Developers Blog, 2026-11-19](https://developers.googleblog.com/multi-turn-agentic-reinforcement-learning-with-tunix-and-gemma-4-on-google-tpus/):
    the recipe, v6e-8, 9.4% -> ~95% win rate in 100 steps, no time or memory figures.
  - [windmaple/planestrike-gemma4-rl@5d03937](https://github.com/windmaple/planestrike-gemma4-rl):
    the code and pinned versions; full fine-tune, fp32 actor, beta=0, 8x8 games per step, 11,776
    response tokens per game.
  - [Tunix GRPO demo](https://tunix.readthedocs.io/en/stable/_collections/examples/grpo_gemma.html):
    single-turn GSM8K GRPO with Gemma 3 1B and LoRA on a v6e-1 (32 GB), vanilla rollout engine.
  - No report of agentic (multi-turn) RL on a 16 GB v5e chip found.
- **What this post adds:** the first account of the recipe on one 16 GB chip: the memory budget
  wall by wall (with the HBM each change frees), the step time on that chip, and the learning
  curve against the published one.
- **Probe results:** (results/probe/)
  - P0 `p0_env.txt`, `p0_freeze.txt`: TPU v5 lite, 16,909,336,064 B (15.75 GiB) HBM, 24 vCPU,
    47 GB RAM, 23 GB /dev/shm, Python 3.13 system image; the recipe's exact versions install in a
    3.12 venv in about 2 min. Cold disk reads 15-30 MB/s (first checkpoint load 320 s; 19 s from
    /dev/shm).
  - P1 `p1_param_budget.txt`: E2B text weights are 4.65B params, 8.66 GiB in bf16; the per-layer
    embedding table (PLE) alone is 4.38 GiB. The recipe's fp32 actor is 17.31 GiB, 51.9 GiB with
    Adam.
  - P2 `p2_fp32.log`, `p2_bf16.log`: the recipe's fp32 actor runs out of HBM while loading (peak
    15.69 of 15.75 GiB); a bf16 actor loads at 8.66 GiB.
  - P3 `p3_*.log`: vLLM alone: weights 8.66 GiB, KV cache 321,344 tokens in the 5.5 GiB left at
    `gpu_memory_utilization=0.9`; <throughput>. So actor + vLLM in bf16 need 17.3 GiB before any
    KV cache or activation: the central wall.
  - P4 `p4_*.log`: one LoRA (r=16, 23.8M params) GRPO train step on one 512+C token sequence:
    <peak HBM and seconds per C>.
  - Tunix's Gemma 4 vLLM mapping has no LoRA entries, so LoRA can't reach vLLM as an adapter; the
    agentic learner needs vLLM server mode (the vanilla engine would play games one call at a time).
- **Narrative style:** optimization journey, because the material is a baseline (the recipe as
  published, which does not load) and a sequence of changes, each forced by a wall and each with a
  measured cost in GiB or seconds; it ends with the learning curve, which is the payoff. No borrowed
  style unless a wall turns into a real investigation (then one section).
- **Hypotheses:**
  - H1: The recipe as published can't start on one v5e chip, and LoRA alone doesn't fix it: a bf16
    trainer and vLLM each hold the 8.66 GiB base. (false if LoRA + vLLM in bf16 reach a first
    training step)
  - H2: Moving the frozen PLE table (4.38 GiB) off the trainer's HBM, gathering per-layer inputs on
    the host, lets trainer and vLLM coexist with room for a useful KV cache. (false if the
    combination still OOMs at the recipe's sequence length with at least 8 concurrent games)
  - H3: Rollout dominates the step time on one chip, so a 100-step run takes more than one Colab
    session; time per step falls with concurrency until the KV cache runs out. (false if training
    takes more than half the step, or the run fits in one session)
  - H4: With LoRA and the fitted settings, training win rate rises at least as far as the recipe's
    curve did by the same step (0.45 by step 30 on the v6e-8), and held-out win rate ends well above
    the 9.4% baseline. (false if the win rate is flat after 30 steps)
- **Structure:**

  | part | section | job | words |
  |---|---|---|---:|
  | opening | hook, the recipe, one chip, TL;DR | the question and the answer in numbers | 350 |
  | baseline | The recipe asks for 52 GiB | budget table: what the v6e-8 run holds, P1/P2 | 350 |
  | wall 1 | A full fine-tune becomes LoRA | fp32 actor + Adam -> frozen bf16 + LoRA; what LoRA changes for vLLM sync (merge) | 450 |
  | wall 2 (core) | Two copies of the same 8.66 GiB | trainer and vLLM both hold the base; PLE off the chip; running HBM chart | 800 |
  | wall 3 | 12k-token games in what is left | KV cache, concurrency, activations, chunked log-probs | 500 |
  | wall 4 | Minutes per step | where a step's time goes; what concurrency bought; sessions and resume | 450 |
  | payoff | Does it still learn | win-rate curve vs the published one, held-out eval | 450 |
  | ending | lessons, what's left, try it yourself / code link | 2-3 bold lessons | 350 |

- **One post or a series:** one post.
- **Title candidates:**
  1. "Agentic RL on One 16 GB TPU Chip" (subtitle: Shrinking Google's Tunix + Gemma 4 Plane Strike
     recipe from a v6e-8 to a v5e-1) (recommended)
  2. "The Same Weights, Twice: Fitting Agentic RL on One TPU v5e"
  3. "Can One v5e Chip Still Teach Gemma 4 to Play?"
- **Cover idea:** relation: the recipe's memory stacked against one chip's 15.75 GiB line, shrinking
  wall by wall until it fits. Message line: "52 GiB of recipe, 15.75 GiB of chip". Three
  candidates: (a) stacked HBM bars per stage with the chip line, (b) one 8-chip grid collapsing to
  one chip with the parts that moved off (PLE, Adam, fp32) drawn outside, (c) the win-rate curve on
  one chip over the published curve, small budget bar inset.
- **Out of scope:** full fine-tuning on v5e (doesn't fit; no host-offload Adam); other games or
  models; turn-level credit assignment; Gemma 4 E4B; comparing against GPUs; tuning the recipe's
  reward or prompts; vLLM-TorchTPU.
- **Companion repo:** working name `agentic-rl-v5e` (local only until Gate A approves the name).
- **Published:** not yet; **Announced:** not yet

## Gate A

- **Approved:** pending
- **Compute cap:** pending
