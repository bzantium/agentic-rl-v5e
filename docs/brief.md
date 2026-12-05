# Brief

- **Topic:** Shrink Google's multi-turn agentic RL recipe (Tunix + Gemma 4 E2B + vLLM on a TPU
  v6e-8, Plane Strike win rate 9.4% -> ~95% in 100 GRPO steps) to one TPU v5e chip with 16 GB of
  HBM, and find out whether it still learns.
- **Environment:** Colab Pro TPU v5e-1 runtime (1 chip, 15.75 GiB HBM, 24 vCPU, 47 GB host RAM,
  23 GB /dev/shm, Python 3.12 venv); local WSL with RTX 3060 Ti for CPU-side tests; GitHub
  (bzantium).
- **Reader:** ML engineers who know GRPO and LoRA and have used JAX or vLLM, and who want to try
  agentic RL without an 8-chip TPU host. They have seen the Google post, not its code.
- **Promise:** (owner, 2026-12-05, no more runs) The agentic GRPO recipe Google ran on eight v6e
  chips runs end to end on one 16 GB v5e chip and learns: four changes make it fit (LoRA on a frozen
  bf16 base, the frozen base kept out of the train step's outputs, one weight copy shared by trainer
  and rollout engine, an fp32 optimizer for the adapter), 100 steps take about 5 min each, the
  training win rate goes 23.0% -> 83.0%, and on 128 held-out games the base model wins 28.1% and the
  step-100 adapter 91.4%. Engine work only where measured (KV page 16 -> 128 at equal load; later cut
  from the post, kept in docs/notes.md). The published curve is one context line. Anything without data
  (docs/inventory.md) is left out. (Was, 2026-12-04: plus a fix-by-fix engine speed-up and E3a-opt.)
- **Main question:** What has to give for an 8-chip agentic GRPO recipe to run end to end on one
  16 GB v5e chip, and does what is left still learn over 100 steps (held-out base vs adapter; the published curve as context)?
  ~~and how much faster can Tunix's own engine be made on that chip without changing the results?~~
  (struck 2026-12-05: no runs left for it)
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
  wall by wall (with the HBM each change frees), the step time on that chip, the 100-step learning
  curve, and a held-out test of the step-100 adapter against the base model.
  ~~a fix-by-fix account of where Tunix's vanilla_v2 decode time goes on a v5e and what each
  result-preserving fix buys~~ (struck 2026-12-05: O1 partial, O2 and O3 never ran)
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
  - P3 `p3_u0.9.log` (warm), `p3_u0.9_run1_cold_timeout.log` (cold): vLLM alone: weights 8.66 GiB,
    KV cache 321,344 tokens in the 5.5 GiB left at `gpu_memory_utilization=0.9`. Engine start
    584 s cold, 388 s with a warm XLA cache (almost all of it Python-side lowering of the warm-up
    shapes; `SKIP_JAX_PRECOMPILE` and `NUM_PRECOMPILE_WORKERS` exist). Decode, 246-token prompt
    and 2,048 new tokens per request: 122 tok/s at 1 request, 732 at 8, 1,088 at 16, 734 at 24
    (the recipe's `max_concurrency`), 890 at 32, 1,281 at 64 (each run twice, within 1.5%). Not
    monotonic (24 is likely padded to a 32 batch). 64 games of up to 12k tokens need more than the
    321k-token pool, so the best setting is a KV-budget question.
  - P4 `p4_r16_c1024.log`, P4b `p4b_c2048.log`, `p4b_c11776.log`: a LoRA (r=16, 23.8M params)
    GRPO step written the usual NNX way (`nnx.jit` + `nnx.value_and_grad` over the module) needs
    18.8 GB of XLA temporaries at any length from 2.5k to 12.3k tokens, and the forward alone
    17.5 GB: a weight-sized copy, not activations. Splitting the frozen base out of the traced
    state (gradient over the LoRA state only, base an input that is never an output) compiles to
    3.25 GiB of temporaries at 2.5k tokens and 4.77 GiB at 12.3k, and runs in 0.30 s and 1.99 s
    per sequence. Whether Tunix's own trainer path hits the copy is E1's first question.
  - Tunix's Gemma 4 vLLM mapping has no LoRA entries, so LoRA can't reach vLLM as an adapter; the
    agentic learner needs vLLM server mode (the vanilla engine would play games one call at a time).
- **Narrative style:** optimization journey, because the material is a baseline (the recipe as
  published, which does not load) and a sequence of changes, each forced by a wall and each with a
  measured cost in GiB or seconds; it ends with the learning curve, which is the payoff. No borrowed
  style unless a wall turns into a real investigation (then one section).
- **Hypotheses:**
  - H1: The recipe as published can't start on one v5e chip, and LoRA alone doesn't fix it: the
    trainer step (8.67 GiB of weights + 4.8 GiB of temporaries at 12k tokens, once the weight-sized
    copy is gone) and vLLM (8.66 GiB + KV cache) can't be resident together. (false if a LoRA actor
    and vLLM in bf16 reach a first optimizer step side by side)
  - H2: Time-sharing the chip makes it fit: one side's weights move to host RAM (47 GB) while the
    other runs, and back, for seconds per step against minutes of rollout. Tunix's own
    `offload_to_cpu=True` is tried first; it moves the rollout model around every generate call,
    which the agentic learner makes once per turn per game, so a per-phase scheme is expected to
    be needed. Moving the frozen PLE table (4.38 GiB) off the trainer is the fallback. (false if
    the fitted configuration can't run 8 concurrent 12k-token games, or the moves, the anchor
    snapshot copy included, cost more than 10% of a step)
  - H3: Rollout dominates the step time (about 5-8 of 7-10 minutes at the recipe's 8x8 games),
    and the concurrency that fits the KV pool is worth more than any training-side change: P3
    gives 734 tok/s at the recipe's 24 against 1,281 at 64. (false if training is more than half
    of the step, or the best setting that fits gains less than 20% over 24)
  - H4a: The shrunk recipe learns: the smoothed training win rate (5-step mean) gains at least
    0.10 between steps 0-4 and 16-20 (per-step SD is about 0.06 at 64 games and p near 0.4).
    (false if it gains less)
  - H4b (context, not pass/fail; owner 2026-12-04 14:20 UTC): the smoothed training win rate at
    steps 30, 45 and 100 next to the published curve (about 0.45 at 30, 0.6 at 45, 0.95 at 100,
    read from sample_train_curves.png), the gap reported as measured with its main causes (LoRA r16
    on a frozen bf16 base against a full fp32 fine-tune, the LoRA learning rate and schedule, and
    the single chip's 15.75 GiB of HBM that forces both). No runs are added to close it. (Was: within
    0.10 of the published curve at each of those steps, else false.)
  - H4c: On 128 held-out games (32 boards x 4, the recipe's eval seeds), the final LoRA beats the
    base model on the same boards, with non-overlapping 95% intervals.
  - H5 (dropped 2026-12-04: E3b removed by the user, the main run uses one shared weight copy with
    Tunix's engine, so there is no trainer <-> vLLM switch to measure). Was: the trainer <-> vLLM
    switch is the largest overhead the one-chip setup adds and most of it can be removed.
  - H6 (not tested: no runs, owner 2026-12-05): Result-preserving engine fixes (KV page size, max_num_seqs = concurrency, PLE on host with a
    bigger KV pool and higher concurrency, shorter per-turn admission latency, no empty MIXED RPA
    kernels, host-side items) cut the warm step time by at least 15% against E3a' (about 310 s to
    at most 265 s), while E3a-opt's first 10 steps track E3a' steps 0-9 within noise: 10-step mean
    win rate within 0.06 (about 2 SE of a difference of two 10-step means at 64 games, per-step SD
    about 0.06) and mean loss, entropy and invalid strikes per game in the same range. X = 15%
    comes from analysis/decode_overhead.md: fixes 1-3 save about 2.6-6.2 of 17.3 ms per forward
    (15-36% of decode, rollout about 88% of a step), plus 3-4% of rollout from the turn latency;
    15% is the low end. (false if the cut is under 15% or a tracking bound fails)
- **Structure:** (the post as of 2026-12-05; the 2026-12-04 plan with a "Making the Tunix engine
  fast" core section is gone)

  | section | job |
  |---|---|
  | opening + TL;DR | the recipe on v6e-8, the question, the answer in numbers |
  | A game, a recipe and 52 GiB | the game, GRPO's two phases, the recipe's fp32 budget against 15.75 GiB; memory figure |
  | LoRA, and a copy of the model nobody asked for | frozen bf16 base + LoRA; nnx.jit copies the base; the split step |
  | One set of weights for training and for playing | trainer and vanilla_v2 share one copy (patch 0003); 14.07 and 14.43 GiB |
  | The adapter that did not move | bf16 A rounds its updates away; fp32 master; lr 3e-5 |
  | From 23% to 83% in 100 steps | training curve, held-out test (E5) |
  | Five minutes a step | warm step time, total hours |
  | Look for the copy, share the weights, keep the optimizer in fp32 | three lessons, repo link |
  | Further reading | links |

- **One post or a series:** one post.
- **Title candidates:** (Gate A: 1 chosen; voice "I")
  1. "Poor Man's Agentic RL: Gemma 4 on One 16 GB TPU Chip" (chosen 2026-12-04; was "Agentic RL on One 16 GB TPU Chip") (subtitle: Shrinking Google's Tunix + Gemma 4 Plane Strike
     recipe from a v6e-8 to a v5e-1) (recommended)
  2. "The Same Weights, Twice: Fitting Agentic RL on One TPU v5e"
  3. "Can One v5e Chip Still Teach Gemma 4 to Play?"
- **Cover idea:** (superseded by the cover decision below: H2, cardboard TPU and paper plane) (owner, 2026-12-05: match the title, no numbers) the recipe's TPU host as eight faint chips, one chip doing the work with the Plane Strike board on its die; names v6e-8 and v5e-1 set large; message "same game, same reward, and it still learns".
- **Out of scope:** any other chip: the post stays on one v5e-1 (a 32 GB v6e-1 was considered
  and rejected; at most one line says why); full fine-tuning on v5e (doesn't fit; no host-offload Adam); other games or
  models; turn-level credit assignment; Gemma 4 E4B; comparing against GPUs; tuning the recipe's
  reward or prompts; vLLM-TorchTPU.
- **Companion repo:** `agentic-rl-v5e` (approved at Gate A; private on GitHub as bzantium/agentic-rl-v5e).
- **Draft structure (2026-12-05):** opening + TL;DR; A game, a recipe and 52 GiB; LoRA, and a copy
  of the model nobody asked for; One set of weights for training and for playing; The adapter that
  did not move; From 23% to 83% in 100 steps (curve + E5); Five minutes a step; How it was measured;
  What carries over. Style: optimization journey (walls) ending in the payoff. About 2,100 words.
- **Structure update (2026-12-05, story rewrite, owner direction):** the post is rebuilt as a
  first-person story of getting the recipe onto one chip, each wall in the order it was hit and its
  fix told inside it. Feelings only as short plain sentences on facts from the journal; nothing
  invented. Spine: optimization journey told as a struggle, one investigation section (the vanishing
  runtimes and the host RAM). About 2,500 words.

  | section | job |
  |---|---|
  | opening (hook) + TL;DR | "The recipe had 256 GB of TPU memory. I had 16, and the model wouldn't even load."; Google's recipe on a v6e-8; the motive (owner): wanted to reproduce it, a v6e-8 was too expensive, Colab Pro lists v6e but none was ever available, so one v5e; the post follows the walls in order |
  | 256 GB in the recipe, 16 on my chip | the game (thinking mode, one strike tool call per turn), GRPO's two phases, 52 GiB vs 15.75, the fp32 load fails at 15.69 GiB; memory figure as the map; one "how it was measured" line |
  | LoRA fit the model, then vLLM had nowhere to go | bf16 base + LoRA r16; vLLM's own copy stops with 22 MB left; Tunix's offload flag skips vLLM |
  | Taking turns, and a copy I never asked for | the 6.3 s switch works, then the train step wants about 18 GB of temporaries; temporaries that don't grow with length are a copy; nnx.jit returns the base; donation fixes it |
  | Three runtimes in an hour, then the host ran out | runtimes vanish (three between 12:35 and 13:44 UTC, 23 requests over 1 h 50 min for the next); the idle guess fails; a host-RAM guard catches the first switch at 142 MiB free; probably what took the third runtime |
  | Stop moving the weights | one shared copy between trainer and vanilla_v2; split step replaces donation; one game per micro-step (8-game group asked for 31 GB); Tokamax logging patch; 14.07 / 14.43 GiB; fixes filed as google/tunix#3601-#3605 |
  | Ten steps that went nowhere | the first real run flat at about 21%; checkpoints show A barely moved; bf16 rounding; fp32 master + lr 3e-5 (not tested apart); step-20 check passed |
  | 83% in training, 91% on games it never saw | curve; honest comparison with Google's run (about 95% after 100 steps, full fp32 on v6e-8; starting points 9.4% text / about 21% chart vs 23%); ahead to step 45 (read off the published chart); held-out 91.4% vs 28.1%; for one chip and a small LoRA adapter a result to be happy with |
  | Ten hours, three restarts, and the last compute units | about five minutes a step; planned stops at 5 and 63, runtime lost at step 95 after about 24 h, resumed from 90; the Colab Pro compute units used up by the end |
  | One chip, most of the way | three compact lessons, then the close (owner, option 1): "The recipe said eight chips. I had one, a Colab Pro subscription and a few patches, and it got most of the way there. Not having the hardware a tutorial uses is a reason to try, not a reason to skip it."; repo link |
  | Further reading | links |

- **Announcement draft (LinkedIn, 2026-12-05, story rewrite; not posted):**

```
Hook option A:
The recipe had 256 GB of TPU memory. I had 16, and the model wouldn't even load.

Hook option B:
Google's tutorial needed eight TPU chips. I could get one, and the model wouldn't even load on it.

Post (with hook B):

Google's tutorial needed eight TPU chips. I could get one, and the model wouldn't even load on it.

In November, Google published a recipe that teaches Gemma 4 to play a small Battleship-like game with reinforcement learning. It ran on a TPU v6e-8.

I wanted to run it myself. Renting a v6e-8 was too expensive for a side project. Colab Pro lists v6e too, but I never got one. So I settled on what I could get: a single, older v5e chip.

Getting it to fit took one wall after another. The hardest one: training and playing the game each wanted their own copy of the model, and the chip only had room for one. So now they share it.

Then the run trained for ten steps and learned nothing. The updates were so small that the low-precision weights rounded almost all of them away.

After 100 steps it had learned. On games it never trained on, the trained model wins 91%, up from 28%. Google's full fine-tune on eight chips got further. For one chip and a small adapter, I'm happy with that. The fixes to Google's Tunix library are now PRs upstream.

The tutorial used eight chips. I had one, a Colab Pro subscription and a few patches, and it got most of the way there. Not having the hardware is a reason to try, not to skip it.

The whole story, wall by wall, with the code:
📝 https://bzantium.github.io/posts/agentic-rl-v5e/
💻 https://github.com/bzantium/agentic-rl-v5e

#TPU #JAX #ReinforcementLearning
```

- **Published:** not yet; **Announced:** not yet

## Gate A

- **Approved:** 2026-12-03, by the user via the coordinator:
  1. No unit cap: keep using `vr-dff3` as long as Colab allows; journal units at the assumed rate
     (at most 5/h); LoRA/optimizer checkpoints copied off the chip every 5 steps; if the runtime is
     lost, re-request a v5e-1 every 2 min and resume. Never stop or delete the runtime. E3 aims
     for the full 100 steps.
  2. Everything in bf16, no fp32 master copies anywhere; LoRA on a bf16 base is the accepted
     premise. E1 gets one more rung: a full-parameter bf16 update of the decoder layers with
     PLE and token embeddings frozen and a memory-light optimizer (Adafactor or bf16/8-bit Adam
     states), HBM breakdown either way. If it fits and learns comparably in a few steps, ask the
     user before switching the main run; otherwise one paragraph on why LoRA.
  3. (Superseded 2026-12-04 by the approved structure.) Body focus: making Tunix's vanilla_v2
     engine fast without changing results: the decode overhead broken down, each result-preserving
     fix measured on its own, and an E3a-opt run with step time before/after and an exactness check
     against E3a'. The trainer <-> vLLM switch is out (one shared weight copy, switch about 0 s);
     a short "why not vLLM" paragraph stays. (Was: trainer <-> vLLM switching time per step, cut
     change by change.)
  4. Title "Poor Man's Agentic RL: Gemma 4 on One 16 GB TPU Chip" (2026-12-04, replaces "Agentic RL on One 16 GB TPU Chip"); body voice "I".
  5. Repo name `agentic-rl-v5e` approved; private GitHub repo.
- **Compute cap:** Colab TPU v5e-1 only, no unit cap (as long as Colab allows); units journaled.

## Round 3 update (user decisions, 2026-12-03)

(Superseded in part 2026-12-04: E3b and the vLLM comparison are dropped; see the decision log.)

- Latest releases instead of the recipe's pinned versions (vllm-tpu 0.34.0, Tunix main @ 9fab907).
- Section 5 compares making Tunix's own engine fast (A: vanilla_v2, one shared copy, LoRA in the
  forward) with giving vLLM one weight copy (B: e2, f). If both complete full training steps, the
  main run is done with both (E3a, E3b: same config, seed, LoRA settings, data order), each with
  E5's held-out eval; the faster runs first; checkpoints every 5 steps. Win-rate curves and step
  times are reported side by side. Expected chip time is journaled before E3 starts.
- (2026-12-03, later) The legacy `vanilla` engine is out of the study: not in the post, not in the
  comparison table; its E1v logs stay in the repo as a superseded note. Only `vanilla_v2` (Tunix's
  current native engine: continuous batching, paged KV) and vLLM are compared. E3a = vanilla_v2,
  E3b = vLLM (with e2/f if they win). vanilla_v2 goes first in the queue: throughput and HBM at
  concurrency 24/64, then one shared copy with LoRA, then a full step.
- Where vanilla_v2 can't be used as is, fix it as small commits on a local Tunix branch pinned to
  main @ 9fab907 (`../tunix-v5e`, branch `v5e-fixes`), with an upstream entry, repro and test
  per fix, written to become a PR; nothing pushed or filed. Report if it needs more than about 3 h.

- **Decision log (2026-12-04):** bf16 LoRA does not train (E3a, kept as control); E3a' = fp32 LoRA
  master + fp32 Adam, LoRA lr 3e-5. Step-20 gate: MA(win, 10-19) >= MA(0-9) + 5 points; if not,
  restart from step 0 at LoRA lr 1e-4 (E3a-lr), E3a' as the lr control. E3b and the speed probes
  (M1, R1-R4) follow the run that continues.
  User decision (09:37 UTC): E3a' runs unchanged until its stop rule fires or step 100 (no change
  to --num_steps or the lr schedule mid-run: 3e-5 constant to step 39, cosine to 3e-6 by step
  100). E3b (vLLM) is a fixed 50-step run, same seed, config and lr schedule otherwise, compared
  against E3a' steps 0-49; it starts only on the user's go-ahead after the probe and bench results.
  Superseded (09:40 UTC): E3a' trains the full 100 steps regardless of the stop rule (the running
  process is not restarted; if the rule fires, resume from its checkpoint with --stop_rule 0, all
  else identical, scripts/e3ap_resume_c.sh). E3b is dropped (no vLLM training run). After step 100:
  E5 (step-100 adapter vs base, 128 held-out games), then the probe and bench queues.
  Direction (09:45 UTC): after E5, the main remaining work, and the post's second half in place of
  the vLLM comparison, is making Tunix's vanilla_v2 path fast: (1) probes M1, R1-R4 and benches M3,
  M2, M4, per-fix breakdown reported before any patch (gate); (2) result-preserving fixes in order
  of expected gain (KV page size, max_num_seqs = concurrency, PLE on host + bigger KV pool + higher
  concurrency, the ~0.6 s per-turn admission latency of the 1-step pipeline, skipping empty MIXED
  RPA kernels on decode-only steps, host-side items from M4), each a local Tunix patch with a CPU
  test and a docs/upstream.md PR-candidate entry; (3) E3a-opt, 10 steps from step 0 with the
  fixes, same seed and config, step time before/after and an exactness check against E3a'.
  Result-changing options (int8 rollout, a turn token cap, async rollout) only with the user's
  approval.
  Stop rule (11:47 UTC): fired at n=63 (MA10 70.6 % vs 69.5 % 15 steps earlier); resumed from
  ckpt 63 with --stop_rule 0 as decided. Proposal A approved (11:55 UTC): LoRA lr 1e-4 constant,
  branched from E3a''s ckpt 60 into a new run dir, 20 steps (60-79, same boards), all else as
  E3a'; order E3a' to 100 -> E5 -> A -> probes/benches; stop A early if entropy < ~0.15 or invalid
  strikes climb clearly. Post: one paragraph if A clearly beats 2 points per 10 steps, else a repo
  note. Not B (two updates per rollout), not num_generations 16.
  Proposal A dropped (owner, 13:35 UTC): MA(70-79) rose to 78.3 % while the lr was decaying,
  which weakens the update-size hypothesis; stability note in docs/notes.md, not the post. Order
  now E3a' to 100 -> E5 -> probes/benches.
  Framing (owner, 14:20 UTC): the goal is not to reach the published score. The core claim is that
  the recipe that ran on eight v6e chips runs on one v5e chip and learns (E5: base vs step-100
  adapter on 128 held-out games), plus the Tunix engine changes that make it fit and run fast. H4b
  becomes a context line: the gap to the published curve reported honestly with its main causes
  (LoRA r16 vs full fine-tune, lr, the chip's memory), no runs to chase it. The benches must cover
  what the claim needs: memory fit (HBM peak by component), step time, and generated tok/s on the
  v5e-1, next to the reference setup's numbers where public (the Google post and the recipe repo
  give the configuration, v6e-8, 8x8 games, 11,776 tokens per game, but no step time, throughput
  or memory figures, so those comparisons are by configuration only).

Cover decision (owner, 2026-12-05, final): H2, a cardboard TPU chip ("TPU" in marker, taped, a coin taped on as a heat sink, the Plane Strike board doodled on it) with an orange paper plane taking off from a hit along a dashed path, on a green cutting mat with a ruler edge (H2a: moved off squared paper because the 12/6 post's cover beside it is cream with orange; `analysis/cover.py --one`, docs/figures/cover.png). It replaces the v6e-8 to v5e-1 cover (now `--one-v5e`). The cover has no numbers and no message line, so the earlier memory-figure exception to the no-numbers rule no longer applies; the only word is the marker "TPU".
