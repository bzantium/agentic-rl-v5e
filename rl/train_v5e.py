"""Agentic GRPO on Plane Strike with Gemma 4 E2B (thinking mode), shrunk to one TPU v5e chip.

Derived from windmaple/planestrike-gemma4-rl@5d03937 train_planestrike.py (Apache-2.0, see
LICENSE.recipe). Changes from the recipe are flags below; with the defaults of the original
flags and --lora_rank 0 --actor_dtype fp32 --mesh 8 it is the recipe.
"""

import argparse
import json
import logging
import os
import sys
import time

arg_parser = argparse.ArgumentParser(description=__doc__)
arg_parser.add_argument("--run_dir", required=True)
arg_parser.add_argument("--ckpt_dir", default="",
                        help="Default: /dev/shm/planestrike/<run name>/ckpt "
                        "(a full fp32 actor+Adam checkpoint is ~60GB).")
arg_parser.add_argument("--num_steps", type=int, default=100)
arg_parser.add_argument("--batch_size", type=int, default=8, help="Boards per step.")
arg_parser.add_argument("--num_generations", type=int, default=8, help="Games per board.")
arg_parser.add_argument("--learning_rate", type=float, default=3e-6,
                        help="Peak lr, held until --lr_decay_start.")
arg_parser.add_argument("--lr_decay", default="cosine", choices=["cosine", "none"])
arg_parser.add_argument("--lr_decay_start", type=int, default=40, help="Training step.")
arg_parser.add_argument("--lr_end", type=float, default=3e-7)
arg_parser.add_argument("--lr_schedule", default="")
arg_parser.add_argument("--b1", type=float, default=0.9)
arg_parser.add_argument("--b2", type=float, default=0.95)
arg_parser.add_argument("--max_grad_norm", type=float, default=1.0)
arg_parser.add_argument("--beta", type=float, default=0.0)
arg_parser.add_argument("--epsilon", type=float, default=0.003)
arg_parser.add_argument("--epsilon_high", type=float, default=0.005)
arg_parser.add_argument("--loss_algo", default="gspo-token")
arg_parser.add_argument("--advantage_estimator", default="rloo")
arg_parser.add_argument("--temperature", type=float, default=0.7)
arg_parser.add_argument("--max_steps_per_game", type=int, default=23,
                        help="Must match env.MAX_STEPS (also stated in the system prompt).")
arg_parser.add_argument("--max_prompt_length", type=int, default=512,
                        help="The first prompt is 436 tokens; Tunix pads it to this length.")
arg_parser.add_argument("--max_response_length", type=int, default=11776,
                        help="Token budget for a whole game after the first prompt "
                        "(longest game seen: 12.2k; 0.4%% of early games are longer).")
arg_parser.add_argument("--max_tokens_per_turn", type=int, default=2048)
arg_parser.add_argument("--soft_tokens_per_turn", type=int, default=512,
                        help="Turns longer than this get a linear penalty up to "
                        "--turn_length_penalty at --max_tokens_per_turn (0 disables).")
arg_parser.add_argument("--turn_length_penalty", type=float, default=1.0)
arg_parser.add_argument("--episode_timeout", type=float, default=6 * 3600)
arg_parser.add_argument("--vllm_hbm_utilization", type=float, default=0.23)
arg_parser.add_argument("--max_concurrency", type=int, default=24)
arg_parser.add_argument("--vllm_max_num_seqs", type=int, default=64)
arg_parser.add_argument("--vllm_max_batched_tokens", type=int, default=8192)
arg_parser.add_argument("--train_micro_batch_size", type=int, default=1)
arg_parser.add_argument("--train_micro_batch_splits", type=int, default=1,
                        help="Tunix patch 0006: split each micro-batch (train_micro_batch_size groups of "
                             "num_generations games) into this many slices of games, one train step each, "
                             "with gradient accumulation scaled to match (exact full-group gradient).")
arg_parser.add_argument("--compute_logps_chunk_size", type=int, default=1024)
arg_parser.add_argument("--eval_every", type=int, default=10,
                        help="Steps between in-training evals; 0 turns them off (no eval set is passed, so "
                             "Tunix also skips its step-0 eval, whose loss pass over a whole group of "
                             "8 games does not fit HBM).")
arg_parser.add_argument("--num_eval_boards", type=int, default=8)
arg_parser.add_argument("--save_every", type=int, default=5)
arg_parser.add_argument("--max_to_keep", type=int, default=2,
                        help="Checkpoints kept in /dev/shm (~27 GB each).")
arg_parser.add_argument("--seed", type=int, default=42)
# --- one-chip changes (this repo) ---
arg_parser.add_argument("--mesh", type=int, default=1, help="fsdp size; the recipe used 8.")
arg_parser.add_argument("--actor_dtype", default="bf16", choices=["bf16", "fp32"])
arg_parser.add_argument("--lora_rank", type=int, default=16, help="0 = full fine-tune (the recipe).")
arg_parser.add_argument("--lora_alpha", type=float, default=32.0)
arg_parser.add_argument("--remat", default="decoder", choices=["decoder", "block", "none"],
                        help="Train-step rematerialization (the recipe: decoder). The KV pool is freed "
                        "during training, so a lighter setting may fit.")
arg_parser.add_argument("--remat_policy", default="",
                        help="jax.checkpoint_policies name for --remat decoder/block (default: the model's).")
arg_parser.add_argument("--train_completion_bucket", type=int, default=0,
                        help="> 0: cut each train micro-step's completion padding to its longest "
                        "sequence, rounded up to this many tokens (Tunix patch 0008; exact).")
arg_parser.add_argument("--xprof_at", default="",
                        help="STEP:DELAY_S:DUR_S: an xprof trace of DUR_S seconds, DELAY_S seconds after step "
                        "STEP starts (rollout comes first in a step), into run_dir/xprof.")
arg_parser.add_argument("--eval_only", type=int, default=0,
                        help="1: no training; play the held-out boards (--num_eval_boards x --num_generations "
                        "games, seed offset 10,000,000) once with the current adapter (the restored one with "
                        "--resume 1, or the zero-initialised LoRA = the base model), log them to games.jsonl "
                        "as split eval, and exit (E5). Same rollout path as the in-training eval.")
arg_parser.add_argument("--eval_expect_step", type=int, default=-1,
                        help="With --eval_only: exit with an error unless the restored global step is this "
                        "(0 for the base model in a fresh run_dir, 100 for E3a''s final adapter).")
arg_parser.add_argument("--host_timing", type=int, default=0,
                        help="> 0: log host time per vanilla_v2 engine step (rl/host_timing.py, M4) every "
                        "this many engine steps; wraps engine methods, no Tunix source edit.")
arg_parser.add_argument("--ple_host", type=int, default=0,
                        help="1: per-layer-input embedding table (4.38 GiB) in pinned host memory, rows "
                        "copied to the chip per token (Tunix patch 0007); frees that HBM for the KV pool.")
arg_parser.add_argument("--fp32_master", type=int, default=0,
                        help="1: keep an fp32 copy of the trained (LoRA) params and fp32 Adam state "
                        "in the optimizer (rl/fp32_master.py); the model stays bf16. Without it a "
                        "bf16 adapter's A matrices do not move at lr ~1e-6 (bf16 rounding).")
arg_parser.add_argument("--rollout_engine", default="vllm", choices=["vllm", "vanilla", "vanilla_v2"],
                        help="vanilla_v2: Tunix's native engine (continuous batching, paged KV); with the "
                             "v5e-fixes branch a LoRA actor on one chip shares its weights with it "
                             "(WeightPlacement.SHARED). vanilla: the legacy sampler (superseded).")
arg_parser.add_argument("--v2_device_size_gib", type=float, default=0.0,
                        help="vanilla_v2: fixed KV cache GiB (Tunix patch 0005); 0 sizes it from "
                             "--v2_hbm_utilization. A fixed size keeps the compiled shapes, and so the "
                             "persistent compilation cache, the same across runs.")
arg_parser.add_argument("--v2_hbm_utilization", type=float, default=0.9,
                        help="vanilla_v2: fraction of HBM for weights + KV pool, like vLLM's.")
arg_parser.add_argument("--v2_max_num_seqs", type=int, default=64)
arg_parser.add_argument("--v2_page_size", type=int, default=16,
                        help="Tokens per KV page (Tunix default 16); larger pages cut the attention "
                        "kernel's DMA count (analysis/decode_overhead.md fix 1).")
arg_parser.add_argument("--v2_host_size_gib", type=float, default=0.0,
                        help="vanilla_v2: host-RAM tier for KV pages evicted from the chip (prefix cache).")
arg_parser.add_argument("--v2_prefix_caching", type=int, default=1,
                        help="vanilla_v2: 1 lets turns of a game reuse the KV of its earlier turns.")
arg_parser.add_argument("--v2_max_batched_tokens", type=int, default=2048)
arg_parser.add_argument("--v2_num_scheduler_steps", type=int, default=1,
                        help="vanilla_v2: decode forward passes per engine step (fewer host round trips).")
arg_parser.add_argument("--donate_model", type=int, default=0,
                        help="1: donate the model to Tunix's jitted train step, so the frozen base is "
                             "aliased instead of copied (P4b: nnx.jit over the module needs ~18 GB).")
arg_parser.add_argument("--split_step", type=int, default=0,
                        help="1: jit Tunix's train step over split (frozen, rest) states; the frozen base "
                             "is never rewritten, so a rollout engine can share its arrays (rl/split_step.py).")
arg_parser.add_argument("--free_shm", type=int, default=0,
                        help="1: once the actor and vLLM have loaded, keep the checkpoint only on disk "
                             "(/content/rl/hf) and free the /dev/shm copy (about 9.8 GB of host RAM).")
arg_parser.add_argument("--offload_to_cpu", action="store_true", help="Tunix ClusterConfig.offload_to_cpu.")
arg_parser.add_argument("--timeshare", default="none", choices=["none", "naive", "d2d", "fast"],
                        help="Trainer and vLLM take turns on the chip (rl/timeshare.py).")
arg_parser.add_argument("--vllm_random_init", type=int, default=0,
                        help="1 = the recipe's dummy-weight init; on this host (47 GB RAM) it was OOM-killed.")
arg_parser.add_argument("--resume", type=int, default=0,
                        help="1: continue from the latest checkpoint in --ckpt_dir (LoRA + optimizer). "
                        "The global step comes from the checkpoint's metadata, or, for a checkpoint "
                        "saved without it, from its step number (one optimizer update per global "
                        "step here). Tunix then skips that many board-seed batches.")
arg_parser.add_argument("--stop_rule", type=int, default=0,
                        help="1: the E3 stopping rule (docs/plan.md); --num_steps is the cap.")
arg_parser.add_argument("--stop_after_steps", type=int, default=0, help="Exit after this many global steps (probes).")
arg_parser.add_argument("--events", default="", help="JSONL of phase timings and HBM (default run_dir/events.jsonl).")
arg_parser.add_argument("--wandb_project", default="planestrike")  # wandb is not installed here: tensorboard only
args, _ = arg_parser.parse_known_args()

# XLA's latency-hiding scheduler overlaps layers in the train step and keeps
# many layers' MLP activations ([seq, 12288] each) alive at once; with it on, the
# train step does not fit in HBM. Must be set before JAX initializes the TPUs.
os.environ["LIBTPU_INIT_ARGS"] = (
    os.environ.get("LIBTPU_INIT_ARGS", "") + " --xla_tpu_enable_latency_hiding_scheduler=false"
).strip()

os.makedirs(args.run_dir, exist_ok=True)
RUN_NAME = os.path.basename(os.path.normpath(args.run_dir))
CKPT_DIR = args.ckpt_dir or os.path.join(args.run_dir, "ckpt")  # recipe: /dev/shm (full fp32 checkpoints)
TB_DIR = os.path.join(args.run_dir, "tensorboard")

logging.basicConfig(
    stream=sys.stdout, level=logging.INFO, force=True,
    format="%(asctime)s - %(levelname)s - [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
from absl import logging as absl_logging
absl_logging.use_python_logging()
absl_logging.set_verbosity(absl_logging.INFO)

from flax import nnx
import huggingface_hub
import jax
from jax import numpy as jnp
import numpy as np
import optax
from orbax import checkpoint as ocp
from tensorboardX import SummaryWriter
import transformers
from tunix.models.gemma4 import model as model_lib
from tunix.models.gemma4 import params_safetensors as params_lib
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl.agentic.agentic_grpo_learner import GRPOConfig, GRPOLearner
from tunix.rl.rollout import base_rollout
from tunix.sft import metrics_logger
import agent as agent_lib
import env as env_lib
import strike_tool
import trajectory_utils

print("jax devices:", jax.devices())
import events as events_lib
events = events_lib.Events(args.events or os.path.join(args.run_dir, "events.jsonl"), vars(args))
events.log("start")
MODEL_VERSION = "google/gemma-4-E2B-it"
MESH_SHAPE = (args.mesh, 1)  # (fsdp, tp) for actor, reference and rollout; the recipe used (8, 1).
MESH_AXIS_NAMES = ("fsdp", "tp")
EVAL_SEED_OFFSET = 10_000_000  # Held-out eval boards.
TRAIN_SEED_OFFSET = 1_000_000 * (1 + args.seed)

# ====== Game logging (raw game length per game) ======
GAMES_PATH = os.path.join(args.run_dir, "games.jsonl")
game_counts = {"train": 0, "eval": 0}
if os.path.exists(GAMES_PATH):  # Resumed run: continue the game index.
  with open(GAMES_PATH) as f:
    for line in f:
      split = json.loads(line)["split"]
      game_counts[split] = game_counts.get(split, 0) + 1
games_writer = SummaryWriter(os.path.join(TB_DIR, "games"))

def log_game_to_tensorboard(record):
  split = record["split"]
  game_counts[split] = game_counts.get(split, 0) + 1
  games_writer.add_scalar(f"{split}/game_length", record["game_length"], game_counts[split])
  games_writer.add_scalar(f"{split}/hits", record["hits"], game_counts[split])
  games_writer.flush()

env_lib.GameLogger.path = GAMES_PATH
env_lib.GameLogger.listeners.append(log_game_to_tensorboard)

# ====== Data: generated on the fly ======
class BoardSeeds:
  """Re-iterable dataset yielding batches of board seeds."""

  def __init__(self, offset, batch_size, num_batches, split):
    self.offset, self.batch_size = offset, batch_size
    self.num_batches, self.split = num_batches, split

  def __iter__(self):
    for b in range(self.num_batches):
      start = self.offset + b * self.batch_size
      yield {
          "seed": list(range(start, start + self.batch_size)),
          "split": [self.split] * self.batch_size,
      }

train_dataset = BoardSeeds(TRAIN_SEED_OFFSET, args.batch_size, args.num_steps, "train")
eval_dataset = BoardSeeds(EVAL_SEED_OFFSET, args.num_eval_boards, 1, "eval")

args_max_response_length = args.max_response_length
MAX_STEPS_PER_GAME = args.max_steps_per_game
SOFT_TOKENS_PER_TURN = args.soft_tokens_per_turn
MAX_TOKENS_PER_TURN = args.max_tokens_per_turn
TURN_LENGTH_PENALTY = args.turn_length_penalty

class PlaneStrikeGRPOLearner(GRPOLearner):
  """Caps each turn's generation so one runaway thought cannot consume the
  whole game's token budget (which would clip every later turn)."""

  def _build_orchestrator(self):
    orchestrator = super()._build_orchestrator()
    orchestrator.engine_cls = trajectory_utils.StepInfoEngine  # Adds "game_record", turn spans, tool calls.
    return orchestrator

  def _model_call(self, chat_lists, env=None, max_generation_steps=None, **kwargs):
    if max_generation_steps is not None:
      max_generation_steps = min(max_generation_steps, args.max_tokens_per_turn)
    return super()._model_call(
        chat_lists, env, max_generation_steps=max_generation_steps, **kwargs)

  def _process_results(self, trajectories, mode=rl_engine_lib.Mode.TRAIN, expected_step=None):
    games = [item.traj.get("game_record") for item in trajectories]
    games = [g for g in games if g]
    if games:
      # A truncated game counts as the cap.
      lengths = [g["max_steps"] if g["truncated"] else g["game_length"] for g in games]
      self.rl_engine.buffer_metrics_async(
          {
              "game/length": (float(np.mean(lengths)), np.mean),
              "game/win_rate": (float(np.mean([g["won"] for g in games])), np.mean),
              "game/hits": (float(np.mean([g["hits"] for g in games])), np.mean),
              "game/repeats": (float(np.mean([g["repeats"] for g in games])), np.mean),
              "game/invalid": (float(np.mean([g["invalid"] for g in games])), np.mean),
          },
          mode=mode, step=expected_step)
    calls = [item.traj.get("tool_calls_per_turn") for item in trajectories]
    calls = [c for c in calls if c]
    if calls:
      # Tool calls made per game, and the share of turns whose final answer
      # made exactly one call (the only way to strike).
      self.rl_engine.buffer_metrics_async(
          {
              "game/tool_calls": (float(np.mean([sum(c) for c in calls])), np.mean),
              "game/tool_call_rate": (float(np.mean([n == 1 for c in calls for n in c])), np.mean),
          },
          mode=mode, step=expected_step)
    for item in trajectories:
      trajectory_utils.penalize_truncation(item.traj, MAX_STEPS_PER_GAME, env_lib.STEP_COST)
      if SOFT_TOKENS_PER_TURN > 0:
        trajectory_utils.penalize_long_turns(item.traj, SOFT_TOKENS_PER_TURN, MAX_TOKENS_PER_TURN,
                                             TURN_LENGTH_PENALTY)
      if trajectory_utils.clip_to_budget(item.traj, args_max_response_length):
        absl_logging.warning("Trimmed an over-budget trajectory (group %s) to %d tokens.",
                             item.traj.get("group_id"), args_max_response_length)
    return super()._process_results(trajectories, mode=mode, expected_step=expected_step)

# ====== Model ======
model_dir = huggingface_hub.snapshot_download(repo_id=MODEL_VERSION, max_workers=16)
mesh = jax.make_mesh(MESH_SHAPE, MESH_AXIS_NAMES,
                     axis_types=(jax.sharding.AxisType.Auto,) * len(MESH_SHAPE))
config = model_lib.ModelConfig.gemma4_e2b()
config.remat_config = {"decoder": model_lib.RematConfig.DECODER, "block": model_lib.RematConfig.BLOCK,
                       "none": model_lib.RematConfig.NONE}[args.remat]
if args.remat_policy:
  config.remat_policy = args.remat_policy
config.use_flash_attention = True
config.flash_attention_block_size = 256
config.use_sliding_window_kv_cache = False
config.dtype = jnp.bfloat16

# With beta == 0 the reference model is never used; skip it to save HBM.
reference = (params_lib.create_model_from_safe_tensors(model_dir, config, mesh, dtype=jnp.bfloat16)
             if args.beta > 0 else None)
# fp32 actor storage: bf16 would round lr~1e-6 Adam updates away.
actor = params_lib.create_model_from_safe_tensors(
    model_dir, config, mesh, dtype=jnp.float32 if args.actor_dtype == "fp32" else jnp.bfloat16)
events.log("actor_loaded")
if args.lora_rank > 0:
  import qwix
  _remat = actor.config.remat_config
  actor.config.remat_config = model_lib.RematConfig.NONE  # dummy forward for LoRA init
  with mesh:
    actor = qwix.apply_lora_to_model(
        actor, qwix.LoraProvider(
            module_path=".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)",
            rank=args.lora_rank, alpha=args.lora_alpha),
        rngs=nnx.Rngs(args.seed), **actor.get_model_input())
  actor.config.remat_config = _remat
  events.log("lora_applied")
if args.ple_host:
  from tunix.models.gemma4 import ple_host  # pylint: disable=g-import-not-at-top
  ple_host.move_per_layer_input_embedding_to_host(actor)
  events.log("ple_on_host", memory_kind=str(actor.embedder.per_layer_input_embedding.value.sharding.memory_kind))

tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_VERSION)
chat_parser = strike_tool.Gemma4ToolChatTemplateParser(
    tokenizer, [strike_tool.StrikeTool()], enable_thinking=True)

def make_learning_rate():
  # One optimizer update per board group, i.e. batch_size updates per training
  # step. Adam's update count is checkpointed, so a resume keeps its place.
  if not args.lr_schedule:
    if args.lr_decay == "none":
      # A schedule, not a float: the optimizer state then has the same structure
      # (a step count) as with the other schedules, so checkpoints stay resumable.
      return optax.constant_schedule(args.learning_rate)
    decay_start = args.lr_decay_start * args.batch_size
    return optax.join_schedules(
        [optax.constant_schedule(args.learning_rate),
         optax.cosine_decay_schedule(
             args.learning_rate, max(1, args.num_steps - args.lr_decay_start) * args.batch_size,
             alpha=args.lr_end / args.learning_rate)],
        [decay_start])
  points = [(int(s), float(v)) for s, v in (p.split(":") for p in args.lr_schedule.split(","))]
  assert points[0][0] == 0, "lr_schedule must start at step 0"
  return optax.piecewise_constant_schedule(
      points[0][1],
      {step * args.batch_size: lr / prev for (step, lr), (_, prev) in zip(points[1:], points)})

optimizer = optax.chain(
    optax.clip_by_global_norm(args.max_grad_norm),
    optax.adamw(learning_rate=make_learning_rate(), b1=args.b1, b2=args.b2, weight_decay=0.0),
)
if args.fp32_master:
  import fp32_master  # pylint: disable=g-import-not-at-top
  optimizer = fp32_master.with_fp32_master(optimizer)

rollout_config = base_rollout.RolloutConfig(
    max_prompt_length=args.max_prompt_length,
    max_tokens_to_generate=args.max_response_length,
    kv_cache_size=args.max_prompt_length + args.max_response_length + 256,
    temperature=args.temperature,
    top_p=1.0,
    top_k=0,
    return_logprobs=True,
    # Gemma 4's stop tokens: <eos>, <turn|>, and <|tool_response> (after a tool call).
    eos_tokens=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>"),
                tokenizer.convert_tokens_to_ids(strike_tool.TOOL_RESPONSE_START)],
    rollout_vllm_model_version=MODEL_VERSION,
    rollout_vllm_hbm_utilization=args.vllm_hbm_utilization,
    rollout_vllm_tpu_backend_type="jax",
    rollout_vllm_server_mode=True,
    rollout_vllm_async_scheduling=False,
    rollout_vllm_init_with_random_weights=bool(args.vllm_random_init),
    tensor_parallel_size=MESH_SHAPE[0] * MESH_SHAPE[1],
    data_parallel_size=1,
    rollout_vllm_max_num_seqs=args.vllm_max_num_seqs,
    rollout_vanilla_v2_server_mode=True,  # the agent loop's concurrent games share one batch
    rollout_vanilla_v2_hbm_utilization=args.v2_hbm_utilization,
    rollout_vanilla_v2_device_size_gib=args.v2_device_size_gib,
    rollout_vanilla_v2_kv_cache_page_size=args.v2_page_size,
    rollout_vanilla_v2_max_num_seqs=args.v2_max_num_seqs,
    rollout_vanilla_v2_enable_prefix_caching=bool(args.v2_prefix_caching),
    rollout_vanilla_v2_host_size_gib=args.v2_host_size_gib,
    rollout_vanilla_v2_max_num_batched_tokens=args.v2_max_batched_tokens,
    rollout_vanilla_v2_num_scheduler_steps=args.v2_num_scheduler_steps,
    rollout_vllm_max_num_batched_tokens=args.vllm_max_batched_tokens,
    rollout_vllm_kwargs={
        "kv_cache_metrics": True,
        "disable_log_stats": False,
        # Safe: update_params() resets the prefix cache after every weight sync.
        # Each turn re-sends the whole game so far; caching avoids re-prefilling it.
        "enable_prefix_caching": True,
        "dtype": "bfloat16",
        "hf_overrides": {
            "final_logit_softcapping": 30.0,
            "text_config": {"final_logit_softcapping": 30.0},
            "architectures": ["Gemma4ForCausalLM"],
        },
    },
    rollout_vllm_sampling_kwargs={"skip_special_tokens": False},
)

WANDB_ID_PATH = os.path.join(args.run_dir, "wandb_id.txt")
if not os.path.exists(WANDB_ID_PATH):
  with open(WANDB_ID_PATH, "w") as f:
    f.write(f"{RUN_NAME}-{int(time.time())}")
with open(WANDB_ID_PATH) as f:
  WANDB_ID = f.read().strip()
metrics_logging_options = metrics_logger.MetricsLoggerOptions(
    log_dir=TB_DIR, project_name=args.wandb_project, run_name=RUN_NAME, flush_every_n_steps=1,
    backend_kwargs={"wandb": {
        "id": WANDB_ID, "resume": "allow", "dir": args.run_dir, "config": vars(args),
    }})

cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh={
        rl_engine_lib.Role.ACTOR: mesh,
        rl_engine_lib.Role.REFERENCE: mesh,
        rl_engine_lib.Role.ROLLOUT: mesh,
    },
    rollout_engine=args.rollout_engine,
    offload_to_cpu=args.offload_to_cpu,
    training_config=rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optimizer,
        eval_every_n_steps=max(1, args.eval_every),
        max_steps=args.num_steps,
        mini_batch_size=args.batch_size,
        train_micro_batch_size=args.train_micro_batch_size,
        **({"train_micro_batch_splits": args.train_micro_batch_splits}
           if args.train_micro_batch_splits > 1 else {}),
        **({"train_completion_bucket": args.train_completion_bucket}
           if args.train_completion_bucket > 0 else {}),
        compute_logps_micro_batch_size=args.train_micro_batch_size,
        metrics_logging_options=metrics_logging_options,
        checkpoint_root_directory=CKPT_DIR,
        checkpointing_options=ocp.CheckpointManagerOptions(
            save_interval_steps=args.save_every, max_to_keep=args.max_to_keep),
        compute_logps_chunk_size=args.compute_logps_chunk_size,
    ),
    rollout_config=rollout_config,
)

def _known_kwargs(cls, **kw):
  """Drops options the installed Tunix no longer has, and logs them (API breaks, journal)."""
  import dataclasses as _dc
  names = {f.name for f in _dc.fields(cls)}
  dropped = sorted(k for k in kw if k not in names)
  if dropped:
    events.log("config_options_dropped", cls=cls.__name__, dropped=dropped)
  return {k: v for k, v in kw.items() if k in names}

grpo_config = GRPOConfig(**_known_kwargs(GRPOConfig,
    num_generations=args.num_generations,
    num_iterations=1,
    max_response_length=args.max_response_length,
    beta=args.beta,
    epsilon=args.epsilon,
    epsilon_high=args.epsilon_high,
    loss_algo=args.loss_algo,
    loss_agg_mode="sequence-mean-token-mean",
    kl_loss_mode="low_var_kl",
    advantage_estimator=args.advantage_estimator,
    sampler_is="token",
    sampler_is_threshold=2.0,
    system_prompt="",
    max_concurrency=args.max_concurrency,
    off_policy_steps=0,
    episode_timeout=args.episode_timeout,
    overlong_filter=False,
    exact_token_continuity=True,  # removed on Tunix main (9fab907); the recipe set it
))

if args.timeshare != "none":
  # The actor's frozen base waits in host RAM while vLLM loads and rolls out (rl/timeshare.py).
  import timeshare
  nnx.update(actor, timeshare._move(nnx.state(actor, timeshare.FROZEN), "pinned_host"))
  # VllmRollout.__init__ syncs the whole actor state into vLLM (load_checkpoint). With LoRA the
  # Gemma 4 mapping breaks on it: preprocess_src_state matches "attn.kv_einsum.w" as a substring,
  # so kv_einsum.w_lora_b (16, 2, 1, 256) is split like the kv weight -> ShapeMismatchError
  # "Cannot shrink dimension 1 for layers.0.attn.k_einsum.w: 2 -> 1". vLLM has already loaded the
  # same checkpoint and LoRA B starts at zero, so the initial sync is skipped.
  from tunix.generate import vllm_sampler as _vs
  _vs.VllmSampler.load_checkpoint = lambda self, w: events.log("vllm_initial_sync_skipped")
  events.log("actor_base_to_host")
if args.split_step:
  import split_step
  from tunix.sft import peft_trainer as _pt_split
  split_step.install(_pt_split, events)
if args.donate_model:
  # Tunix's PeftTrainer jits its train step with nnx.jit(train_step, donate_argnames=("optimizer",
  # "grad_accumulator")) (tunix/sft/peft_trainer.py:677 at 9fab907). nnx.jit returns every module
  # variable, so without donation the whole frozen base is written to fresh buffers each step.
  from tunix.sft import peft_trainer as _pt
  class _NnxDonatingModel:
    def __getattr__(self, name): return getattr(nnx, name)
    @staticmethod
    def jit(f, **kw):
      if kw.get("donate_argnames") == ("optimizer", "grad_accumulator"):
        kw["donate_argnames"] = ("model", "optimizer", "grad_accumulator")
      elif not kw:  # the eval step (peft_trainer.py:680), which copies the model the same way
        kw["donate_argnames"] = ("model",)
      return nnx.jit(f, **kw)
  _pt.nnx = _NnxDonatingModel()
  events.log("train_step_donates_model")
if args.rollout_engine == "vanilla_v2":
  import engine_stats
  engine_stats.install(events)  # kv_stats.jsonl: prefill/decode/prefix-hit tokens, preemptions, KV pages
  if args.host_timing:
    import host_timing
    host_timing.install(events, every=args.host_timing)
events.log("before_rl_engine")
rl_engine = rl_engine_lib.RLEngine(
    actor=actor, reference=reference, tokenizer=tokenizer, cluster_config=cluster_config)
events.log("rl_engine_ready")
import gc
gc.collect()
try:  # hand freed heap pages (e.g. from vLLM's parallel warm-up compiles) back to the OS
  import ctypes
  ctypes.CDLL("libc.so.6").malloc_trim(0)
except OSError:
  pass
events.log("after_gc")
if args.free_shm:
  import shutil, subprocess
  shm = os.environ.get("HF_HUB_CACHE", "/dev/shm/hf")
  if shm.startswith("/dev/shm") and not os.path.islink(shm):
    if not os.path.exists("/content/rl/hf/models--google--gemma-4-E2B-it"):
      subprocess.run(["cp", "-a", shm + "/.", "/content/rl/hf/"], check=True)
    shutil.rmtree(shm, ignore_errors=True)
    # vLLM re-reads the model's config by path at every generate call (generation config for
    # its sampling defaults; run e1e2_d2d_8x8 crashed there), so the path must keep resolving.
    os.symlink("/content/rl/hf", shm)
    events.log("shm_checkpoint_freed")
if args.timeshare != "none":
  timeshare.install(rl_engine, None, mode=args.timeshare, events=events,
                    games_per_step=args.batch_size * args.num_generations, mesh=mesh,
                    lora_alpha=args.lora_alpha)
events.instrument(rl_engine)


def metric_fn(prompts, completions, rewards, advantages, **kwargs):
  del prompts, completions, advantages, kwargs
  rewards = np.asarray(rewards)
  absl_logging.info("[group] reward mean=%.2f min=%.2f max=%.2f",
                    rewards.mean(), rewards.min(), rewards.max())
  return {"rewards/group_std": (float(rewards.std()), np.mean)}

learner = PlaneStrikeGRPOLearner(
    rl_engine=rl_engine,
    agent_class=agent_lib.PlaneStrikeAgent,
    agent_kwargs={},
    env_class=env_lib.PlaneStrikeEnv,
    env_kwargs={"max_steps": args.max_steps_per_game},
    algo_config=grpo_config,
    chat_parser=chat_parser,
    metric_fns=[metric_fn],
)
ckpt_step = rl_engine.actor_trainer.checkpoint_manager.latest_step()
if ckpt_step is not None and not args.resume:
  raise SystemExit(f"{CKPT_DIR} has a checkpoint (step {ckpt_step}); pass --resume 1 or use a new run_dir.")
if args.resume and ckpt_step is not None:
  train_steps = rl_engine.actor_trainer.train_steps
  if rl_engine.global_steps == 0 and train_steps > 0:
    # Saved without custom metadata (a final or forced save): one update per global step here.
    rl_engine.global_steps = train_steps
  events.step = rl_engine.global_steps
  events.log("resume", ckpt_step=int(ckpt_step), train_steps=int(train_steps),
             global_steps=int(rl_engine.global_steps))
if rl_engine.global_steps > 0 and args.rollout_engine == "vanilla_v2":
  pass  # shared weights: the rollout runs the restored actor arrays already
elif rl_engine.global_steps > 0:
  rl_engine.rollout.update_params(
      nnx.state(rl_engine.actor_trainer.model, nnx.Param), (nnx.Param,))
  absl_logging.info("Synced restored step-%d actor weights to vLLM.", rl_engine.global_steps)
absl_logging.info("Starting training from global step %d", rl_engine.global_steps)
t0 = time.time()
events.instrument_step_end(rl_engine, learner)  # shared weights: no sync_weights marks a step's end
if args.xprof_at:
  def _xprof(step, delay, dur):
    import threading  # pylint: disable=g-import-not-at-top
    def run():
      while events.step < step:
        time.sleep(1)
      time.sleep(delay)
      d = os.path.join(args.run_dir, "xprof")
      events.log("xprof_start", dir=d, dur_s=dur)
      try:
        # No Python tracer: the first trace (06:06) was 5M Python events (a Pallas lowering)
        # that crowded out the device planes.
        opts = jax.profiler.ProfileOptions()
        opts.python_tracer_level = 0
        opts.host_tracer_level = 1
        jax.profiler.start_trace(d, profiler_options=opts)
        time.sleep(dur)
        jax.profiler.stop_trace()
        events.log("xprof_stop")
      except Exception as e:  # pylint: disable=broad-except
        events.log("xprof_error", error=f"{type(e).__name__}: {e}"[:300])
    threading.Thread(target=run, daemon=True, name="xprof").start()
  _xprof(*[float(x) for x in args.xprof_at.split(":")])
events.install_train_metrics(rl_engine)  # loss, grad_norm, clipfrac, entropy, ||dA||, ||dB|| per update
if args.stop_after_steps:
  events.stop_after(rl_engine, args.stop_after_steps)
if args.stop_rule:
  events.install_stop_rule(rl_engine, GAMES_PATH, TRAIN_SEED_OFFSET, args.batch_size,
                           args.batch_size * args.num_generations)
if args.eval_only:
  import asyncio  # pylint: disable=g-import-not-at-top
  def _eval_only():
    # As the learner's in-training eval (agentic_rl_learner.py, "Evaluation Logic"), without the
    # train producer running beside it and without the loss pass over the eval groups.
    prompts = list(learner._create_micro_batch_iterator(iter(eval_dataset), 1))
    orchestrator = learner._build_orchestrator()
    async def run():
      n = 0
      async for batch in learner._orchestrator_producer(
          orchestrator, prompts, num_generations=learner._num_generations()):
        n += len(batch) if hasattr(batch, "__len__") else 1
      return n
    # The adapter actually in the model: global norms of every LoRA A and B leaf, and one B leaf's
    # sum (B = 0 for the base model, nonzero for a trained adapter).
    sq = {"a": 0.0, "b": 0.0}; first_b = None
    for path, leaf in jax.tree_util.tree_flatten_with_path(nnx.state(rl_engine.actor_trainer.model))[0]:
      name = jax.tree_util.keystr(path)
      for k in ("a", "b"):
        if f"lora_{k}" in name:
          x = np.asarray(jax.device_get(leaf), np.float32)
          sq[k] += float((x * x).sum())
          if k == "b" and first_b is None:
            first_b = (name, float(x.sum()))
    lora = {"lora_a_norm": sq["a"] ** 0.5, "lora_b_norm": sq["b"] ** 0.5,
            "first_lora_b": first_b[0] if first_b else None, "first_lora_b_sum": first_b[1] if first_b else None}
    step = int(rl_engine.global_steps)
    t = time.time()
    events.log("eval_only_start", boards=args.num_eval_boards, games_per_board=args.num_generations,
               resumed_step=step, eval_seed_offset=EVAL_SEED_OFFSET,
               train_seeds=[TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + args.num_steps * args.batch_size - 1],
               **lora)
    if args.eval_expect_step >= 0 and step != args.eval_expect_step:
      raise SystemExit(f"eval_only: restored step {step}, expected {args.eval_expect_step}")
    if step == 0 and lora["lora_b_norm"] != 0.0:
      raise SystemExit(f"eval_only: step 0 but ||B|| = {lora['lora_b_norm']} (not the base model)")
    if step > 0 and lora["lora_b_norm"] == 0.0:
      raise SystemExit("eval_only: a restored adapter with ||B|| = 0")
    if EVAL_SEED_OFFSET + args.num_eval_boards > TRAIN_SEED_OFFSET:
      raise SystemExit("eval_only: eval boards overlap the training seeds")
    n = asyncio.run_coroutine_threadsafe(run(), learner.loop).result()
    events.log("eval_only_end", batches=int(n), dur_s=round(time.time() - t, 1))
  try:
    _eval_only()
  except BaseException as e:  # keep the failure as data
    events.log("crash", error=f"{type(e).__name__}: {str(e)[:2000]}")
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
  sys.stdout.flush()
  os._exit(0)
try:
  learner.train(train_dataset, eval_dataset=eval_dataset if args.eval_every > 0 else None)
except BaseException as e:  # keep the failure as data
  events.log("crash", error=f"{type(e).__name__}: {str(e)[:2000]}")
  import traceback
  traceback.print_exc()
  sys.stdout.flush(); sys.stderr.flush()
  os._exit(1)  # the process hung after a crash with vLLM's engine threads alive (run e1e_naive)
absl_logging.info("Training finished in %.1f h", (time.time() - t0) / 3600)
games_writer.close()
sys.stdout.flush()
os._exit(0)  # pylint: disable=protected-access  # Don't wait on vLLM threads.