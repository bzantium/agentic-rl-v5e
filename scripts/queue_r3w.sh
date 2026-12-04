# Replaces the rest of queue r3u after its spd_v2_c32_b4096 run (r3u's bash killed by PID, its
# trainer left to finish). User decision (01:40): after c32_b4096 and c48_b4096, start E3a
# (vanilla_v2) at the fastest warm-step setting; PLE bench and vLLM e2 come after E3a.
R=/content/rl/runs
while pgrep -f 'train_v5e.py|p6_vanilla|queue_r3u' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8"
TC="LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4"
env $TC T=5400 bash /content/rl/v5e/run.sh $R/spd_v2_c48_b4096 --num_steps 2 --eval_every 0 --max_concurrency 48 --v2_max_batched_tokens 4096 $V2
# Fastest warm step (step 1, from step_end events) among the candidates.
PICK=$(/content/rl/venv_latest/bin/python - <<'PY'
import json, os
R = "/content/rl/runs"
cands = {  # run: flags
    "spd_v2_c32": "--max_concurrency 32 --v2_max_batched_tokens 2048",
    "spd_v2_c32_b4096": "--max_concurrency 32 --v2_max_batched_tokens 4096",
    "spd_v2_c48_b4096": "--max_concurrency 48 --v2_max_batched_tokens 4096",
    "spd_v2_c64_b4096": "--max_concurrency 64 --v2_max_batched_tokens 4096",
    "spd_v2_c64_host10": "--max_concurrency 64 --v2_max_batched_tokens 4096 --v2_host_size_gib 10",
}
best = None
for run, flags in cands.items():
  try:
    ends = [json.loads(l) for l in open(f"{R}/{run}/events.jsonl")]
    ends = [e for e in ends if e["event"] == "step_end"]
    t = ends[1]["global_step_time_s"]
  except Exception:
    continue
  print(f"# {run} step1 {t}", file=open(f"{R}/e3a_pick.log", "a"))
  if best is None or t < best[0]:
    best = (t, run, flags)
print(best[2])
print(f"# picked {best[1]} ({best[0]} s)", file=open(f"{R}/e3a_pick.log", "a"))
PY
)
echo "E3a flags: $PICK" >> $R/e3a_pick.log
env $TC T=86400 bash /content/rl/v5e/run.sh $R/e3a_v2 --num_steps 100 --stop_rule 1 --eval_every 0 --save_every 5 --seed 42 $PICK $V2
echo done > $R/QUEUE_R3W_DONE
