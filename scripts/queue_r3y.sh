# Coordinator (02:00): keep the chip busy between c48_b4096 (queue r3x) and the expected reclaim
# (~02:41 UTC). Short ablations in order: PLE-on-host lookup bench, P5 vLLM start cold vs warm
# compile cache, train-step time vs sequence length. Each later item is skipped once it is past
# 03:00 UTC. If this runtime is still here at 03:00 the 12 h cap does not apply, and E3a starts here
# (fastest warm-step setting, as queue r3w picked it) instead of on the next runtime.
R=/content/rl/runs; P=/content/rl/probe
until [ -f $R/QUEUE_R3X_DONE ]; do sleep 15; done
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 15; done
before3() { [ "$(date -u +%H%M)" -lt 0300 ]; }
echo "$(date -u +%FT%TZ) ple bench" >> $R/queue_r3y.log
T=1200 bash $P/p_run.sh ple_host_bench.py $R/ple_host_bench.jsonl > $R/ple_host_bench.log
pkill -f ple_host_bench.py; sleep 5
# P5, only the cold/warm pair (and the small-shape cold case if time allows).
mkdir -p $R/p5_startup; C=/content/rl/.xla_cache
p5() {  # name, env...
  name=$1; shift
  ( while true; do awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; sleep 2; done ) > $R/p5_startup/$name.avail &
  mon=$!
  env "$@" INIT_ONLY=1 T=1500 bash $P/p_run.sh p3_vllm_alone.py 0.9 12544 > $R/p5_startup/$name.log
  kill $mon; pkill -f EngineCore; sleep 5
  echo "MINAVAIL $name $(sort -n $R/p5_startup/$name.avail | head -1) MiB" >> $R/p5_startup/summary.txt
  grep '^RESULT' $R/p5_startup/$name.log | sed "s/^/$name /" >> $R/p5_startup/summary.txt
}
before3 && { echo "$(date -u +%FT%TZ) p5 cold16" >> $R/queue_r3y.log; p5 cold16 NUM_PRECOMPILE_WORKERS=16 VLLM_XLA_CACHE_PATH=$C/full JAX_COMPILATION_CACHE_DIR=$C/full_jax; }
before3 && { echo "$(date -u +%FT%TZ) p5 warm16" >> $R/queue_r3y.log; p5 warm16 NUM_PRECOMPILE_WORKERS=16 VLLM_XLA_CACHE_PATH=$C/full JAX_COMPILATION_CACHE_DIR=$C/full_jax; }
# Train step (LoRA r16, split jit) time and peak HBM vs completion length, one 512+C sequence.
for c in 2048 6144 12032; do
  before3 || break
  echo "$(date -u +%FT%TZ) p4b split_run C=$c" >> $R/queue_r3y.log
  T=900 bash $P/p_run.sh p4b_step_memory.py $c split_run > $R/p4b_split_run_c$c.log
done
before3 && { echo "$(date -u +%FT%TZ) p5 cold16_small" >> $R/queue_r3y.log; p5 cold16_small NUM_PRECOMPILE_WORKERS=16 MAX_NUM_SEQS=32 MAX_BATCHED=2048 VLLM_XLA_CACHE_PATH=$C/small JAX_COMPILATION_CACHE_DIR=$C/small_jax; }
echo "$(date -u +%FT%TZ) ablations done" >> $R/queue_r3y.log
while before3; do sleep 30; done
# Still here after 03:00: start E3a on this runtime.
/content/rl/venv_latest/bin/python - > $P/e3a_flags.txt <<'PY'
import json
R = "/content/rl/runs"
cands = {
    "spd_v2_c32": "--max_concurrency 32 --v2_max_batched_tokens 2048",
    "spd_v2_c32_b4096": "--max_concurrency 32 --v2_max_batched_tokens 4096",
    "spd_v2_c48_b4096": "--max_concurrency 48 --v2_max_batched_tokens 4096",
    "spd_v2_c64_b4096": "--max_concurrency 64 --v2_max_batched_tokens 4096",
    "spd_v2_c64_host10": "--max_concurrency 64 --v2_max_batched_tokens 4096 --v2_host_size_gib 10",
}
best = None
for run, flags in cands.items():
  try:
    ends = [e for e in map(json.loads, open(f"{R}/{run}/events.jsonl")) if e["event"] == "step_end"]
    t = ends[1]["global_step_time_s"]
  except Exception:
    continue
  print(f"# {run} step1 {t}", file=open(f"{R}/e3a_pick.log", "a"))
  if best is None or t < best[0]:
    best = (t, run, flags)
print(best[2])
print(f"# picked {best[1]} ({best[0]} s)", file=open(f"{R}/e3a_pick.log", "a"))
PY
echo "$(date -u +%FT%TZ) runtime alive past 03:00; E3a here: $(cat $P/e3a_flags.txt)" >> $R/queue_r3y.log
echo here > $R/BOOTSTRAP_DONE; echo here > $R/JAX_CACHE_UPLOADED
bash $P/e3a_start.sh >> $R/e3a_start.log 2>&1
echo done > $R/QUEUE_R3Y_DONE
