# P5: can vLLM's engine start (654 s on the latest stack) be cut, or is it paid once?
# Each case starts vLLM alone (P3 with INIT_ONLY=1) in a fresh process and records init_s and the
# lowest host MemAvailable during start. Compile caches live under /content/rl/.xla_cache/<case>.
R=/content/rl/runs/p5_startup; mkdir -p $R
P=/content/rl/probe/p_run.sh
run() {  # name, then env assignments
  name=$1; shift
  ( while true; do awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; sleep 2; done ) > $R/$name.avail &
  mon=$!
  env "$@" INIT_ONLY=1 T=1800 bash $P p3_vllm_alone.py 0.9 12544 > $R/$name.log
  kill $mon; pkill -f EngineCore; sleep 5
  echo "MINAVAIL $name $(sort -n $R/$name.avail | head -1) MiB" >> $R/summary.txt
  grep '^RESULT' $R/$name.log | sed "s/^/$name /" >> $R/summary.txt
}
C=/content/rl/.xla_cache
# 1) persistent compile cache: cold, then warm in a new process (16 workers, recipe shapes)
run cold16 NUM_PRECOMPILE_WORKERS=16 VLLM_XLA_CACHE_PATH=$C/full JAX_COMPILATION_CACHE_DIR=$C/full_jax
run warm16 NUM_PRECOMPILE_WORKERS=16 VLLM_XLA_CACHE_PATH=$C/full JAX_COMPILATION_CACHE_DIR=$C/full_jax
# 3) compile workers 4 vs 16, cold (separate cache)
run cold4 NUM_PRECOMPILE_WORKERS=4 VLLM_XLA_CACHE_PATH=$C/w4 JAX_COMPILATION_CACHE_DIR=$C/w4_jax
# 2) only the shapes the run uses: max_num_seqs 24 (recipe concurrency), 2,048 batched tokens
run cold16_small NUM_PRECOMPILE_WORKERS=16 MAX_NUM_SEQS=24 MAX_BATCHED=2048 VLLM_XLA_CACHE_PATH=$C/small JAX_COMPILATION_CACHE_DIR=$C/small_jax
du -sm $C/* >> $R/summary.txt
echo done > $R/DONE
