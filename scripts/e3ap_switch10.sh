# E3a' config switch at the step-10 checkpoint (second try of the PLE-on-host probes):
#  1. wait for runs/E3AP_SWITCH10_OK and e3ap_v2/ckpt/actor/10/commit_success.txt; stop E3a' by PID
#  2. install Tunix patch 0009 (host-resident params in the weight placement)
#  3. two 2-step probes, PLE on host + 9 GiB KV + padding cut, c48 and c64 (b4096), each with a 4 s
#     xprof trace 60 s into the warm step-1 rollout
#  4. resume E3a' (--resume 1) with the probe whose warm step beats the current config's median
#     warm step since the step-5 resume; else with the current flags
#   nohup setsid bash /content/rl/probe/e3ap_switch10.sh > /content/rl/runs/e3ap_switch10.out 2>&1 &
R=/content/rl/runs; P=/content/rl/probe; V=/content/rl/venv_latest
L=$R/e3ap_switch.log; log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
until [ -f $R/E3AP_SWITCH10_OK ] && [ -f $R/e3ap_v2/ckpt/actor/10/commit_success.txt ]; do sleep 15; done
sleep 20
PID=$(pgrep -f 'python train_v5e.py --run_dir /content/rl/runs/e3ap_v2' | grep -v timeout | tail -1)
log "ckpt 10 committed; stopping e3ap_v2 train pid=$PID"
[ -n "$PID" ] && $V/bin/python -c "import psutil,sys; p=psutil.Process(int(sys.argv[1])); p.terminate(); p.wait(60)" $PID
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 5; done
cp $R/e3ap_v2/stdout.log $R/e3ap_v2/stdout_steps5-9.log
SP=$($V/bin/python -c "import tunix,os;print(os.path.dirname(tunix.__file__))")
cp $P/rl_cluster.py $SP/rl/ && log "patch 0009 installed"
COMMON="--num_steps 2 --stop_rule 0 --eval_every 0 --save_every 1000 --seed 42 --fp32_master 1 \
  --learning_rate 3e-5 --lr_end 3e-6 --rollout_engine vanilla_v2 --v2_max_num_seqs 64 \
  --v2_num_scheduler_steps 8 --free_shm 1 --batch_size 8 --num_generations 8 \
  --train_micro_batch_splits 8 --v2_max_batched_tokens 4096 --ple_host 1 --v2_device_size_gib 9.0 \
  --train_completion_bucket 2048 --xprof_at 1:60:4"
for C in 48 64; do
  log "probe spd_v4_c${C}_ple start"
  env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=2700 bash /content/rl/v5e/run.sh $R/spd_v4_c${C}_ple \
    $COMMON --max_concurrency $C
  log "probe spd_v4_c${C}_ple: $(tail -1 $R/spd_v4_c${C}_ple/stdout.log)"
done
CUR="$(cat $R/e3ap_v2/switch_flags_step5.txt)"
BEST=$($V/bin/python - $R "$CUR" <<'PY'
import json, sys, os, statistics
R, cur = sys.argv[1], sys.argv[2]
ref = [json.loads(l).get("global_step_time_s") for l in open(f"{R}/e3ap_v2/events.jsonl")
       if '"step_end"' in l]
ref = [x for x in ref if x][-4:]  # warm steps of the current config (after the step-5 resume)
base = statistics.median(ref) if ref else 400.0
best = None
for c in (48, 64):
    f = f"{R}/spd_v4_c{c}_ple/events.jsonl"
    if not os.path.exists(f): continue
    for l in open(f):
        r = json.loads(l)
        if r.get("event") == "step_end" and r.get("step") == 1 and r.get("global_step_time_s"):
            if best is None or r["global_step_time_s"] < best[0]: best = (r["global_step_time_s"], c)
if best and best[0] < base - 10:
    print(f"--ple_host 1 --v2_device_size_gib 9.0 --max_concurrency {best[1]} --v2_max_batched_tokens 4096 --train_completion_bucket 2048 #{best[0]:.1f} vs {base:.1f}")
else:
    print(f"{cur} #keep: best {best} vs {base:.1f}")
PY
)
FLAGS="${BEST%%#*}"
log "resume e3ap_v2 at ckpt 10 with: $FLAGS (${BEST##*#})"
echo "$FLAGS" > $R/e3ap_v2/switch_flags_step10.txt
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=86400 bash /content/rl/v5e/run.sh $R/e3ap_v2 \
  --resume 1 --num_steps 100 --stop_rule 1 --eval_every 0 --save_every 5 --seed 42 \
  --fp32_master 1 --learning_rate 3e-5 --lr_end 3e-6 \
  --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 $FLAGS
echo done > $R/E3AP_EXITED
