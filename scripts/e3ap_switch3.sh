# E3a' config switch at the step-5 checkpoint (coordinator plan, 2026-12-04):
#  1. wait for runs/E3AP_SWITCH_OK (written by hand once the 3-step early check passed) and for
#     e3ap_v2/ckpt/actor/5/commit_success.txt; then stop E3a' (our train_v5e.py, by PID)
#  2. install the PLE-on-host Tunix patch (0007) into the venv
#  3. P7 train-step probe (PLE on host): lighter remat / 2 sequences per micro-step
#  4. two 2-step rollout probes, PLE on host + 9 GiB KV pool: c48 and c64 (b4096), each with the
#     fastest remat from P7 that peaks under 13.5 GiB
#     (and train padding cut to 2048-token buckets, patch 0008)
#     (each probe: a 4 s xprof trace 60 s into the warm step-1 rollout)
#  5. resume E3a' (--resume 1) with the fastest config (warm step 1 time); if nothing ran, as before
#   nohup setsid bash /content/rl/probe/e3ap_switch3.sh > /content/rl/runs/e3ap_switch3.out 2>&1 &
R=/content/rl/runs; P=/content/rl/probe; V=/content/rl/venv_latest
L=$R/e3ap_switch.log; log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
until [ -f $R/E3AP_SWITCH_OK ] && [ -f $R/e3ap_v2/ckpt/actor/5/commit_success.txt ]; do sleep 15; done
sleep 20
PID=$(pgrep -f 'python train_v5e.py --run_dir /content/rl/runs/e3ap_v2' | head -1)
log "ckpt 5 committed; stopping e3ap_v2 train pid=$PID"
[ -n "$PID" ] && $V/bin/python -c "import psutil,sys; p=psutil.Process(int(sys.argv[1])); p.terminate(); p.wait(60)" $PID
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 5; done
SP=$($V/bin/python -c "import tunix,os;print(os.path.dirname(tunix.__file__))")
cp $P/ple_host.py $P/layers.py $SP/models/gemma4/ && cp $P/agentic_rl_learner.py $SP/rl/agentic/ && cp $P/configs.py $SP/common/ && log "patches 0007 0008 installed in $SP"
# 3. train-step probe
mkdir -p $R/p7_train_variants
cd /tmp && HF_HUB_CACHE=/content/rl/hf HF_HUB_OFFLINE=1 timeout 1500 $V/bin/python $P/p7_train_variants.py 1 \
  12032:1:decoder 12032:1:decoder:dots_with_no_batch_dims_saveable 12032:1:decoder:dots_saveable \
  12032:1:block 12032:1:none 6144:2:decoder 6144:1:decoder:dots_with_no_batch_dims_saveable \
  > $R/p7_train_variants/p7.log 2>&1
log "p7 exit $?: $(grep -c '^RUN' $R/p7_train_variants/p7.log) RUN lines"
REMAT=$($V/bin/python - $R/p7_train_variants/p7.log <<'PY'
import json, sys
best = None
for l in open(sys.argv[1]):
    if not l.startswith("RUN "): continue
    r = json.loads(l[4:]); c, b, *rest = r["spec"].split(":")
    if "error" in r or b != "1" or c != "12032" or r.get("peak_GiB", 99) > 13.5: continue
    if best is None or r["s_per_seq"] < best[0]: best = (r["s_per_seq"], rest)
rest = best[1] if best else ["decoder"]
print(f"--remat {rest[0]}" + (f" --remat_policy {rest[1]}" if len(rest) > 1 else ""))
PY
)
log "train remat chosen: $REMAT"
COMMON="--num_steps 2 --stop_rule 0 --eval_every 0 --save_every 1000 --seed 42 --fp32_master 1 \
  --learning_rate 3e-5 --lr_end 3e-6 --rollout_engine vanilla_v2 --v2_max_num_seqs 64 \
  --v2_num_scheduler_steps 8 --free_shm 1 --batch_size 8 --num_generations 8 \
  --train_micro_batch_splits 8 --v2_max_batched_tokens 4096 --ple_host 1 --v2_device_size_gib 9.0 \
  --train_completion_bucket 2048"
for C in 48 64; do
  log "probe spd_v3_c${C}_ple start"
  env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=2700 bash /content/rl/v5e/run.sh $R/spd_v3_c${C}_ple \
    $COMMON --max_concurrency $C $REMAT --xprof_at 1:60:4
  log "probe spd_v3_c${C}_ple: $(tail -1 $R/spd_v3_c${C}_ple/stdout.log)"
done
BEST=$($V/bin/python - $R <<'PY'
import json, sys, os
best = None
for c in (48, 64):
    f = f"{sys.argv[1]}/spd_v3_c{c}_ple/events.jsonl"
    if not os.path.exists(f): continue
    for l in open(f):
        r = json.loads(l)
        if r.get("event") == "step_end" and r.get("step") == 1 and r.get("global_step_time_s"):
            if best is None or r["global_step_time_s"] < best[0]: best = (r["global_step_time_s"], c)
if best and best[0] < 400:
    print(f"--ple_host 1 --v2_device_size_gib 9.0 --max_concurrency {best[1]} --v2_max_batched_tokens 4096 --train_completion_bucket 2048 #{best[0]:.1f}")
else:
    print("--v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_batched_tokens 4096 #fallback")
PY
)
case "$BEST" in *fallback*) RM="";; *) RM="$REMAT";; esac
FLAGS="${BEST%%#*} $RM"
log "resume e3ap_v2 with: $FLAGS (${BEST##*#})"
echo "$FLAGS" > $R/e3ap_v2/switch_flags_step5.txt
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=86400 bash /content/rl/v5e/run.sh $R/e3ap_v2 \
  --resume 1 --num_steps 100 --stop_rule 1 --eval_every 0 --save_every 5 --seed 42 \
  --fp32_master 1 --learning_rate 3e-5 --lr_end 3e-6 \
  --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 $FLAGS
echo done > $R/E3AP_EXITED
