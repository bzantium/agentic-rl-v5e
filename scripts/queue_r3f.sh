# One sequential queue after E1v 8x8 (replaces r3c/r3d/r3e, which fired early when a done-flag
# was written by a killed queue and failed with "TPU already in use"): (e) retry, (e2), P5.
R=/content/rl/runs
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 15; done
for d in e1e_naive_latest e1e2_d2d; do [ -d $R/$d ] && mv $R/$d $R/${d}_tpu_busy_$(date +%H%M); done
COMMON="--num_steps 3 --batch_size 1 --num_generations 2 --eval_every 1000 --stop_after_steps 2 --donate_model 1"
NUM_PRECOMPILE_WORKERS=4 T=3600 bash /content/rl/v5e/run.sh $R/e1e_naive_latest $COMMON --timeshare naive --vllm_hbm_utilization 0.85 --free_shm 1
pkill -f EngineCore; sleep 5
NUM_PRECOMPILE_WORKERS=4 T=3600 bash /content/rl/v5e/run.sh $R/e1e2_d2d $COMMON --timeshare d2d --vllm_hbm_utilization 0.85 --free_shm 1
pkill -f EngineCore; sleep 5
bash /content/rl/probe/p5_startup.sh > $R/p5_startup.out 2>&1
echo done > $R/QUEUE_R3F_DONE
