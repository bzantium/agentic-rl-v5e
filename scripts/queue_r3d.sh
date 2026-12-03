# (e2) after the (e) retry: vLLM's weights are deleted at to_train and rebuilt on the chip from
# the trainer's base + merged LoRA at to_rollout (no host copy of vLLM's weights).
R=/content/rl/runs
until [ -f $R/QUEUE_R3C_DONE ]; do sleep 15; done
COMMON="--num_steps 3 --batch_size 1 --num_generations 2 --eval_every 1000 --stop_after_steps 2 --donate_model 1"
NUM_PRECOMPILE_WORKERS=4 T=3600 bash /content/rl/v5e/run.sh $R/e1e2_d2d $COMMON --timeshare d2d --vllm_hbm_utilization 0.85 --free_shm 1
pkill -f EngineCore
echo done > $R/QUEUE_R3D_DONE
