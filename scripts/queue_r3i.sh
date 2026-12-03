# Replaces the rest of r3h (killed after its P6 no-LoRA run started): P6 with LoRA, a
# num_scheduler_steps sweep (decode passes per engine step), then E1A small and 8x8.
R=/content/rl/runs; P=$R/p6_vanilla_v2
while pgrep -f 'train_v5e.py|p6d_paged|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
(cd /content/rl/probe && export HF_HUB_CACHE=/dev/shm/hf HF_HUB_OFFLINE=1 MAX_NUM_SEQS=64 CONC=24,64 &&
 NSTEPS=8 timeout 2400 /content/rl/venv_latest/bin/python p6_vanilla_v2_alone.py 0.9 12544 > $P/tput_base_u0.9_ns8.log 2>&1;
 NSTEPS=8 timeout 2400 /content/rl/venv_latest/bin/python p6_vanilla_v2_alone.py 0.9 12544 lora > $P/tput_lora_u0.9_ns8.log 2>&1;
 NSTEPS=32 timeout 2400 /content/rl/venv_latest/bin/python p6_vanilla_v2_alone.py 0.9 12544 > $P/tput_base_u0.9_ns32.log 2>&1)
V2="--rollout_engine vanilla_v2 --v2_hbm_utilization 0.9 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --v2_num_scheduler_steps ${NSTEPS_E1A:-8} --eval_every 1000"
T=3600 bash /content/rl/v5e/run.sh $R/e1a_v2_small --num_steps 3 --batch_size 1 --num_generations 2 --stop_after_steps 1 $V2
T=5400 bash /content/rl/v5e/run.sh $R/e1a_v2_8x8 --num_steps 3 --batch_size 8 --num_generations 8 --stop_after_steps 1 $V2
echo done > $R/QUEUE_R3I_DONE
