# E1A: the recipe's loop with Tunix's native engine (vanilla_v2) and one shared weight copy
# (Tunix branch v5e-fixes: U8 Tokamax dtype, U6 frozen-input LoRA step, U10 SHARED placement).
# P6 throughput first. Then a 1 board x 2 games step to see it through, then the recipe's 8x8 at concurrency 24.
R=/content/rl/runs
until [ -f $R/p6_vanilla_v2/P6F_DONE ]; do sleep 15; done
while pgrep -f 'train_v5e.py|p6d_paged|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
# P6 throughput (EOS ignored, as P3 does for vLLM), no LoRA and LoRA r16, concurrency 24 and 64.
(cd /content/rl/probe && export HF_HUB_CACHE=/dev/shm/hf HF_HUB_OFFLINE=1 MAX_NUM_SEQS=64 CONC=24,64 &&
 timeout 2400 /content/rl/venv_latest/bin/python p6_vanilla_v2_alone.py 0.9 12544 > $R/p6_vanilla_v2/tput_base_u0.9.log 2>&1;
 timeout 2400 /content/rl/venv_latest/bin/python p6_vanilla_v2_alone.py 0.9 12544 lora > $R/p6_vanilla_v2/tput_lora_u0.9.log 2>&1)
V2="--rollout_engine vanilla_v2 --v2_hbm_utilization 0.9 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --eval_every 1000"
T=3600 bash /content/rl/v5e/run.sh $R/e1a_v2_small --num_steps 3 --batch_size 1 --num_generations 2 --stop_after_steps 1 $V2
T=5400 bash /content/rl/v5e/run.sh $R/e1a_v2_8x8 --num_steps 3 --batch_size 8 --num_generations 8 --stop_after_steps 1 $V2
echo done > $R/QUEUE_R3H_DONE
