# vanilla_v2 (Tunix's native continuous-batching engine) first: P6 alone, no LoRA then LoRA r16,
# at concurrency 24 and 64. Then the vLLM time-share items that were in r3f: (e) retry, (e2), P5.
R=/content/rl/runs; P=/content/rl/probe
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 15; done
mkdir -p $R/p6_vanilla_v2
cd $P; export HF_HUB_CACHE=/dev/shm/hf HF_HUB_OFFLINE=1
[ -d /dev/shm/hf/models--google--gemma-4-E2B-it ] || { mkdir -p /dev/shm/hf && cp -a /content/rl/hf/. /dev/shm/hf/; }
MAX_NUM_SEQS=64 CONC=24,64 timeout 2400 /content/rl/venv_latest/bin/python p6_vanilla_v2_alone.py 0.9 12544 > $R/p6_vanilla_v2/base_u0.9.log 2>&1
MAX_NUM_SEQS=64 CONC=24,64 timeout 2400 /content/rl/venv_latest/bin/python p6_vanilla_v2_alone.py 0.9 12544 lora > $R/p6_vanilla_v2/lora_u0.9.log 2>&1
echo done > $R/QUEUE_R3G_P6_DONE
