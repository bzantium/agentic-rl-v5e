# P5 startup checks after (e2).
until [ -f /content/rl/runs/QUEUE_R3D_DONE ]; do sleep 15; done
bash /content/rl/probe/p5_startup.sh > /content/rl/runs/p5_startup.out 2>&1
echo done > /content/rl/runs/QUEUE_R3E_DONE
