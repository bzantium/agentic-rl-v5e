# Proposal A dropped (owner, 2026-12-04 13:35 UTC): E5 -> the probe and bench queues, no A.
# e5_A_then_queues.sh (PID 484182) is still running and can't be edited live; runs/A_HOLD makes it
# exit after E5 (it writes E5_DONE only when both E5 runs end with eval_only_end) without starting
# the queues. This script waits for that PID to exit, then does its step 5 (queues) if E5 succeeded.
#   nohup setsid bash /content/rl/probe/e5_noA_queues.sh > /content/rl/runs/e5_noA_queues.out 2>&1 &
R=/content/rl/runs; P=/content/rl/probe; W=${WAIT_PID:-484182}
L=$R/e5_then_queues.log; log() { echo "$(date -u +%FT%TZ) [noA] $*" | tee -a $L; }
log "waiting for PID $W (e5_A_then_queues.sh) to exit"
while [ -d /proc/$W ]; do sleep 20; done
[ -f $R/E5_DONE ] || { log "no E5_DONE (E5 failed or was held); not starting the queues"; exit 1; }
[ -f $R/E5_HOLD ] && { log "E5_HOLD present, not starting the queues"; exit 0; }
[ -d $R/e3ap_lrA ] && { log "e3ap_lrA exists (A ran?); not starting the queues"; exit 1; }
rm -f $R/POST_E3AP_HOLD $R/POST_E3AP_PROBES_DONE
log "starting the probe queue, then the bench queue (A skipped)"
nohup setsid bash $P/post_e3ap_probes.sh > $R/post_e3ap_probes.out 2>&1 &
sleep 30
nohup setsid bash $P/post_e3ap_benches.sh > $R/post_e3ap_benches.out 2>&1 &
log "queues started"
