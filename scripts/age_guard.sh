# Runtime-age guard for post_e3ap_probes_b.sh (which can't be edited while it runs): sets
# runs/POST_E3AP_HOLD once the runtime is 21.5 h old, so no probe (T=3600 s), M2 case (3,000 s) or
# M4 (3,600 s) starts that could end past 23 h; _b checks the hold before each of those stages.
# Logs "WARN 22h" at 22 h. Runtime b1 created 2026-12-04T14:46:48Z.
#   nohup setsid bash /content/rl/probe/age_guard.sh > /dev/null 2>&1 &
R=/content/rl/runs; CREATED=${CREATED:-1796395608}; W=0
while [ ! -f $R/POST_E3AP_BENCHES_DONE ]; do
  a=$(( ($(date +%s) - CREATED) / 60 ))
  if [ $a -ge 1290 ] && [ ! -f $R/POST_E3AP_HOLD ]; then
    touch $R/POST_E3AP_HOLD; echo "$(date -u +%FT%TZ) age_guard: age ${a} min >= 21.5 h, POST_E3AP_HOLD set" >> $R/post_e3ap_probes.log
  fi
  if [ $a -ge 1320 ] && [ $W -eq 0 ]; then W=1; echo "$(date -u +%FT%TZ) age_guard: WARN 22h" >> $R/post_e3ap_probes.log; fi
  sleep 60
done
