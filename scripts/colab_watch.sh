#!/usr/bin/env bash
# Poll a run on the Colab runtime until its stdout has one of the patterns (or "exit"), then print
# the matching EVENT lines. usage: colab_watch.sh <run_name> <regex> [max_minutes]
. "$(dirname "$0")/../.cache/colab.env"
RUN=$1; PAT=$2; MAX=${3:-60}
for i in $(seq 1 $((MAX*2))); do
  out=$(curl -sf -H "X-Colab-Runtime-Proxy-Token: $COLAB_TOKEN" "$COLAB_URL/files/content/rl/runs/$RUN/stdout.log")
  if [ $? -ne 0 ]; then echo "fetch failed (token expired or runtime gone?)"; exit 2; fi
  if echo "$out" | grep -v "\"event\": \"config\"" | grep -qE "$PAT|^exit "; then
    echo "$out" | grep -E '^EVENT|^exit |Traceback|Error' | grep -v vllm._C | cut -c1-400 | tail -25
    exit 0
  fi
  sleep 30
done
echo "timeout"; echo "$out" | grep -E '^EVENT' | tail -3 | cut -c1-300
