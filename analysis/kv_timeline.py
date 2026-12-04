"""KV pool over time for one vanilla_v2 run: live vs cached vs free pages, beside tok/s.

Reads run_dir/kv_stats.jsonl (rl/engine_stats.py) and run_dir/gen_calls.jsonl, writes
run_dir/kv_timeline.tsv with one row per kv_stats line:
  t_s  step  pool_pages  live_pages  cached_pages  prefill_tok  prefix_hit_tok  preemptions  gen_tok_s
for the global-attention pool (the larger live count; the sliding-window pool only holds each
request's last window). live = referenced by a running request; cached = held by the prefix cache
with no request (evictable, LRU); runs before the live counter existed get live = blank.
gen_tok_s = generated tokens of calls that ended in the window / window length.
usage: python analysis/kv_timeline.py <run_dir>
"""
import json
import sys


def main(run_dir):
  rows = [json.loads(l) for l in open(f"{run_dir}/kv_stats.jsonl")]
  calls = [json.loads(l) for l in open(f"{run_dir}/gen_calls.jsonl")]
  out = open(f"{run_dir}/kv_timeline.tsv", "w")
  out.write("t_s\tstep\tpool_pages\tlive_pages\tcached_pages\tprefill_tok\tprefix_hit_tok\tpreemptions\tgen_tok_s\n")
  prev_t = 0.0
  for r in rows:
    t = r["t"]
    used, tot = r["device_pages_used"], r["device_pages_total"]
    if not used:
      prev_t = t
      continue
    live = r.get("device_pages_live")
    if live:
      k = max(range(len(live)), key=lambda i: live[i])
      live_k = live[k]
      cached = used[k] - live_k
      pool = tot[k]
    else:
      k = max(range(len(used)), key=lambda i: used[i])
      live_k, cached, pool = "", "", tot[k]
    gen = sum(c["gen_tokens"] for c in calls if prev_t < c["t1"] <= t)
    tok_s = gen / (t - prev_t) if t > prev_t else 0.0
    out.write(f"{t}\t{r['step']}\t{pool}\t{live_k}\t{cached}\t{r['prefill_tokens']}\t"
              f"{r['prefix_hit_tokens']}\t{r['preemptions']}\t{tok_s:.0f}\n")
    prev_t = t
  out.close()
  print(f"wrote {run_dir}/kv_timeline.tsv ({len(rows)} rows)")


if __name__ == "__main__":
  main(sys.argv[1])
