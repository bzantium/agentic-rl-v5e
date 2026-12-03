"""Where a rollout's time goes, from a run's gen_calls.jsonl (one record per generate call).

Per global step: wall time of the rollout (first call start to last call end), tokens, tok/s,
time-weighted mean calls in flight, and the tail: the time from when in-flight calls first drop
below a quarter of the peak for good until the rollout ends, with the tokens made in it.
Also the seconds spent at each in-flight level, and tok/s in fixed time bins.

usage: python3 rollout_profile.py RUN_DIR [--bin 10]
"""
import json, sys, collections

def main(run_dir, bin_s=10.0):
  calls = [json.loads(l) for l in open(f"{run_dir}/gen_calls.jsonl")]
  by_step = collections.defaultdict(list)
  for c in calls:
    by_step[c["step"]].append(c)
  for step, cs in sorted(by_step.items()):
    t0 = min(c["t0"] for c in cs); t1 = max(c["t1"] for c in cs)
    ev = sorted([(c["t0"], 1) for c in cs] + [(c["t1"], -1) for c in cs])
    level, last, area, peak = 0, t0, 0.0, 0
    hist = collections.Counter(); timeline = []
    for t, d in ev:
      hist[level] += t - last; area += level * (t - last); last = t
      level += d; peak = max(peak, level); timeline.append((t, level))
    # tail start: last time in-flight was >= peak/4
    tail_start = max((t for t, l in timeline if l >= max(1, peak // 4)), default=t0)
    tok = sum(c["gen_tokens"] for c in cs)
    tail_tok = sum(c["gen_tokens"] * max(0.0, min(c["t1"], t1) - max(c["t0"], tail_start)) / max(1e-9, c["t1"] - c["t0"]) for c in cs)
    wall = t1 - t0
    print(f"step {step}: calls {len(cs)}, rollout {wall:.0f} s, {tok} tokens, {tok / wall:.0f} tok/s, "
          f"mean in flight {area / wall:.1f} (peak {peak}); tail (< {max(1, peak // 4)} in flight) "
          f"{t1 - tail_start:.0f} s with {tail_tok:.0f} tokens")
    buckets = collections.Counter()
    for lvl, s in hist.items():
      buckets[min(lvl // 8 * 8, 64)] += s
    print("  seconds at in-flight level: " + ", ".join(f"{k}-{k + 7}: {v:.0f}" for k, v in sorted(buckets.items())))
    # tokens per bin
    bins = collections.Counter()
    for c in cs:
      d = max(1e-9, c["t1"] - c["t0"]); r = c["gen_tokens"] / d
      b = int((c["t0"] - t0) // bin_s)
      while b * bin_s + t0 < c["t1"]:
        lo = max(c["t0"], t0 + b * bin_s); hi = min(c["t1"], t0 + (b + 1) * bin_s)
        bins[b] += r * max(0.0, hi - lo); b += 1
    print("  tok/s per %ds bin: " % bin_s + " ".join(f"{bins[b] / bin_s:.0f}" for b in range(int(wall // bin_s) + 1)))

if __name__ == "__main__":
  a = sys.argv[1:]
  main(a[0], float(a[a.index("--bin") + 1]) if "--bin" in a else 10.0)
