# Story rewrite, review round 2

Reader: new independent subagent (had not seen round 1), rendered post text plus the LinkedIn draft;
same persona.

## Findings
- High: the sharing/donation sentence still too dense (donation, rebinding, stale references).
- High: the closing line reads as a poster aphorism.
- Medium: "It turned out to be temporary" sets up a payoff 40 lines later; vanilla_v2 paragraph
  jargon (actor, sharding, placement); the frozen base as 8.66 / 8.7 / 8.8 / 8.67 GiB; the runtime
  section ends in giving up, not an insight; the Google comparison too many numbers; "The weights
  were never different...", "I had to take those bars down..." felt generated; "not tested apart"
  deflates the fp32 fix.
- LinkedIn: would click; hook B stronger (no arithmetic); "Each fix made room for the next problem"
  filler; the bf16 twist (trained but learned nothing) missing; "got further" vague.

## Changes
- Sharing paragraph: "A donated step gives the base's memory away on every step, and the engine
  needs that memory to stay put." "It turned out to be temporary" removed.
- XLA defined at first use; base given as 8.66 GiB where it is the base alone, 8.67 named as
  model and adapter.
- vanilla_v2 paragraph without actor/sharding/placement: the engine got its own copy because in
  general it runs on other chips; on one chip there is nothing to copy.
- The runtime section now leads into the insight: every switch parked a full copy in host memory,
  and both sides held the same weights anyway. The parenthesis on the first two losses removed.
- Google starts: "Both training curves started in the low 20s (Google's text quotes 9.4% for its
  base model, measured on other games)."
- Cut "It took a lot more than changing a flag", the bars line and "never different" line.
- LinkedIn: hook B leads (A kept as option), filler cut, one sentence on the bf16 twist.

## Rejected
- Closing aphorism: owner-approved text; kept, flagged in the report.
- "not tested apart": a true limit of the run, kept.
- Google's 95% in LinkedIn: kept as "got further" to hold to one number in the post's hook area
  plus the 28 to 91 result (announce rules: at most one number; the post gives 95%).
