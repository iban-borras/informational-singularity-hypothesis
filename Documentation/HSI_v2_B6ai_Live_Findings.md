# B6ai — Equal-pass comparison of saved B6ah trajectories

2026-10-28. Completed retrospective descriptive analysis; no new H trajectory.

Canonical record: [readout](../../docs/HSI_v2_B6ai_Equal_Pass_Readout_20261028.md), [fixed retrospective plan](../../docs/prereg/HSI_v2_B6ai_Equal_Pass_Readout_v0.1.md). Exact data: [all common prefixes](../results/hsi_v2/equal_pass/B6ah_all_common_20261028/equal_pass.json), [manifest](../results/hsi_v2/equal_pass/B6ah_all_common_20261028/manifest.json), [arithmetic verification](../results/hsi_v2/equal_pass/readout_20261028/arithmetic_verification.json), [figure](../results/hsi_v2/equal_pass/readout_20261028/equal_pass_curves.png).

All ten B6ah trajectories and both transitions share k=1..26 accumulated passes before the stopping output. Every common prefix is reported: 208 policy-paired rows, 416 control/reference effects. K comes from coverage, not effect selection. Use each trajectory's own predecessor denominator and its own policy baseline. Prefixes are dependent, not independent replicates.

In B24, A reverse, B rotate and B reverse have opposite signs across policies at every common k. A rotate has negative effects under both policies at every common k, although its stopped totals have opposite signs. A reverse reverses both signs between the common prefix and the stopped totals. Thus the current transition's unmatched stopping tails cannot explain all policy dependence. At k=26, ΔG×10^6 under H / M+512 is A rotate −13.039344/−137.446072; A reverse +80.385017/−138.039764; B rotate −34.779374/+40.356507; B reverse +190.621577/−97.335898. These are absolute ratio differences scaled by a million, not relative percentages.

B23 signs are less stable: opposite policies at k=3 only for A rotate; never for A reverse; k=22..26 for B rotate; k=17..26 for B reverse. All counts and signs use exact fractions, with zero distinct.

Critical boundary: B24 still inherits the fully completed B23 words and their earlier stopping histories. This is not fixed-k propagation through two generations; it only controls current accumulation length. A prefix diagnostic is not a new completed snapshot. Shared B22 ancestry, moved bit order and structural masks, two policies, prior exposure and no calibrated nulls preclude independence, statistical significance, information creation, fractal dimension or a universal law.

11 pre-run tests pass (nonblocking pytest cache-permission warning), plus one post-run integration test rejecting six deliberate report corruptions. 137 previous package entries intact. Independent integer cross-products verify 2,288 rational values/416 effects; independence is arithmetic implementation only, not a new scientific sample. Principal run 0.547 s, one worker, zero H computations. External consultation waived by Iban; no Grace audit. B6ac remains separately unresolved.

Next proposed question: cross inherited policy and current policy on the same saved B23 inputs, with corresponding baselines, to separate predecessor effects and present operator effects. Source/state feasibility must be checked before a new run. No next stage executed. Next: Iban.
