# HSI v2 B6t cut survival findings

Date: 2026-10-27. Run and separate verification complete; Grace review pending.

The fixed B6q source/model pair can retain some or all six differences under H in constructed contexts using historical geometry. The exact criterion depends on the cut, post-prune context length and conditional output trim. This is constructed distinguishability, not an observed historical reactivation.

For the 129-character leaf with D={61,67,81,85,103,105}, a prefix ending at cut c has post-prune length q+c and differing images at q+d. Drop O=10,000 only for a nonfirst chunk whose post-prune length exceeds O. Thus an image survives exactly when d<c and q+d is at least the drop. In a suffix starting at c, images lie at d-c<O: every such image is erased if trimming activates, and retained otherwise. Whole-leaf images collapse equally.

The fixed 643-case bank contains 248 positive and 395 zero cases, with 1,057 retained images across the bank. These design counts are not historical frequencies. All cases match the prediction and independent B6s response verifier. There are 86 passing tests, including 643 complete literal scaled H cases and 8,384 proper leaf subintervals. All bank inputs fit one terminal outer block; full-read outer dispatch is outside the constructed test.

At cut c=107, q=9,893 gives six differences, q=9,894 gives zero, q=9,938 gives five, and q=9,939 gives six. The strict trim threshold explains this discontinuity. The same cut alone does not determine survival.

Read in order:

1. [Scientific readout and exact formulas](../../docs/HSI_v2_B6t_Cut_Survival_Readout_20261027.md).
2. [Fixed protocol](../../docs/prereg/HSI_v2_B6t_Cut_Survival_v0.1.md).
3. [Run summary](../results/hsi_v2/historical_bridge/cut_survival_20261027/summary.json) and [conditional map](../results/hsi_v2/historical_bridge/cut_survival_20261027/cut_map.json).
4. [Separate verify summary](../results/hsi_v2/historical_bridge/cut_survival_20261027_verify/summary.json).

No new historical state, occurrence inventory, snapshot or full large H output was read/generated. B6s artifacts remain unchanged. Next: Grace for one combined bounded review; no historical search follows automatically.
