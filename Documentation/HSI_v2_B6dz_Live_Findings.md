# B6dz — local transport and changed context at H seams

2026-11-06. Canonical readout at workspace root:
`docs/HSI_v2_B6dz_Joint_Cohort_Readout_20261106.md`.

Fixed c0,h5 cohort in retained B22 F0→F1:193 input selectors,62 occupied,
131 empty.64 spatial strata supply56 sites;129 interior cut points supply6.
No flank/output screening or replacements. All62 sites lie in F0's inherited
base interval[1,32317132983). Only two source-context words occur,29/33 copies;
these are physical occurrences, not independent replicates.

All62 pass the conditional flank criterion. Complete P and c1,g0 transport:
56/56 single-chunk sites and3/6 cut-or-overlap sites. Of the remaining3, one
loses all parent endpoints and two retain c1 but change its global context.
There are no unresolved sites.59 original-stop images and61 parent images
are certified;365 endpoint images retained and29 trimmed.

The two changed contexts preserve the first two unique-maximum edges, but
the stop edge changes from(4,6,5,false) to(4,9,8,false). The new rank9 belongs
to the stop context, not the rank2 c1 parent. Their actual context spans are
[3838895237,3838983590) and[5845726120,5845802341) in F1,88353/76221chars.
Each crosses one H seam. The original opening survives; all images of its
original closing endpoint are trimmed, so a different closing endpoint pairs.
No original-stop/parent candidate crosses a seam: distinguish those intervals
from the newly certified actual contexts.

Full66-fragment H equals saved F1 exactly.11 synthetic tests pass, and a
separate checker validates literals, paths, ordered support and denominators.
Fresh postcheck rereads all62 source contexts,59 stop images,61 parent images,
61 actual contexts and365 retained endpoint symbols; compressed decoder and
historical endpoint primitives remain shared, explicitly.

Run: `results/hsi_v2/joint_cohort/B22_F0_F1_fixed_cohort_20261106/`.
All selectors, predictions, individual certificates and full aggregate retained.
`results/hsi_v2/joint_cohort/readout_numbers_20261106.json` records the complete
readout derivation and ancestral positions from saved artifacts.

Scope: one retained historical pass, one selected type and two ancestral
words. No population frequency, causal aggregate effect, universal/fractal
law or explanation of B22/B23/B24 diagonal counts. Prior B6dv/B6dr negatives
unchanged. Suggested next question: derive the new closing endpoint and rival
rank from seam boundary state; retrospective explanation first, then a new
prespecified contrast. No next experiment executed here.
