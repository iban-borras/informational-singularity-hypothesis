# B6am first two-pass divergence

2026-10-31. Completed retrospective diagnostic of the B6al baseline/interior pair under O and S. Four two-pass cells and two fixed-dispatch pass-2 counterfactuals, all separately replayed. Internal validation under the standing Grace waiver.

[Scientific readout](../../docs/HSI_v2_B6am_First_Divergence_Readout_20261031.md).

- First-pass totals and D1 match, but chunks 10/184 change by +6184/−6184 bits and +8738/−8738 characters. Four join landmarks have output-coordinate shifts 0, +8738, +8738, 0 under both policies. Counts cancel while internal positions change.
- Second-pass bit accounting: O = 142 whole-prune + 680 partition/overlap + 1065 fewer trimmed bits = 1887. S = 142 + 1436 + 526 = 2104. Removed character counts match; removed bit counts do not. Partition term includes overlap and leaf fragmentation, not a unique causal effect.
- Applying baseline pass-2 dispatch to the same control input leaves +683 bits (O) / +822 (S). Selecting the control's actual dispatch adds +1204 / +1282, respectively. These are conditional contrasts along one intervention path, not universal causal shares.
- Before pass 2, O has 136 shared endpoints and 317 exclusive to each input; 125 shared masks and 96 depths differ. S has 29 shared endpoints and 426 exclusive per input; 19 masks and 17 depths differ. Ordinal-matched changed chunks are not necessarily the same ancestral material.
- Post-hoc arithmetic on preregistered join certificates: baseline leaves of 85/127 bits reduce by 210 bits; control leaf of 69 reduces by 68. Difference 142 matches the whole-prune net balance under both policies. Zero unexplained net balance does not certify identical untracked regions or exclude compensating changes elsewhere.
- Six pre-run tests (750 two-engine/literal pass comparisons) and four readout corruption tests passed; 10443 real-output integer equalities checked. Main run 145.531 s / 1127858176-byte sampled peak RSS / one worker / 18169893 output bytes. No full new B24 binaries, new cohorts or higher iterations. No historical retry.

Run manifest: `results/hsi_v2/first_divergence/B23_interior_two_passes_20261031/manifest.json`, SHA-256 `5EEFD0E29D3B98BB080942D31255D680CE12C746E01D6032FC078D8BAF60C0D4`.

Readout/figure/join balance: `results/hsi_v2/first_divergence/readout_20261031/`, manifest SHA-256 `5D020B2F30FD3AC7C123A6EF86032E7F4CD84AFFC3515D92EB6E6C182E2DB901`. Delivery package binds the previous 90-entry B6al package and new artifacts; old artifacts remain immutable.

Recommended next question: can a bounded profile of transformed block lengths, cumulative coordinate shifts and join context predict useful aggregate responses with measured error/cost and a separate evaluation? No autonomous closure or approximate predictive performance established. No chaos necessity, fractality, HSI specificity or physical-emergence claim. B6ac remains open. No next study launched. Next: Iban.
