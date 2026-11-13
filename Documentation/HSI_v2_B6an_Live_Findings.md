# B6an live findings — conditional block-profile prediction

2026-10-31. Complete; internally validated under Iban's Grace waiver. Canonical readout: [B6an scientific readout](../../docs/HSI_v2_B6an_Block_Profile_Prediction_Readout_20261031.md).

- Sixteen source-only swaps on one known B23: eight calibration and eight evaluation, two policies each. Exact inventory and full initial D1 preserved. Disjoint selected cohort supports, shared ancestor; accepted controls reuse seven/eleven windows, respectively. No independent-history claim.
- Target is H2 control-minus-baseline bits conditional on observed H1. Models frozen on 16 calibration rows; each of 16 evaluation forecasts saved before either target engine. No refit, replacement or evaluation tuning.
- Primary P32 fails both predeclared gates. Overall MAE: Z 1259.50, C 1059.59, G 1213.30, E 829.40, J 832.81, P8 790.98, P32 919.61, shuffled Ps32 977.47 bits. P32 is 10.88% worse than E; only 5.92% better than Ps32. E is a numerical cut projection, not full D1. P8 remains secondary, not a promoted winner.
- Policy matters: E MAE O/S = 543.74/1115.05, versus C 1183.44/935.75; improvement is not policy-uniform. P32 O/S = 661.09/1178.13.
- Post-hoc fixed-prediction deletion: e00 (both policies) contributes 80.38% of E's net error reduction vs zero. Without e00, C MAE 756.56 beats E 803.34, P8 775.66 and P32 809.11 (all other expanded models also worse). This is sensitivity, not a revised result or cross-validation; all cases remain in primary scores.
- Conditional feature acquisition is cheaper than H2 on Graph: 14.375 s vs 145.013 s for evaluation. Source + H1 + features = 335.252 s. Inference recorded 0.0 s is below the clock's 15.625 ms resolution, not zero cost. Models 3953 bytes; P32 vector 163–231 bytes; acquired full cut descriptors 505772–510287 bytes. No autonomous reduced-state claim.
- 15 pre-run tests plus 13 readout tests; 750 literal/Graph/Rope pass comparisons, 52632 integer equalities and 16 forecast-order/model checks. All 34 cells replayed. Internal review only, no external audit. Development fixture failures preserved and corrected; active producer unchanged.
- Main run 1433.484 s, sampled peak RSS 1188302848 bytes, 24956936 output bytes, one worker. No full new B24 binary or higher iteration.

Run: `results/hsi_v2/block_profile_prediction/B23_two_cohorts_20261031/manifest.json`, SHA-256 `CCC0B1208F5F4775D79317C18E66E49C06682D9AC985009736D1739C9FD80061`.

Readout: `results/hsi_v2/block_profile_prediction/readout_20261031/manifest.json`, SHA-256 `C63C882BD658D15862C6DA53DE7AFE7CB04F703EE075F0EEFCDD9357575DE8AE`. `deletion_sensitivity.json` is a separately bound post-hoc addition; delivery index covers it, the readout, tests and prior package.

Recommended next question: do fixed E/P8 candidates transfer across new input-selected intervention families with gains distributed across controls/policies, rather than concentrated in one large response? Do not expand P32 resolution now. No robust aggregate law, inevitable chaos, fractal dimension or HSI specificity established; more bits, descriptor richness and dimension remain distinct. B6ac open. No next run launched. Next: Iban.
