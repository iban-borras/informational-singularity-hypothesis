# B6ao live findings — replication stopped at source feasibility

2026-10-31. Status **bounded-feasibility-stop**, verified. [Canonical readout](../../docs/HSI_v2_B6ao_Fixed_Predictor_Robustness_Readout_20261031.md). Internal validation under Grace waiver; no external audit.

- Frozen B6an E/P8 replication did not reach new responses. Zero historical H1/H2 control/reference cells, zero fit, zero new scores. Previous B6an evidence unchanged.
- Fixed 64-window source sample contains eight zero-parenthesis-delta windows. Two zero-delta families x three disjoint swaps require twelve distinct zero-delta windows. This is impossible regardless of greedy ordering, even before distance/D1 constraints.
- Eligible pairs near-zero/near-nonzero/far-zero/far-nonzero: 9/61/13/110. One control per family passed exact inventory and complete initial D1 under O/S; selector stopped at the second round's near-zero quota. Pair counts do not equal disjoint intervention capacity.
- All model bytes unchanged: SHA-256 `F359890399716A488685022CC763B016D0F4FBB82D484CB736800183148AE21B`. No budget expansion, substitute selector, response peeking or model revision.
- 20 pre-run tests (including 750 inherited literal/Graph/Rope comparisons) and seven readout tests pass. These tests are not evidence that the 24 planned historical responses ran. Main outputs 62728 bytes. Last progress event ~68.6 s/~298 MiB sampled peak; final elapsed/peak absent from feasibility summary, not claimed exact.

Proposed correction: two distance families, six swaps each, delta retained as a recorded attribute rather than mandatory zero/nonzero quota. Same twelve-control goal and frozen models. A post-hoc metadata-only diagnostic on the saved inventory finds 70 near/123 far eligible pairs and twelve provisional pairs using 24 distinct windows. Full prefix/D1 admission remains unverified for those pairs; no replacement run launched.

Run manifest: `results/hsi_v2/fixed_predictor_robustness/B23_four_families_20261031/manifest.json`, SHA-256 `1F78A1A326741570E155A0381695FA601A1811B3CA05C4BCBD1DDCCA74F0B4A7`.

Readout manifest: `results/hsi_v2/fixed_predictor_robustness/readout_20261031/manifest.json`, SHA-256 `361211113EF112ECDC2F863B26FBA7B6CEEE80B2B386ADC541D651047B7FC4CA`. `support_capacity_diagnostic.json` separately binds the recommendation's metadata-only calculation; delivery index covers it and unchanged prior artifacts.

This is a failed sampling quota, not a negative E/P8 prediction result, chaos inference or HSI conclusion. B6ac stays open. Scientific replication remains pending. Next: Iban.
