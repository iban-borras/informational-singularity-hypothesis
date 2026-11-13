# B6z live findings — bounded symbolic state cost

2026-10-27. Fixed bank executed and internally verified; one combined Grace review pending.

Canonical readout: `docs/HSI_v2_B6z_Symbolic_Cost_Readout_20261027.md`, SHA-256 `7CCA859994C52162A26E794CB3A1D1453921CBAB614E460DB23D7EED698ED13A`.

- Unchanged B6y predictor/codec, 72 configurations, two passes, 144 fresh-worker transitions. All 116 complete principal symbolic-formula/trace checks and 620 small pointwise literal checks pass. 103 tests pass, 24 new.
- Partial-support family: 4–64 logical variables, half active, one half-zero block, 1–8 copies, contiguous or scattered IDs. These two ID encodings represent the same physical compatible class. All active assignments are allowed; count constraints add no predictive gain in this family. Two full-support falsifiers force zero.
- Known controls are matched structural baselines, not same-information predictors. All-one is not an admissible completion of full-support falsifiers. Known controls deduplicated by physical length q.
- Main H2 known context costs 21,196 bytes. Uncertain H2 overhead 22–326 bytes. At 32 active variables: contiguous 21,221 B (overhead 25); scattered 21,522 B (overhead 326). Range-label sensitivity is a codec effect, not an intrinsic information lower bound.
- Ten fixed N/order groups have identical COMPLETE H2 contexts across K=1,2,4,8; not merely equal sizes. Initial/intermediate costs rise modestly. No arbitrary-copy or arbitrary-history guarantee.
- Maximum payload/wire 21,522 / 43,097 B, reachable/temporary nodes 1,593 / 3,615. 23 bound execution/test files total 171,176 B; chart generator is separate.
- Prepare/evaluate 65.516 / 6.188 seconds; maximum sampled/conservative aggregate RSS 62,111,744 B. 216 outer blocks / 4,846 chunks, 4,630 positive trims and 216 first chunks. No short noninitial no-trim case in this bank.

Manifests: `results/hsi_v2/symbolic_cost/synthetic_20261027/manifest.json` (`6573F27D8B90ED9C023359F6530FC9EFF7A5658F05DEC9B34018BE3576D02BA8`), and `synthetic_20261027_evaluation/manifest.json` (`5734BC6639CAE4E1DCA87D185D35007BEE6D0DEE52E6CF5B762FBB4759965BAD`). There are 146 / 2 manifest artifacts. Readout folder contains numeric reconciliation, PNG/PDF plot, exact figure data and review package index.

All 56/38/40 B6y/B6x/B6v package entries preserved. No historical reads/search, B24 generation, model/default changes, manuscript or Level 0 edits. This supports proposing a separately authorized one-case historical feasibility check after review; it does not certify arbitrary historical representability. One constraint block and one uncertain final position limit generality. No asymptotic law, general compression or physical/fractal claim. Fixed stop reached. Next: Grace.
