# B6v live findings — autonomous relational state

Date: 2026-10-27. Status: fixed bank completed and independently evaluated; Grace combined scientific review pending.

Canonical [scientific readout](../../docs/HSI_v2_B6v_Relational_State_Readout_20261027.md) and [protocol](../../docs/prereg/HSI_v2_B6v_Relational_State_v0.1.md).

Shared exact-cardinality blocks and online variable-range unions preserve correlations through copy, slice and AND. The isolated updater uses only its serialized state, geometry and horizon. Exact marginal predictions are checked against the separate literal/support oracle and complete small classes; the representation does not supply a general joint-feasibility solver.

- 685 configurations, three models, 2,055 model jobs, 3,562 configuration-horizons, maximum h=7.
- 480 complete tiny classes, 7,734 literal-union bit checks and 767 event checks; 56,062 bit marginals checked per relational model.
- 20 excess-ambiguity events removed (16 E targets plus 4 exhaustive-panel events); all 163 genuinely ambiguous events remain ambiguous. No structural, coverage or exact-marginal mismatch.
- Same-state predictions agree in all 1,213 initial-input groups across all models, ignoring timing only.
- Same-codec initial size versus lossless: 236 smaller / 400 equal / 49 larger. Final size: 43 / 400 / 242. Precision success does not imply general byte savings.
- 123 tests plus 91 subtests pass. Prepare/evaluate: 3.832 active seconds, 77,987,840 bytes aggregate sampled peak RSS, one worker.

At 1,024 bits/four wrappers with cut geometry (4096,64,8), the reduced relational descriptor is 163 bytes. The lossless descriptor is 10,378 bytes for alternating bits and 162 for grouped zeros/ones. Order, codec and retained initial constraints matter to cost.

Evidence: [prepare manifest](../results/hsi_v2/relational_state/synthetic_20261027/manifest.json), [evaluation summary](../results/hsi_v2/relational_state/synthetic_20261027_evaluation/summary.json), [evaluation manifest](../results/hsi_v2/relational_state/synthetic_20261027_evaluation/manifest.json), [numeric reconciliation](../results/hsi_v2/relational_state/readout_20261027/numeric_reconciliation.json).

No historical payload/occurrence/SQLite reads, snapshot generation, universal minimality, HSI-specific signature, physical geometry or fractal principle is established. The R1/R2 argument and implementation await Grace's combined review. Fixed stop rule reached; no automatic continuation.
