# B6ac — One known historical H horizon

Date: 2026-10-28. **Predictor completed; reference stopped at its node cap. Full historical verification remains open.** Internal checks under Iban's current external-consultation waiver; no Grace PASS.

Canonical [readout](../../docs/HSI_v2_B6ac_Known_Historical_Update_Readout_20261028.md), [protocol](../../docs/prereg/HSI_v2_B6ac_Known_Historical_Update_v0.1.md), [scientific refocus proposal](../../docs/HSI_v2_Post_B6ac_Scientific_Refocus_20261028.md), and `results/hsi_v2/known_historical_update/B23_h1_20261028/`.

- The certified B6ab known context is admitted under an explicit stage configuration: 4 MiB state, 500,000 nodes, 16 MiB transport, 30 seconds per worker, 512 MiB sampled aggregate RSS. Original algorithms/files/defaults remain unchanged; process-local byte/node values restore after use.
- Symbolic worker completes one H in 8.609 reported seconds, with 340,199 temporary nodes. Input/output state bytes 2,638,790 → 2,859,926; reachable nodes 165,369 → 179,668. Produced output represents 111,543,940,787 characters / 109,274,177,573 bits; these describe the saved producer output, not a fully reference-verified H result.
- Reference worker stops after 7.703 seconds at the 500,000 temporary-node guard. It returns no complete output. Run outcome `resource-stop`; completed predictor/reference horizons 1/0. No historical `equality.json`, no claimed `known-h-update-verified`, no H2 or cap increase.
- Saved evidence reconciliation verifies syntax, identities, lengths and input cuts against B6ab: 12 outer / 514 inner ranges, 502 reported positive trims and contiguous producer output offsets. This does not replace full same-horizon output/trim verification.
- 149 tests pass (14 new), including 1,032 small literal/reference/schedule checks and fresh-worker configuration/isolation/transport boundaries. Whole stage 44.187 seconds, 328.625 MiB sampled/conservative aggregate peak RSS, one selected context load, at most one active worker.

The result establishes execution feasibility while leaving the complete reference contrast open. Iban's scientific concern is recorded: the next proposed direction is a bounded comparison across known exceptional classes and matched contexts/controls, using previously verified directed certificates and not treating this provisional output as ground truth. More repeated source volume is not automatically more independent evidence. No new historical access or broad census was performed. Next: Iban.
