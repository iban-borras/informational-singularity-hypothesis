# B6r global H core response

Date: 2026-10-26. Status: directed execution and separate verification complete; Grace review pending.

The six B6q differences are erased at the first historical H pass for the fixed retained-B23 occurrence. The certificate covers the complete output in three fixed contexts: W and the two decay-frame embeddings '(' + W + u + ')1', u in {0,1}. Only one input chunk intersects D in each context; it contains the complete leaf, whose AND is zero for both actual and ideal words.

Equality at all later pure-H passes follows by determinism. This does not establish equality of the accumulating generator's snapshots: its stored W and initial-frame copies remain different, and later re-embeddings are untested. No historical cause, generality across other exceptions, statistical signature or fractal principle is claimed.

- [Scientific readout](../../docs/HSI_v2_B6r_Global_H_Core_Response_Readout_20261026.md)
- [Sufficient erasure lemma](../../docs/HSI_v2_B6r_Global_H_Erasure_Lemma_20261026.md)
- [Fixed protocol](../../docs/prereg/HSI_v2_B6r_Global_H_Directed_Certificate_v0.1.md)
- Producer: `hsi_v2_b_global_h_core_certificate.py --stage run`; independent range-cover replay: `--stage verify`.
- Run: `results/hsi_v2/historical_bridge/global_h_20261026/manifest.json` — `0CB194CE17AA480D3D5F44CD545EA6806046ECA3CEA8981E2540724D2D7C0B5D`.
- Verification: `results/hsi_v2/historical_bridge/global_h_20261026_verify_absolute/manifest.json` — `E27117A7C5C597D34370455EA4137C897DE2A1FC6686F84D63DC9D435C8C958A`.
- 68 directed tests pass, including 23 new tests; 1,920 exhaustive small pair/context/geometries and 480 randomized frame contexts.
- Run 2.422 s / 97,001,472 sampled RSS bytes; replay 1.734 s / 126,115,840 bytes. Zero SQLite, raw snapshot and B24-state reads; complete H outputs were not materialized.

Operational limitation: this version's verify stage requires an absolute `--run-dir`. The initial relative-path attempt stopped before navigation and is preserved in `global_h_20261026_verify`. Use fresh output directories; manifests contain exact commands and bindings. Old code and B6q artifacts remain unchanged.

Next: Grace for one combined bounded review, with one correction check limited to concrete findings.
