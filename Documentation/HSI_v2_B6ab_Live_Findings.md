# B6ab — One exact local compaction pass

Date: 2026-10-28. Completed and internally verified; symbolic admission remains blocked. Iban selected A and dispensed with the current external consultation. No Grace PASS or independent audit is claimed.

Canonical [readout](../../docs/HSI_v2_B6ab_Local_Exact_Compaction_Readout_20261028.md), [protocol](../../docs/prereg/HSI_v2_B6ab_Local_Exact_Compaction_v0.1.md), and `results/hsi_v2/exact_context_compaction/B23_local_20261028/`.

- Fixed original/E/local comparison on the same retained B23, one new payload read. E is byte-identical to the original. One local pass certifies 22 left and 21 right associative reuses, preserving the entire known word.
- Reachable nodes: 165,505 → 165,369 (136 fewer, 0.08217%). Binary bytes: 1,489,577 → 1,488,353. Complete hypothetical HSISYM01 bytes: 2,640,956 → 2,638,790 (2,166 fewer, 0.08202%). Height 187 unchanged.
- A separate verifier checks every one of 165,505 source-node images in the saved local proof. Full input schedules coincide: 12 outer / 514 inner ranges. Output offsets and post-P trimming were not computed; no historical H or uncertain substitution occurred.
- E and local both fail unchanged admission at 100,000 temporary nodes. The complete cost counter additionally shows byte-budget failure; it does not construct an admitted over-cap state. Local hypothetical hexadecimal-plus-geometry envelope: 5,277,633 bytes, also above the existing worker's 1 MiB input cap.
- Proof arena: 165,373 nodes / 6,225,717 serialized proof bytes, charged separately from predictive state. Eleven run artifacts total 9,239,405 bytes excluding manifest.
- Final 135 tests (20 new), including 341 complete small words and 1,032 synthetic H/input-cut checks. Initial overstrong fixture assertion corrected before historical access; both JUnits retained. Run: 24.312 s, 369.14 MiB sampled peak RSS, one process. No historical failure, rerun or cap increase. Prior packages/code unchanged.

This pass is exact but insufficient, not a lower bound on possible compression. The known encoding cost now supports considering a separately bounded, explicit resource configuration for one known historical H update. State, arena, transport, RAM and transition time would all need declared budgets; none are changed here. Historical predictive benefit from correlations and physical/fractal claims remain unestablished. Next: Iban; no pending Grace prerequisite.
