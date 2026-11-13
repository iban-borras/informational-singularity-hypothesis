# B6cs — complete compatible family for the 60–412 relaxation

2026-11-03. Internal review under the existing dispensation; no external audit PASS.

**Exactly two supported 5×8 tables exist in old B22 Q2/copy 1 when denominator equalities 60 and 412 are released.** They are the original table and the B6cr witness table. Each represents exactly **1,376,900,891,527,569,408,000,000 distinct literal assignments**, giving physical cardinality shares **1/2 and 1/2**. The total is 2,753,801,783,055,138,816,000,000.

The domain retains the tree, literal margins and repetitions, fixed non-donor sites, eighteen denominator equalities and positive support for all twenty inventories: 49 donors among 90 stored sites, five structural classes and eight literal contents.

| Table | Inventory 60: bins; N; aligned fraction | Inventory 412: bins; N; aligned fraction | Physical share |
|---|---|---|---:|
| Original | [8,0]; 8; 0 | [4,3]; 7; 3/7 | 1/2 |
| Alternative | [0,2]; 2; 1 | [2,6]; 8; 3/4 | 1/2 |

All eighteen other bin pairs are unchanged. Bins are ordered anti-aligned/aligned. Only four table cells differ: class 0 transfers one unit from content 0 to 7, class 3 makes the reverse transfer. Indices are zero-based. The complete family therefore has the finite parametrization `Y0+t*(Y1-Y0)`, `t in {0,1}`, a post-enumeration corollary within this domain.

Physical multiplicity is `product_g n_g! / product_g,k Y[g,k]!`, distinguishing slots and identifying repeated equal literals. The class-0 multiplicity ratio is 1/2 and class-3 ratio is 2; they cancel. Equal table weights happen to agree with uniform literal-assignment cardinality here, not in general. Huge within-class multiplicity supplies only two measured observable profiles, not independent evidence or a source-generating law. No inferential p-value or peak score was computed.

The complete proof has 13 nodes, six splits, five contradiction leaves and two singleton table leaves; maximum depth four, 319 bound steps, 4,602 bound attempts. The separate checker reconstructs constraints and verifies all exclusions, partitions, table/leaf bijection and original-table inclusion. Factorial masses are checked by sequential binomial products. A canonical physical assignment for each table passes all forty raw-bin checks with 49 certified participants and no new certificates. These representatives change 35/31 slots because of within-class canonical ordering; these are not minimum intervention sizes. The original literal assignment belongs to the original table's orbit.

The historical run completed in **10.078 s / 132.51 MiB sampled peak RSS**, one worker; 10 files / 130,242 bytes. No resource ceiling, numerical solver, retry, new source query, group certificate or global H/P call. Limits remained 900 s/4 GiB/128 MiB globally and 600 s/20,000 nodes/200,000 steps/1,000,000 attempts/depth 256/10,000 tables for enumeration.

**130 tests passed: 53 new, 44 B6cr, 33 B6cn.** All 235 predecessor code identities remain unchanged within the 238-identity manifest. Complete physical-permutation fixtures include unequal table masses; partial catalogs cannot be normalized. The checker relies on stored metadata and prior structural certificates, without independently recertifying the global source.

Proposed next question: does the same 60–412 relaxation admit comparable families in old B23 and old B24, using each block's own original margins and retained denominators, with all twenty supports positive? No transfer, third relaxation or peak-null contrast has been executed. STOP at readout; B6ac remains open and manuscript unchanged. Next: Iban.

- [Canonical scientific readout](../../docs/HSI_v2_B6cs_Compatible_Assignment_Family_Readout_20261103.md)
- [Contract](../../docs/prereg/HSI_v2_B6cs_Compatible_Assignment_Family_v0.1.md)
- [Complete family](../results/hsi_v2/compatible_assignment_family/B22_old_copy1_60_412_family_20261103/family.json)
- [Run manifest](../results/hsi_v2/compatible_assignment_family/B22_old_copy1_60_412_family_20261103/manifest.json)
- [Readout manifest](../results/hsi_v2/compatible_assignment_family/readout_20261103/report_manifest.json)
- [Additive delivery index](../results/hsi_v2/compatible_assignment_family/readout_20261103/package_index.json)
