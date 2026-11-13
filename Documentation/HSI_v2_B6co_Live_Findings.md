# B6co A — count-table searches return numerical infeasibility

2026-11-03. All six bounded searches completed. Internal review under the existing waiver; no external audit PASS.

All six certified 5×8 count-table models return numerical infeasibility (`status=2`, no candidate), without time limits or forced child timeouts. No historical physical witness was checked because none was proposed. No exact infeasibility or invariance certificate was obtained. Scientific status remains `search-inconclusive`, specifically numerical infeasibility rather than B6cm's timeouts.

| Bank | Depth | Total variables B6cm → B6co | Constraints B6cm → B6co | Child wall seconds |
|---|---|---:|---:|---:|
| old | B22 | 6,123 → 233 | 17,209 → 421 | 1.781 |
| old | B23 | 4,406 → 201 | 12,026 → 360 | 1.547 |
| old | B24 | 5,733 → 219 | 15,928 → 405 | 2.796 |
| new | B22 | 7,026 → 239 | 19,924 → 421 | 2.297 |
| new | B23 | 5,042 → 209 | 14,068 → 363 | 2.047 |
| new | B24 | 5,938 → 216 | 16,649 → 379 | 2.594 |

Same six Q2/copy1 domains, twenty inventory denominators, literal multiplicities, donor slots and fixed participants. The B6cn equivalences were rechecked before compilation. Integer products use exact binary expansion and bounded bit/count gates. Every original table satisfies all base constraints and violates only the requested association-change disjunction. Objective zero; one seed/thread/call per cell. The complete MILP includes auxiliaries beyond the forty count variables.

95 tests (33 new) pass; 226 code identities, 223 predecessor identities unchanged. Run: 19.422 s, 172.43 MiB sampled aggregate parent/child peak RSS, 28 files / 314,324 bytes. SciPy 1.15.0 / NumPy 1.26.4, 100 solver seconds and 50,000 nodes per cell, 120-second child wall limit; 900 s / 4 GiB / 128 MiB globally. All raw solver replies and option-forwarding warnings are retained. Node counts are unreported, not asserted zero.

The observed operational reduction is substantial versus B6cm's 621.344-second run, but is not a repeated performance benchmark. Exact model equivalence and numerical infeasibility are separate claims. The latter suggests, without proving, that the fixed margins and twenty denominators may already fix the orientation bins. It does not show that only one table is feasible or that all larger physical permutations are invariant.

Next proposal: an exact certificate from the same frozen margins and polynomials, independently checkable without trusting the solver's negative answer. If invariance is certified, it may show that this control conditions too tightly to vary the target association; it would not establish special organization of the historical source. No certificate-search phase or relaxed control has been executed.

B6ck/B6cl's four-slot lower bound and B6cn's exact quotient remain unchanged. No new null, peak score, source, group certificate, global treated word or P/H evolution. B6ac remains open; manuscript unchanged. Next: Iban.

- [Canonical readout](../../docs/HSI_v2_B6co_Count_Table_Search_Readout_20261103.md)
- [Contract](../../docs/prereg/HSI_v2_B6co_Count_Table_Search_v0.1.md)
- [Run manifest](../results/hsi_v2/count_table_search/B22_B23_B24_copy1_count_tables_20261103/manifest.json)
- [Readout notes](../results/hsi_v2/count_table_search/readout_20261103/readout_notes.json)
- [Additive package](../results/hsi_v2/count_table_search/readout_20261103/package_index.json)
