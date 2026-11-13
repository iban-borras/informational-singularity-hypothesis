# B6cn A — exact structural equivalence certificate

2026-11-03. Completed, internally reviewed under the existing waiver; no external audit PASS.

All six Q2/copy1 blocks admit exactly five classes under the fixed criterion: equal full structural path and identical informative-pair adjacency against every saved slot, including fixed non-donors. The same 45–54 donor slots per block can be represented by a 5×8 integer class/content table. Counts preserve all forty anti/aligned bins, and thus all twenty inventory denominators, for every compatible assignment. Any counterexample has a canonical representative with identical bins and certificate-coverage requirements.

| Bank | Depth | Donors | Classes | Slot/content entries → class/content entries |
|---|---|---:|---:|---:|
| old | B22 | 49 | 5 | 392 → 40 |
| old | B23 | 51 | 5 | 408 → 40 |
| old | B24 | 54 | 5 | 432 → 40 |
| new | B22 | 49 | 5 | 392 → 40 |
| new | B23 | 45 | 5 | 360 → 40 |
| new | B24 | 50 | 5 | 400 → 40 |

Five full paths suffice in these domains after checking all adjacencies. Reach alone does not: two paths have reach zero, two have reach one, and one has reach two. This is not a general path-only grouping rule or a claim of all graph symmetries being identified.

The checker verifies 54,978 adjacency entries, all 7,273 donor pairs and 240 exact bin polynomials from 544,040 physical-pair coefficient visits. All bins have one quadratic term, coefficient one; fixed-slot interactions add 0/1/1/0/0/5 linear terms respectively. No constant term occurs here. Canonical and original physical recounts agree. The checker shares frozen metadata, weights and inventories, and is independent of the producer's grouping/polynomial routines; no new global source certification is claimed.

93 tests (33 new) pass; 223 code identities, 220 predecessor identities intact. Run: 5.235 s, 120.38 MiB sampled peak RSS, one worker; five files / 286,386 bytes. No solver call, new candidate/source/certificate or global P/H execution. Synthetic regression tests remain separate from historical searches.

The reduction from 360–432 assignment entries to forty count entries is exact. It is not a reduction factor for total MILP variables, total admissible assignments or runtime. Original orbit sizes respect repeated literal contents; all quotient tables were not counted and uniform tables would not define a uniform physical null.

Counterexample existence remains open. B6ck/B6cl's lower bound of four changed physical slots and B6cm's six inconclusive searches remain unchanged. Proposed next step: bounded search over the certified count tables, followed by an exact physical lift/recount of any candidate. No such search is authorized or executed by B6cn A. B6ac remains open; manuscript unchanged. Next: Iban.

- [Canonical scientific readout](../../docs/HSI_v2_B6cn_Structural_Equivalence_Readout_20261103.md)
- [Mathematical lemma](../../docs/HSI_v2_B6cn_Structural_Equivalence_Lemma_20261103.md)
- [Run manifest](../results/hsi_v2/structural_equivalence/B22_B23_B24_copy1_equivalence_20261103/manifest.json)
- [Readout notes](../results/hsi_v2/structural_equivalence/readout_20261103/readout_notes.json)
- [Additive package](../results/hsi_v2/structural_equivalence/readout_20261103/package_index.json)
