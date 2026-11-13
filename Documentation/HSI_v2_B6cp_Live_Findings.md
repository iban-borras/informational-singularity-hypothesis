# B6cp A — exact invariance and unique count tables in all six cells

2026-11-03. Complete integer certificates with a separate checker. Internal review under the existing waiver, no external audit PASS.

All six fixed Q2/copy1 domains have exactly one feasible 5×8 class/content table under the literal margins and twenty inventory denominators: the original table. Consequently all forty orientation bins are invariant under every compatible physical reassignment represented by B6cn. Counterexample existence is now resolved negatively in these domains, independently of the numerical B6co replies.

| Bank | Depth | Nodes | Bound steps | Splits | Contradiction leaves | Invariant leaves |
|---|---|---:|---:|---:|---:|---:|
| old | B22 | 3 | 111 | 1 | 1 | 1 |
| old | B23 | 1 | 65 | 0 | 0 | 1 |
| old | B24 | 3 | 141 | 1 | 1 | 1 |
| new | B22 | 5 | 178 | 2 | 2 | 1 |
| new | B23 | 1 | 94 | 0 | 0 | 1 |
| new | B24 | 1 | 75 | 0 | 0 | 1 |

Fourteen nodes and 664 exact bound steps; four splits, four contradictory leaves, six invariant leaves, maximum depth two. Every invariant leaf fixes all forty counts. Replaying the already verified paths identifies each singleton as its original table, establishing uniqueness as a corollary. This is not uniqueness of physical assignment: all original within-class literal orbits remain, with repetitions counted as in B6cn.

The producer derives necessary integer bounds. The checker independently reconstructs margins/polynomials and tests excluded slabs, full integer partitions, impossible or invariant leaves, and absence of orphan/pending/shared nodes. It does not call producer arithmetic or search routines. Original feasibility is checked to exclude vacuous invariance. Shared prior metadata and source polynomials are explicit; no independent global source recertification is claimed.

In the first cell, a rejected branch forces inventory 403 to require 2·y(1,6)=5. The checker covers y∈[0,2] (equation range 0..4) and y=3 (value 6). This illustrates the role of integrality. The equations cited by a proof are not a minimal or necessary constraint set; no ablation has been run.

104 tests (42 new) pass; 229 code identities, 226 predecessors unchanged. Run 37.532 s / 125.28 MiB sampled peak, one worker; producers total 2.873 s and 8,861 bound attempts. Twenty-two run files / 107,728 bytes. No numerical solver, retry, local/global ceiling, incomplete tree or historical witness. The six new certificates concern combinatorial invariance, not new source groups.

Scientific implication: the fixed margins plus twenty denominators already determine the class/content allocation, so this control cannot vary the association it was meant to challenge. Its negative result is not evidence of source-specific organization. Descriptive cross-iteration patterns are not refuted by this design diagnosis.

Proposed next step: bounded relaxation of denominator equalities while preserving tree structure, literal margins and repetitions, explicitly reporting support/denominator changes. No such follow-up is executed. B6co retains its historical numerical-only status; B6cp adds the exact proof. No broader-domain, universal, H-evolution or fractal conclusion. B6ac remains open; manuscript unchanged. Next: Iban.

- [Canonical readout](../../docs/HSI_v2_B6cp_Exact_Invariance_Readout_20261103.md)
- [Run manifest](../results/hsi_v2/exact_invariance/B22_B23_B24_copy1_integer_trees_20261103/manifest.json)
- [Readout notes and unique tables](../results/hsi_v2/exact_invariance/readout_20261103/readout_notes.json)
- [First-cell integer obstruction](../results/hsi_v2/exact_invariance/readout_20261103/first_cell_integer_obstruction.json)
- [Additive package](../results/hsi_v2/exact_invariance/readout_20261103/package_index.json)
