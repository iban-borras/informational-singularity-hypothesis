# B6fe — Balanced 19/12 trim collision certified

Canonical readout: ../../docs/HSI_v2_B6fe_Balanced_Trim_Collision_Readout_20261112.md.

Fixed synthetic F4 geometry, reproduced from B6fd hashes. H creates 0010101 = 001010|1 beside existing 1010100; both are maximal nonprimitive words of length 7 with 3 ones. The selected seam trims 12 locally reduced tokens although the source overlap reduces to 10. The first 10 are exact duplicate images of the preceding suffix; the extra 0) comes from outside the overlap. One deleted gap, 100(0010100), separates the selected identities in the no-trim word.

Restoring that complete 12-token gap while preserving the other 96 deletions breaks the first selected chain, preserves the second and removes all global nonprimitive collision classes. Actual, no-trim and restored outputs are all balanced. Individual and joint restoration records coincide: one intervention, not independent replication. This does not establish minimal-token necessity or the effect of restoring only 0), which remains the recommended next contrast. Full identity/provenance/restoration checker passed; internal audit only. No new historical payload, canonical grammar membership, marginal-preserving control or emergent-organization claim.
