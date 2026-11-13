# B6fb — Fixed-schedule uniqueness theorem

A structural induction proves injectivity of (length, ones) for all maximal binary runs across all projected frames P^j F_n, at every finite depth, under one fixed terminal-zero schedule in the declared global-P construction. The containing catalog is {0,1,01}, A_k/B_k with k>=2, and the schedule-dependent R_m. The theorem covers primitive runs too; it excludes naked snapshots, arbitrary substrings, pooling schedules and hybrid H.

Finite falsification: 64 supplied six-decision schedules /32 effective prefixes, 1,728 literal-versus-structural comparisons, zero catalog misses or pooled within-schedule collisions. Negative scope controls certify distinct words at (14,5) across schedules and at (5,2) when adding a naked projected snapshot. The induction, not these finite checks, establishes all-depth scope. Internal review, not external/formal mechanized validation.

Canonical proof/readout: docs/HSI_v2_B6fb_Fixed_Schedule_Uniqueness_Proof_20261112.md and docs/HSI_v2_B6fb_Fixed_Schedule_Uniqueness_Readout_20261112.md. Results: results/hsi_v2/nonprimitive_uniqueness/. One preflight invocation failed before any validation/case; scientific producer/checker each ran once. Next question: precisely where hybrid cuts/joins break the global closure; not yet investigated here.
