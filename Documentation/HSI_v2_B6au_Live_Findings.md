# B6au A — Complete B22 reduction profile is feasible

Canonical: [scientific readout](../../docs/HSI_v2_B6au_Reduction_Profile_Readout_20261101.md). Completed 2026-11-01. Internal validation under standing Grace waiver.

Saved unwrapped B22 source, SHA-256 379EC2A89E3524C557B1BC3623D087395CB74AD9B0E46F5F0F12E60F5595318D. No H/frame/terminal bit, cuts or B accumulation. Exact global P profile: 27 reducing ranks, fixed-point probe 28; Graph/Rope agree on every rank's counts and L/W/Z. No censored tail. Initial bits 88092828216; terminal bits 460747, characters 462141, ones 208223. Total L=1134893769, W=89227261238, Z=36864796001. W includes intermediate child images, not disjoint original bits.

Pilot 13.140 s, peak sampled RSS 295952384 bytes (~282.2 MiB), main outputs 521749 bytes. Graph: import 0.515 s, reductions 6.016 s, case total 6.578 s, nodes 64985→519862. Rope: import 1.141 s, reductions 0.483 s, case total 1.656 s, nodes 64985→121701, sampled case peak 94187520 bytes. Single ordered measurement; no universal performance ranking or asymptotic extrapolation. Short zero times reflect clock resolution.

Compact profile 1308 bytes in both engines. Lossy aggregate descriptor, not a compression/reconstruction of the original word or an independently predicted future. Mathematical identity of global P, not HSI-specificity. Unary chains require L even with no bit loss. Fixed-point certification separates a complete profile from a pass-limit/resource-censored tail.

Four huge but highly shared synthetic cases agree with prior scaled structural-census expectations in both engines: flat, branched, unary32, blocked/fringe. They are semantic/cost controls, not calibrated scientific nulls. 18 tests pass (17 mathematical + one producer/telemetry smoke); 5461 exhaustive words, 128 random fixtures and deep/broken cases, 96-rank unary witness, corruption/censor/resource checks. Final saved-record reconciliation: 441 conditions. No external or fully independent audit claimed.

Recover `results/hsi_v2/reduction_profile/B22_global_cost_20261101/` and `readout_20261101/package_index.json`. Execution manifest SHA-256 4E68ECFD6C5874164452F5BA8F2AAADF647407B146E39752182A0FC98C1CBD31. Profile compact SHA-256 0B826794B4A5C3F6076DDAAC34C585867D48F91C9C07F33F5D601C6C57CD433B. All 651 prior B6at package entries preserved.

B23/B24 metadata only; no profile or measured scaling claim. Next proposed: sequential bounded B23 then B24 measurement under the same definitions, with normalization/control choices fixed before scientific comparison and inherited-copy dependence explicit. Visual early regularity is descriptive, without law/constant fits or fractality claims. No manuscript edit; B6ac open. Stop at readout. Next: Iban.
