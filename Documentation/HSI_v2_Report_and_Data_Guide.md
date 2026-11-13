# HSI v2 Report and Data Guide

B6df recovery (2026-11-05): [readout](../../docs/HSI_v2_B6df_Coefficient_Alignment_Readout_20261105.md), [findings](HSI_v2_B6df_Live_Findings.md), [package](../results/hsi_v2/coefficient_alignment/readout_20261105/package_index.json). **Shared donor–donor quadratic map in all six sources; seven fixed-site linear terms differ.** All constants zero; own row/column margins differ. 54 tests,197040 formal evaluations, internal approval and result validation. Uniform table law is conditional-reference arithmetic, not H. B6dg Q_DD continuation coherent; concrete code audit pending. No human pause solely for result; block20:49→22:49 continues. Next: Ariadna.


B6de recovery (2026-11-05): [readout](../../docs/HSI_v2_B6de_Support_Gate_Relaxation_Readout_20261105.md), [findings](HSI_v2_B6de_Live_Findings.md), [package](../results/hsi_v2/support_gate_relaxation/readout_20261105/package_index.json), [resources](../results/hsi_v2/support_gate_relaxation/delivery_resources_20261105.json). **No common one/two-gate peak erasure:** old retains all 210; new loses by selection for gate 251 and 19 pairs. Pair 194–195 already loses its peak by score omission and is excluded. Same retained 19/18-inventory score before/after each relaxation. 57 tests; 1260 exact contrasts; internal audit and result validation. No new draws; margins versus structural context remains open. Informative pause, no next experiment. Next: Iban.


B6dd recovery (2026-11-05): [readout](../../docs/HSI_v2_B6dd_Support_Conditioning_Readout_20261105.md), [findings](HSI_v2_B6dd_Live_Findings.md), [package](../results/hsi_v2/support_conditioning/readout_20261105/package_index.json). **The auxiliary own-support reference Q has no B23 peak in either bank; joint-support M does.** Q old49.2246→50.6642→50.9230%, new52.8109→54.0304→54.5260%. Exact M=Q+D: D supplies the negative B24−B23 flank while Q rises. Different descriptive estimands, no zero imputation or causal claim; Q is not S on incomplete attempts. Original B23 excess over M remains unexplained. 57 tests, internal audit and limited result validation; 1,966,080 saved bins checked, no new draws. 7.922 s /244.10MiB. Informative pause after B6dc/B6dd, no next run. Next: Iban.

B6dc recovery (2026-11-05): [readout](../../docs/HSI_v2_B6dc_Inventory_Peak_Decomposition_Readout_20261105.md), [findings](HSI_v2_B6dc_Live_Findings.md), [package](../results/hsi_v2/inventory_peak_decomposition/readout_20261105/package_index.json). **Eight common two-flank contributors, alongside bank-sensitive compensation.** Mean contribution signs agree in 16/20 inventories for B23−B22 and 12/20 for B24−B23. Exact reconstruction of all six saved means/originals and deviations; same complete-support cases. 52 tests, separate internal auditor APPROVE; 1,966,080 saved bins checked, no repeated physical recount or new draws. 4.578 s / 227.05 MiB. Own-support versus joint-support diagnostic next under bounded delegation, not a causal claim. Next: Ariadna.

B6db recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6db_Undirected_Bank_Replication_Readout_20261104.md), [live findings](HSI_v2_B6db_Live_Findings.md), [delivery](../results/hsi_v2/undirected_bank_replication/readout_20261104/package_index.json). **The second saved bank reproduces the B23 center peak, but not the original-deviation sign pattern.** New means 55.4770 / 61.5876 / 58.1933%; own-original percentiles 53.7713 / 95.8333 / 71.7949%. Deviations +1.0840 / +17.1505 / +4.0489 pp versus old negative/positive/negative. New support 411/384/273 out of 8,192 each; all losses retained. 983,040 new physical bins, 94 tests; 769.344 s / 145.76 MiB. Old reused, common inventory definitions and own margins; descriptive conditional references with shared history. Per-inventory decomposition of both peak flanks proposed only. Next: Iban.

B6da recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6da_Undirected_Depth_Comparison_Readout_20261104.md), [live findings](HSI_v2_B6da_Live_Findings.md), [delivery](../results/hsi_v2/undirected_depth_comparison/readout_20261104/package_index.json). **Compatible-reference means and medians also peak at B23.** Means B22/B23/B24: 52.7170 / 63.0779 / 54.5071%; originals: 31.0952 / 77.5000 / 48.5600%. Own-original empirical percentiles 3.4899 / 93.8224 / 27.4752%; support 745/259/404 out of 8,192 each. Original deviations sharpen the peak; descriptive balance, no causal decomposition or joint trajectory probability. B22/B24 newly sampled, B23 reused. 655,360 new physical bins, 100 tests; 465.328 s / 160.54 MiB. Second saved bank comparison proposed only. Next: Iban.

B6cz recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6cz_Undirected_Replication_Readout_20261104.md), [live findings](HSI_v2_B6cz_Live_Findings.md), [delivery](../results/hsi_v2/undirected_replication/readout_20261104/package_index.json). **Second fixed batch: 259/8,192 retain all twenty supports; 243/0/16 scores lie below/equal/above the 77.50% original.** Original empirical percentile 93.8224% versus 84.8485% in B6cy; median 63.1414%. Peak retained in 246/259 (94.9807%), removed in 13. General descriptive pattern persists, exact tail frequency revised; batches kept separate, no equivalence test or p-value. All 7,933 support losses retained. 327,680 physical bins, 100 tests; 304.203 s / 135.81 MiB. Corresponding B22/B24 contrast proposed only. Next: Iban.

B6cy recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6cy_Undirected_Redistributions_Readout_20261104.md), [live findings](HSI_v2_B6cy_Live_Findings.md), [delivery](../results/hsi_v2/undirected_redistributions/readout_20261104/package_index.json). **Only 33/1,024 fixed undirected physical redistributions preserve all twenty supports.** Among them, 28 scores are below the 77.50% original, none tie and five exceed it; conditional median 63.5333%. One removes the peak against original B24; 32/33 retain it. All support losses recorded, no top-up or deduplication. 40,960 physical bins verified; 115 tests; 41.172 s / 128.35 MiB. Descriptive conditional pilot, no p-value. A separate fixed 8,192-attempt pilot proposed only. Next: Iban.

B6cx recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6cx_Peak_Erasure_Feasibility_Readout_20261104.md), [live findings](HSI_v2_B6cx_Live_Findings.md), [delivery](../results/hsi_v2/peak_erasure_feasibility/readout_20261104/package_index.json). **Physically verified B23 reassignment lowers S from 77.50% to 47.0997%, below original B24 at 48.5600%.** Tree, own margins, repetitions and twenty supports preserved. Two directed table moves from the original; 228 evaluations. Nine ratios and ten denominators change, while 60/156/412 stay intact. 108 tests; 8.438 s / 126.23 MiB. Existence only, no frequency or H-trajectory claim. Undirected physical-redistribution pilot proposed only. Next: Iban.

B6cw recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6cw_Attainable_Peak_Range_Readout_20261104.md), [live findings](HSI_v2_B6cw_Live_Findings.md), [delivery](../results/hsi_v2/attainable_peak_range/readout_20261104/package_index.json). **The seventeen fixed inventory bin pairs alone force the B23 peak.** Exact family ranges: B22 31.0952–37.7024%, B23 77.5000–81.0714%, B24 43.5600–52.1314%. Even with the other three proportions freely varying, separation remains at least 27.1190/13.9400 pp. This restricted control cannot discriminate peak persistence. 74 tests; 1.547 s / 37.12 MiB. Broader B23 assignment feasibility proposed only. Next: Iban.

B6cv recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6cv_Triple_Assignment_Family_Readout_20261104.md), [live findings](HSI_v2_B6cv_Live_Findings.md), [delivery](../results/hsi_v2/triple_assignment_family/readout_20261104/package_index.json). **Complete 60–156–412 families: B22/B23/B24 have 2/2/5 tables.** Original-table physical shares 1/2, 1/2, 3/29; three added B24 tables carry 20/29. Restoring original N156 recovers the previous families and weights. All seventeen retained bin pairs stay fixed. 125 tests; 7.672 s / 126.68 MiB. Attainable-range check of the historical peak proposed only. Next: Iban.

B6cu recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6cu_Triple_Denominator_Feasibility_Readout_20261104.md), [live findings](HSI_v2_B6cu_Live_Findings.md), [delivery](../results/hsi_v2/triple_denominator_feasibility/readout_20261104/package_index.json). **Only adding 156 among eighteen extensions of 60–412 gives a supported B23 control.** Seventeen exact negatives, no inconclusive cases. Existing B22/B24 witnesses remain valid: minimum common release-set size is exactly three in these fixed domains. B23 changes N60/N156, retaining N412. 96 tests; 9.250 s / 125.56 MiB. Full triple families and physical weights proposed only. Next: Iban.

B6ct recovery (2026-11-04): [scientific readout](../../docs/HSI_v2_B6ct_Assignment_Family_Transfer_Readout_20261104.md), [live findings](HSI_v2_B6ct_Live_Findings.md), [delivery](../results/hsi_v2/assignment_family_transfer/readout_20261104/package_index.json). **Same 60–412 relaxation: B23 has only its original supported table; B24 has two tables with physical shares 1/3 and 2/3.** B22 had two equal-mass tables. B23 excluded singleton loses inventory 412. A useful common relaxation needs at least three denominators; sufficiency untested. 100 tests; 29.781 s / 124.43 MiB. Eighteen third-release extensions proposed only. Next: Iban.

B6cs recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cs_Compatible_Assignment_Family_Readout_20261103.md), [live findings](HSI_v2_B6cs_Live_Findings.md), [delivery](../results/hsi_v2/compatible_assignment_family/readout_20261103/package_index.json). **Exactly two supported tables for the old B22 60–412 relaxation, each with physical share 1/2.** Complete coverage and physical representatives verified; eighteen other bin pairs unchanged. Many literal permutations yield only two measured profiles, without an inferential null. 130 tests; 10.078 s / 132.51 MiB. Transfer of the same relaxation to old B23/B24 proposed only. Next: Iban.

B6cr recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cr_Pair_Denominator_Relaxation_Readout_20261103.md), [live findings](HSI_v2_B6cr_Live_Findings.md), [delivery](../results/hsi_v2/pair_denominator_relaxation/readout_20261103/package_index.json). **Only pair 60–412 among all 190 double removals permits a fully supported control in old B22.** Physical witness: aligned proportions 0→1 and 3/7→3/4; all other eighteen bins unchanged. 189 exact negative proofs, no inconclusive cases. Together with B6cq, minimum two changed denominators. 130 tests; 24.500 s / 129.22 MiB. The compatible family and its physical multiplicities remain to be characterized; no null or follow-up executed. Next: Iban.

B6cq recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cq_Denominator_Relaxation_Readout_20261103.md), [live findings](HSI_v2_B6cq_Live_Findings.md), [delivery](../results/hsi_v2/denominator_relaxation/readout_20261103/package_index.json). **All twenty individual denominator removals in old B22 retain the unique original 5×8 table.** Exact proofs: 110 nodes / 4,096 bound steps; no proportion, count or support change. Every equality is redundant given the other nineteen and the margins. Any different table must change at least two denominators; sufficiency is untested. 115 tests; 62.547 s / 126.81 MiB. Two-equality feasibility proposed only. Next: Iban.

B6cp recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cp_Exact_Invariance_Readout_20261103.md), [live findings](HSI_v2_B6cp_Live_Findings.md), [delivery](../results/hsi_v2/exact_invariance/readout_20261103/package_index.json). **Exact invariance certified in all six blocks; each has a unique feasible 5×8 count table, the original.** Fourteen proof nodes / 664 exact bound steps; separate checker, no numerical solver. Fixed margins plus twenty denominators already lock the association. 104 tests; 37.532 s / 125.28 MiB. No relaxed control executed; next proposal studies denominator constraints. Next: Iban.

B6co recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6co_Count_Table_Search_Readout_20261103.md), [live findings](HSI_v2_B6co_Live_Findings.md), [delivery](../results/hsi_v2/count_table_search/readout_20261103/package_index.json). **All six 5×8 count-table searches return numerical infeasibility, without candidates or timeouts; no exact invariance proof.** Same twenty denominators and literal multiplicities; exact integer-product formulation. 201–239 total variables, 95 tests; 19.422 s / 172.43 MiB aggregate RSS. No historical witness to verify. Exact-certificate follow-up proposed only. Next: Iban.

B6cn recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cn_Structural_Equivalence_Readout_20261103.md), [live findings](HSI_v2_B6cn_Live_Findings.md), [delivery](../results/hsi_v2/structural_equivalence/readout_20261103/package_index.json). **All six blocks reduce exactly to five structural classes: 360–432 slot/content entries become forty count entries per block.** All possible changes of the twenty inventory bins are preserved. 240 exact polynomials verified, 93 tests; 5.235 s / 120.38 MiB sampled RSS. No historical solver call; counterexample existence remains open. Count-table search proposed only. Next: Iban.

B6cm recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cm_Assignment_Counterexample_Readout_20261103.md), [live findings](HSI_v2_B6cm_Live_Findings.md), [delivery](../results/hsi_v2/assignment_counterexample/readout_20261103/package_index.json). **All six integer-model searches reach their 100 s limit without a candidate: scientifically inconclusive.** No historical witness check or invariance proof. Same physical donor domains, twenty pair totals and multiplicities; models and numeric replies retained. 91 tests, 621.344 s / 340.08 MiB aggregate RSS, one solver/thread. B6ck/B6cl finite lower bound unchanged. Exact structural-symmetry analysis proposed only. Next: Iban.

B6cl recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cl_Three_Cycle_Feasibility_Readout_20261103.md), [live findings](HSI_v2_B6cl_Live_Findings.md), [delivery](../results/hsi_v2/three_cycle_feasibility/readout_20261103/package_index.json). **No useful directed three-cycle among all 232,534 original-state trials, with the twenty pair totals fixed.** 7,900 identical-content trials; 172,261 alter a denominator; 52,373 reassign contents with unchanged bins, including 19,400 with three distinct contents. Together with B6ck, any useful permutation in this domain must change at least four structural slots; existence remains unproved. Two counters agree, 88 tests, 69.516 s / 133.25 MiB. Bounded mathematical identifiability analysis proposed only; no null distribution. Next: Iban.

B6ck recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6ck_Assignment_Control_Feasibility_Readout_20261103.md), [live findings](HSI_v2_B6ck_Live_Findings.md), [delivery](../results/hsi_v2/assignment_control_feasibility/readout_20261103/package_index.json). **No useful single transposition among all 7,273 original-state donor pairs in six Q2/copy1 cells.** 1,255 identical-content trials; 3,965 change inventory pair totals; 2,053 preserve all twenty totals and all assignment bins. Independent edge-update and type/interval counts agree; 76 tests, 4.797 s / 116.79 MiB. Larger joint moves untested; three-slot-cycle feasibility proposed only. No null distribution or peak score. Next: Iban.

B6cj recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cj_Inventory_Contributions_Readout_20261103.md), [live findings](HSI_v2_B6cj_Live_Findings.md), [figure](../results/hsi_v2/inventory_contributions/readout_20261103/figure/inventory_contributions.png), [delivery](../results/hsi_v2/inventory_contributions/readout_20261103/package_index.json). **Copy1 peaks have different inventory contributions: old individual peaks dominate; new monotone groups supply most rise/fall.** Equal-weight second-step cancellation 23.34% old / 58.95% new; own weights also move mass with constant q. All 20 inventories, 240 contributions, 12 balances, 54 sign cells verified; 74 tests, 26.922 s / 36.19 MiB. Admissible assignment-control feasibility proposed only. Next: Iban.

B6ci recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6ci_Q2_Assignment_Comparison_Readout_20261103.md), [live findings](HSI_v2_B6ci_Live_Findings.md), [figure](../results/hsi_v2/q2_assignment_comparison/readout_20261103/figure/q2_assignment_comparison.png), [delivery](../results/hsi_v2/q2_assignment_comparison/readout_20261103/package_index.json). **Twenty matched Q2 inventories: old bank peak/peak, new bank peak/valley under all three weights.** Old copy2 changes valley to peak when support shrinks 91 to 20. Copy1 aggregate peak persists, but only 9/20 old and 1/20 new individual inventories peak. 2,840 pairs verified; 83 tests; 3.406 s / 233.14 MiB. Per-inventory contribution analysis proposed only. Next: Iban.

B6ch recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6ch_Q2_Provenance_Feasibility_Readout_20261103_revision1.md), [live findings](HSI_v2_B6ch_Live_Findings_revision1.md), [delivery](../results/hsi_v2/q2_provenance_feasibility/readout_20261103/package_index_revision1.json). **Q2 cross-provenance feasibility verified: 20 inventories common to both banks, both copies and B22/B23/B24; 2,840 physical pairs.** Shared-bank support shrinks 43 to 20 for copy1 and 91 to 20 for copy2; all losses explicit. 63 tests, reused certificates, no new assignment score. Peak/valley comparison pending. Next: Iban.

B6cg recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cg_Second_Assignment_Bank_Readout_20261103.md), [live findings](HSI_v2_B6cg_Live_Findings.md), [figure](../results/hsi_v2/second_assignment_bank/readout_20261103/figure/second_assignment_bank.png), [delivery](../results/hsi_v2/second_assignment_bank/readout_20261103/package_index.json). **Second fixed bank verified: 920 shared inventories, 821 old lost, 939 new-only explicit.** Three of five matched-support block shapes agree under all weights, but all three reverse net B22-to-B24 sign. Q3/outside untested because shared support is empty; Q4 equal-weight shape already changes with support restriction. 2,291 new certificates, 656 tests, 826.312 s wall, 2,184.19 MiB sampled peak. Matching inventories also across Q2 provenances proposed only; no third bank. Next: Iban.

B6cf recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6cf_Assignment_Distributions_Readout_20261103.md), [live findings](HSI_v2_B6cf_Live_Findings.md), [figure](../results/hsi_v2/assignment_distributions/readout_20261103/figure/assignment_distributions.png), [delivery](../results/hsi_v2/assignment_distributions/readout_20261103/package_index.json). **All 1,741 conditional assignment distributions verified across B22/B23/B24; no single shared direction.** Three fixed weighting rules; four block mean trajectories preserve their shape, two depend on weighting. Q4/outside B23→B24: +1.198 pp equal, −1.937 pp common physical, −4.044 pp own physical. 636 tests; 8.625 s wall / 143.16 MiB sampled peak. Repetitions and copies dependent; no historical p-values. Second prefix-fixed bank selection proposed only. Next: Iban.

B6ce recovery (2026-11-03): [scientific readout](../../docs/HSI_v2_B6ce_Assignment_Distribution_Feasibility_Readout_20261103.md), [live findings](HSI_v2_B6ce_Live_Findings.md), [delivery](../results/hsi_v2/assignment_distribution_feasibility/readout_20261103/package_index.json). **Common-bank feasibility verified: 1,741 block signatures, 76,291 physical pairs and 2,589 certified groups.** 421 certificates reused; 2,168 completed in 15 bounded lots. 610 tests pass; 427.157 s wall time and 2,016.90 MiB sampled peak RSS. Copies and empty blocks explicit; repeated pairs are not independent. Assignment frequencies and association comparison remain proposed only. Next: Iban.

Global synthesis after B6cd (2026-11-03): [scientific recap](../../docs/HSI_v2_Global_Synthesis_after_B6cd_20261103.md), [recovery summary](HSI_v2_Global_Synthesis_after_B6cd.md), [documentary manifest](../results/hsi_v2/global_synthesis/after_B6cd_20261103/manifest.json). Read first for the original questions, robust finite results, assignment dependence and proposed next direction. B6ac remains open; B6ao bounded approximate success retained. No new experiment. Next: Iban.

B6bt recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bt_Conditional_Weight_Permutation_Readout_20261102.md), [live findings](HSI_v2_B6bt_Live_Findings.md), [figure](../results/hsi_v2/conditional_weight_permutation/readout_20261102/figure/conditional_distributions.png), [delivery](../results/hsi_v2/conditional_weight_permutation/readout_20261102/package_index.json). **Two exact B6bs-cohort reference laws complete: original W lower-tail mass25.7419%global and11.8056%within quarters.** Repetitions retained;823680/576equal-mass reach partitions. Exact negative-gap accounting45.54%between-quarter and54.46%within-quarter residual, not causal.253tests/210checks plus4564bin frequencies independently matched;5.562s/~36MiB. Retrospective conditional positions, no historical HSI p-values or extreme-cohort finding. Wider prefix-fixed cohort replication proposed only. Next: Iban.

B6bs recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bs_Historical_Weight_Cohort_Readout_20261102.md), [live findings](HSI_v2_B6bs_Live_Findings.md), [figure](../results/hsi_v2/historical_weight_cohort/readout_20261102/figure_revision2/fixed_cohort.png), [delivery](../results/hsi_v2/historical_weight_cohort/readout_20261102/package_index.json). **Fixed B22 cohort complete:16targets/four per quarter;five joint redistributions preserve all12full Graph/Rope profiles.** Local weight–reach association changes sign; algebraic range−0.56546..+0.76172,original−0.15789. Global rank2intrinsic effect≤9.63e−8;global sign stays negative.231tests/5635checks,exact whole words/literal contexts,145.172s/~364MiB. Saved nonrandom pools and repeated contents; no calibrated null or lineage independence. Proposed only:explicit conditional permutation distribution. Next: Iban.

B6br recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6br_Historical_Weight_Exchange_Readout_20261102.md), [live findings](HSI_v2_B6br_Live_Findings.md), [figure](../results/hsi_v2/historical_weight_exchange/readout_20261102/figure/one_exchange.png), [delivery](../results/hsi_v2/historical_weight_exchange/readout_20261102/package_index.json). **One frozen B22 exchange executed: all four full Graph/Rope profiles identical across27ranks; measured weighted numerators+8/+3.** Both joint assemblies agree; only2/1181cells change W/Z, all unweighted reaches fixed.213tests/1592checks; independent exact whole-word permutation and literal original/treated parents.59.015s/~128MiB. Early-prefix mechanism witness, tiny aggregate change and no historical sign reversal. Diverse compatible controls proposed only. Next: Iban.

B6bq recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bq_Historical_Weight_Vectors_Readout_20261102.md), [live findings](HSI_v2_B6bq_Live_Findings.md), [delivery](../results/hsi_v2/historical_weight_vectors/readout_20261102/package_index.json). **Ordered-gap B22 pair certified: rank2/bottom1/subordinate/d1/q0 matched; W15/7, Z5/2, global R0/1.** First10/11,885saved candidates; early-prefix witness, not population coverage or large-scale emergence. Conditional exchange predicts +8/+3 weighted numerators with identical full count profiles; historical exchange not executed.202tests/1,559checks, independent literal positive certificate;2.938s/~113MiB. Proposed only: execute this pair and verify conservation. Next: Iban.

B6bp recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bp_Historical_Weight_Pair_Readout_20261102.md), [live findings](HSI_v2_B6bp_Live_Findings.md), [delivery](../results/hsi_v2/historical_weight_pair/readout_20261102/package_index.json). **All 11,885 saved B22 candidates fail the single-direct-bit-run gate; no matched pair prepared.** Complete bounded pool, not full-source coverage. Zero global-reach queries, pair trials or swaps.188tests/13,416checks; exclusions not independently reimplemented.25.062s/~176MiB. Proposed only: ordered vectors of direct-bit gaps with children/order preserved, in the same pool. No automatic next stage. Next: Iban.

B6bo recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bo_Joint_Weight_Controls_Readout_20261102.md), [live findings](HSI_v2_B6bo_Live_Findings.md), [delivery](../results/hsi_v2/joint_weight_controls/readout_20261102/package_index.json). **Fixed-tree synthetic controls complete: all 15 families admit negative/zero/positive within-rank weight-reach association with identical trees, ranks, individual weight inventories and full P count profiles.** Each120-case family gives57/6/57 signs; this is exact enumeration, not a historical null or probability.177tests/34,417checks; independent literal replay plus two compressed assemblies.7.297s/~51MiB; no historical decoding/intervention or B25. Generic structural necessity refuted under these invariants; HSI specificity remains untested. Next: Iban.

B6bn recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bn_Joint_Weight_Growth_Readout_20261102.md), [live findings](HSI_v2_B6bn_Live_Findings.md), [delivery](../results/hsi_v2/joint_weight_growth_b24/readout_20261102/package_index.json). **B24 complete: 2,719 joint cells; 99.23199% of target mean-W increase is the fixed within-common-category accounting term.** Mean W across B22/B23/B24: 91.653/97.276/103.053. Protected intrinsic remainder meanW=121.529273; negative within-rank W/reach association at internal ranks2..23, equality24..25, with full-domain tail inversions reported. 158 tests/38,715 checks; 13.766s/~372MiB. Shared parser, distinct assemblies; copied identities keep W/Z, no causal or independent-information claim. B6bn complete; no next stage running. Next: Iban.

B6bm recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bm_Joint_Weight_Growth_Readout_20261102.md), [live findings](HSI_v2_B6bm_Live_Findings.md), [delivery](../results/hsi_v2/joint_weight_growth/readout_20261102/package_index.json). **B23 complete:1729 joint cells;99.5337% of target mean-W increase is the frozen within-common-category accounting term.** Protected intrinsic remainder meanW115.355786;all joint copy identities and signed boundary balances verified.151tests/24821checks;3.265s/~127MiB. Same two assemblies share parser;copied identities keep W/Z,no causal or independent-information claim. B24 proposed only. Next:Iban.

B6bl recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bl_Joint_Weights_Readout_20261102.md), [live findings](HSI_v2_B6bl_Live_Findings.md), [delivery](../results/hsi_v2/joint_chain_weights/readout_20261102/package_index.json). **B22 joint totals feasible:1181 bottom/rank/reach/stop cells;two complete assemblies agree.** At ranks2..16 (99.999931% of targets),W weighting lowers upward mean reach. Aggregate full-chain span increases because rank mixture outweighs a negative within-rank contribution.142tests/1511checks;3.062s/~59MiB. Shared forest/parser,independent literal fixtures;no individual weight distribution,causality or interiteration growth claim. B23 proposed only. Next:Iban.

B6bk recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bk_Propagation_Distributions_Readout_20261102.md), [live findings](HSI_v2_B6bk_Live_Findings.md), [delivery](../results/hsi_v2/propagation_distributions/readout_20261102/package_index.json). **Saved B22/B23/B24 reach stays near 0.618 while context-boundary targets and mean W grow.** Both conditional reach means decline; changed mixture preserves the global mean. All-finite mean W=78.622/83.846/89.223; two-copy remainder=100.752/106.623. No joint weight/reach identification or full boundary-reach subtraction.125tests/239new checks,542legacy reconciliations;1.000s/~40MiB. Structural conditional reach,not measured population response;no new census/P/H or universal claim. Next:Iban.

B6bj recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bj_Global_Pair_Interventions_Readout_20261102.md), [live findings](HSI_v2_B6bj_Live_Findings.md), [delivery](../results/hsi_v2/global_pair_interventions/readout_20261102/package_index.json). **Four B22 swaps verify M=1/0/2/0;D=2/0/2/0 and equal unique-arm TV=1/1134893769.** All five full Graph/Rope profiles agree;exact word permutations and30ancestor records verified separately. Continuing rank3 has ΔL0 but ΔW+24/ΔZ+11;weighted profiles retain a cancelled-count effect.112tests/232checks;62.500s/~145MiB. Within-pair matching only;generic finite mechanism,no H or next study running. Next:Iban.

B6bi recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bi_Continuing_Global_Pair_Readout_20261102.md), [live findings](HSI_v2_B6bi_Live_Findings.md), [delivery](../results/hsi_v2/continuing_global_pair/readout_20261102/package_index.json). **Second B22 witness admitted: same193char rank2 target and redundant occurrence; unique parent3 is sole maximum of upper4.** Common rank1 donor outside upper,equal A=10,moved400chars;old A5 control preserved.726/5317 frozen unique representatives pass continuation filter,not population prevalence.105tests/146checks;2.562s/~246MiB. Conditional2vs0 ancestor changes,not measured;no swaps. Next:Iban.

B6bh recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bh_Matched_Global_Pair_Readout_20261102.md), [live findings](HSI_v2_B6bh_Live_Findings.md), [delivery](../results/hsi_v2/matched_global_pair/readout_20261102/package_index.json). **One B22 matched unique/redundant pair admitted:193char rank2 targets,rank3 parents,common rank1 donor,equal A=5.** Complete389 rare parents,bounded other pools;source-directed certificate passes157checks,95tests.24.375s/~147MiB. Posthoc rank gaps11/7 imply immediate absorption above the parent;no swap or response measured. Proposed only:matched continuation above parent. Next: Iban.

B6bg recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bg_Compressed_Chains_Readout_20261102.md), [live findings](HSI_v2_B6bg_Live_Findings.md), [delivery](../results/hsi_v2/compressed_chains/readout_20261102/package_index.json). **All B22/B23/B24 compressed chain censuses complete in24.187s/~370MiB.** Redundant-max parents842/8039/52473; tied-stop remainders13543/78091 after two direct copies. Full length shape remains close;context limits and tied stops grow. Prior Graph/Rope L/W/Z and full fixed-crop literal census agree;new global histograms from one algorithm.101tests/681checks. Boundary extension lineage unresolved,no universal claim. Next: Iban;matched-pair localization proposed only.

B6bf recovery (2026-11-02): [scientific readout](../../docs/HSI_v2_B6bf_Chain_Interventions_Readout_20261102.md), [live findings](HSI_v2_B6bf_Live_Findings.md), [delivery](../results/hsi_v2/chain_interventions/readout_20261102/package_index.json). **Executed the two frozen swaps:exactly2vs5 changed source identities;D=2 and TV=1/6956 in both arms.** Full profiles differ at endpoints4vs7;all predicted IDs,rank steps,weighted deltas and intrinsic barriers match.Three words/six complete Graph-Rope profiles agree with independent literal replay.89tests/41934checks;22.000s/~55.2MiB. Generic telescoping case verified,no universal claim or next study running. Next: Iban.

B6be recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6be_Maximum_Chains_Readout_20261101.md), [live findings](HSI_v2_B6be_Live_Findings.md), [delivery](../results/hsi_v2/maximum_chains/readout_20261101/package_index.json). **Complete census:6956 finite groups =4301 maximal paths +2655 unique-maximum edges; no ties at any crop rank.**4234 internal stops,67 context boundaries;max9edges is boundary-limited. One identical-target/common-donor pair prepared with A=8 and reach2vs5;predicted TV=1/6956 in both arms through generic telescoping. No historical treatment executed.80 tests/110 independent checks;1.328s/~41.7MiB. Stop at readout. Next: Iban.

B6bd recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6bd_Rank_Redundancy_Readout_20261101.md), [live findings](HSI_v2_B6bd_Live_Findings.md), [delivery](../results/hsi_v2/rank_redundancy/readout_20261101/package_index.json). **Matched unique/redundant contrast infeasible: zero redundant maxima in all four strata.** Posthoc coverage certifies all993 source parents at ranks3..6 have a unique maximal child;size cutoff excludes none. Zero historical interventions,response unmeasured.64 tests/101 independent census checks;1.078s/~37.2MiB. Local crop only,no universal/fractal claim. Stop at readout. Next: Iban.

B6bc recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6bc_Profile_Intensity_Readout_20261101.md), [live findings](HSI_v2_B6bc_Live_Findings.md), [delivery](../results/hsi_v2/profile_intensity/readout_20261101/package_index.json). **Fixed 1 MiB crop: rank-profile stability separated into protected inventory, ancestor sensitivity and cancellation.** Nine controls; actual moved mass0.142/1.026/5.037%;T=6956,A=18/102/301. Largest-dose TV0.216–0.273%,ancestor response4.98–6.31%;all maxima10,not full F3 rank32.52 tests/3953 checks;32.234s/125.8MiB;Graph,Rope and literal replay agree. No H/new iteration or universal claim. Stop at readout. Next: Iban.

B6bb recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6bb_Profile_Policy_Robustness_Readout_20261101.md), [live findings](HSI_v2_B6bb_Live_Findings.md), [delivery](../results/hsi_v2/profile_policy_robustness/readout_20261101/package_index.json). **Global F3 maximum32→30 in both B6ba variants; no groups at rank31 or above.** Six complete Graph/Rope profiles; total L+163, normalized L-TV≈3.84914e-8. Same treated L profiles; one W difference at P3, matching counts afterward, no full post-P3 word proof.35 tests/1372 checks;123.875s/~257MiB. No new H, full-B24 reconstruction or universal claim. [B22–B24 synthesis](../../docs/HSI_v2_B22_B24_Synthesis_after_B6ba_20261101.md). Stop at readout. Next: Iban.

B6ba recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6ba_Mixed_Trim_Pair_Readout_20261101.md), [live findings](HSI_v2_B6ba_Live_Findings.md), [delivery index](../results/hsi_v2/rank_mixed_trim/readout_20261101/package_index.json). **Both explicit keep/remove-mixed policies break the selected rank32 endpoint pairing: interior balance +4, minimum 0, rank undefined.** Same F2, 99 cuts and P words; only joint trims63/64/65 change. Whole treated words differ by exactly one bit0. 31 tests, 1568 saved-record/word checks; producer94.890s/~1.77GiB. B6az preserved; no individual-trim attribution, global replacement-group search, later evolution or fractal claim. Stop at readout. Next: Iban.

B6az recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6az_Three_Trim_Counterfactual_Readout_20261101.md), [live findings](HSI_v2_B6az_Live_Findings.md), [delivery index](../results/hsi_v2/rank_trim_counterfactual/readout_20261101/package_index.json). **Strict joint trim contrast stopped as ineligible; no counterfactual word produced.** Exact factual F2/F3 replay verified. Trims 63/64 certified at 4420/4372; trim 65 crosses one mixed AND leaf, 85 bits spanning overlap and outside material. Proposed keep/remove-mixed trims 4522/4523 are not executed. 23 final tests, 904 saved-record checks, 49.719 s and 1.77 GiB sampled peak. No partial fallback or retry. Readout complete; explicit mixed-bit design choice remains with Iban.

B6ay recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6ay_Rank_Group_Lineage_Readout_20261101.md), [live findings](HSI_v2_B6ay_Live_Findings.md), [delivery index](../results/hsi_v2/rank_group_lineage/readout_20261101/package_index.json). **The F3 rank-32 endpoints were not a matched group in F2; their retained images form F4 rank-31 r31_03.** Three incoming trim gaps total 37434 characters and have deduced combined parenthesis balance +3. Outgoing unique loss is 26160 characters; copy, AND support and overlap multiplicity are separate. Exact whole-word F3/F4 replay, 20 tests and 1520 saved-record checks. 70.672 s, 1.888 GiB sampled peak. One historical case; no counterfactual or fractal claim. Stop at readout; targeted trim intervention proposed only.

B6ax recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6ax_New_Rank_Provenance_Readout_20261101.md), [live findings](HSI_v2_B6ax_Live_Findings.md), [delivery index](../results/hsi_v2/rank_provenance/readout_20261101/package_index.json). **All 37 high-rank B24 groups lie within transformed frames F1..F7; zero cross accumulated-stage joins.** Selected containment forms 15 chains; rank 32 is in F3. Complete frozen profile replay and original Graph endpoint checks; 33 tests, 4589 saved-record checks. 71.532 s, 1.888 GiB sampled peak. Stage attribution is not full H genealogy; no causal, fractal or independent-information claim. Stop at readout; F2/F3/F4 lineage is proposed only.

B6aw recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6aw_Reduction_Profile_Compact_Readout_20261101.md), [live findings](HSI_v2_B6aw_Live_Findings.md), [delivery index](../results/hsi_v2/reduction_profile_compact/readout_20261101/package_index.json). **B24 completed under unchanged bounds: 32 reducing ranks, probe 33, exact Graph/Rope agreement.** B23 collected regression is byte-identical to its saved profile. 682.984 s total, 3.17 GiB sampled peak; largest Graph arena 7.227M <8M. Normalized group shapes remain close across B22/B23/B24; density per bit falls and five new B24 ranks contain only 37 groups. Remainder-distribution TV after two direct-copy inventories is 8.693e-6; transformed ancestry remains. 33 tests and 1819 saved-record checks. No fractal/universal inference or automatic next experiment. Next: Iban.

B6av recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6av_Reduction_Profile_Scales_Readout_20261101.md), [live findings](HSI_v2_B6av_Live_Findings.md), [delivery index](../results/hsi_v2/reduction_profile_scales/readout_20261101/package_index.json). **B23 complete: 27 reducing ranks, probe 28, exact Graph/Rope agreement. B24 stopped at 8M Graph nodes during rank 2; no complete B24 profile or Rope replay.** B22/B23 normalized-group TV 7.094e-7; group density per bit falls 6.31%. Two direct copies account for 76.39% of B23 groups; remainder shape is also close by exact retrospective mixture accounting, without independence or fractal claims. Run 212.281 s / 3.731 GiB sampled peak; no retry or limit change. 15 tests and 1414 saved-record checks. Stop at partial depth readout; Next: Iban.

B6au recovery (2026-11-01): [scientific readout](../../docs/HSI_v2_B6au_Reduction_Profile_Readout_20261101.md), [live findings](HSI_v2_B6au_Live_Findings.md), [delivery index](../results/hsi_v2/reduction_profile/readout_20261101/package_index.json). **Complete B22 global-P profile: 27 reducing ranks, fixed-point probe 28, exact Graph/Rope observable agreement.** Pilot 13.140 s / 282.2 MiB sampled peak; compact aggregate descriptor 1308 bytes. Four structural synthetic controls, 18 tests, 441 saved-record checks. Descriptive profile, not source reconstruction or independent forecast. B23/B24 inventory only; no scale-law or HSI-specificity claim. Stop at readout; Next: Iban.

B6at recovery (2026-10-31): complete-group swaps preserve P0/P1 counts; P2 bit changes O = -104,+176,+84,0 and S = 0,0,-204,0. Eight rank-1 controls become exact aliases at P1. Graph/Rope agree; generic mechanism, no HSI-specificity claim. Read [live findings](HSI_v2_B6at_Live_Findings.md), canonical [scientific readout](../../docs/HSI_v2_B6at_Matched_Global_Passes_Readout_20261031.md), then [delivery index](../results/hsi_v2/matched_global_passes/readout_final_20261031/package_index.json). 23 tests; 422 saved-record checks; no later study running.

B6as recovery (2026-10-31): [scientific readout](../../docs/HSI_v2_B6as_Global_Prune_Residual_Readout_20261031.md), [live findings](HSI_v2_B6as_Live_Findings.md). **Global P input effects are -33/-162/+230/+12 bits, exactly identical under O/S histories; residual partition effects still dominate all 16 nominal fixed-plan input contrasts and reverse eight signs.** One-pass mass follows local leaf counts/operands exactly; no nonlocal/fractal inference. Saved data only, eight factorials, 22 cells, zero new H/P or fits. 29 tests, 848 new arithmetic checks plus 67356 prior reconciliations, 3.906 s. Proposed next: two global passes with initial counts and leaf anatomy matched; feasibility first, not executed. B6ac open; Next: Iban.

B6ar recovery (2026-10-31): [scientific readout](../../docs/HSI_v2_B6ar_Trim_Ancestry_Readout_20261031.md), [live findings](HSI_v2_B6ar_Live_Findings.md). **100% trim-ancestry classification; restoring outside-origin symbols in the count balance attenuates all four large plan effects by 87.21-99.65%.** +5475/+6621/+5732/+5481 become -19/+847/-69/+48 bits. All four remain within the predeclared >=80% criterion under every allowed mixed-treatment bound (worst case 85.43%). Same 22 cells and O/S plans, full Graph/Rope replay; 44 tests, 67356 integer checks, 424.031 s. Historical H unchanged, no alternative operator trajectory or global deduplication claim. Smaller effects/interactions remain. Next proposal: compare saved whole-input P contrasts with residual partition discrepancy; not executed. B6ac open; Next: Iban.

B6aq recovery (2026-10-31): [scientific readout](../../docs/HSI_v2_B6aq_Certified_Trim_Readout_20261031.md), [live findings](HSI_v2_B6aq_Live_Findings.md). **Certified partial trim adjustment fails the joint attenuation criterion: only 1/4 large plan effects shrinks by at least 80%.** Historical +5475/+6621/+5732/+5481 become +744/-10793/+50497/+33219 bits. Coverage 15.77-23.87%; all uncertified unions retain historical trim. Local removal beyond the duplicate image is certified, but its global contribution remains unresolved. Same four inputs and O/S plans, 22 adjusted cells, full Graph/Rope replay; 30 tests and 44952 integer checks; 444.235 s. Ancestry classification of removed symbols proposed, not executed. B6ac open; Next: Iban.

B6ap recovery (2026-10-31): [scientific readout](../../docs/HSI_v2_B6ap_Partition_Crossover_Readout_20261031.md), [live findings](HSI_v2_B6ap_Live_Findings.md). **K predicts all four large fixed-input schedule effects within the predeclared 20% tolerance; the separate dispatch-dominance criterion fails.** Frozen reference prediction +5460.90 bits vs actual +5475/+6621/+5732/+5481. OT predicts +26.34 and fails. One conditional input effect is 23.19% of the factual jump; interaction retained. Event/non-event plan-amplitude separation passes (5475 > 2505). Eight factorials, twelve new crosses, four aliases, ten factual replays, all Graph/Rope reports equal; 23 tests and 23580 integer checks. 400.235 s; no fit. Conditional reference-cost mechanism, no general/fractal law. Next: bounded trim-rule contrast with fixed inputs/schedules; no next run launched. Next: Iban.

B6ao v0.2 recovery (2026-10-31): [scientific readout](../../docs/HSI_v2_B6ao_v02_Fixed_Predictor_Readout_20261031.md), [live findings](HSI_v2_B6ao_v02_Live_Findings.md). **Frozen E passes all predeclared robustness gates; P8 fails the required control-win count (7/12 vs eight).** E MAE 1085.58 vs C 1904.05 bits, 9/12 controls, both distance families, every whole-control deletion. Twelve exact previously disclosed swaps admitted before responses; 24 predictions and two references replayed with Graph/Rope, no refit. Post-hoc: gain concentrates in five rows with one fewer next-input chunk; unchanged-count rows do not improve C. 31 tests, 40248 integer checks; 17.16 min. Internal validation under Grace waiver. v0.1 feasibility stop preserved. Next question: explain partition/overlap/trim event accounting; no next run launched. Next: Iban.

B6ao recovery (2026-10-31): [scientific readout](../../docs/HSI_v2_B6ao_Fixed_Predictor_Robustness_Readout_20261031.md), [live findings](HSI_v2_B6ao_Live_Findings.md). **Stopped at source feasibility: no new prediction responses or fits.** Eight zero-delta windows cannot supply the twelve required by two families of three disjoint swaps. Four source controls admitted, then quota stop; 27 tests pass. Proposed correction: six near and six far swaps without mandatory zero-delta quota; metadata supports twelve provisional disjoint pairs, but full D1 admission remains pending. No replacement run launched. Next: Iban.

B6an recovery (2026-10-31): [scientific readout](../../docs/HSI_v2_B6an_Block_Profile_Prediction_Readout_20261031.md), [live findings](HSI_v2_B6an_Live_Findings.md). **Conditional prediction pilot complete; both primary P32 gates fail.** Evaluation MAE P32 919.61 vs E 829.40 bits; secondary P8 790.98 is not a promoted winner. One control contributes 80.38% of E's net gain vs zero; without it the calibration mean beats all expanded models. 16 calibration/16 evaluation rows, all forecasts saved before targets, Graph/Rope replay; 28 final tests and 52632 integer checks. Conditional feature extraction cheaper than H2, but source/H1 acquisition remains necessary. No robust aggregate law or fractal claim. Next: Iban; fixed-candidate robustness replication proposed, no next run launched.

B6am recovery (2026-10-31): [scientific readout](../../docs/HSI_v2_B6am_First_Divergence_Readout_20261031.md), [live findings](HSI_v2_B6am_Live_Findings.md). **Four two-pass cells and two fixed-dispatch contrasts complete, separately replayed.** First-pass local +6184/−6184 bits cancel, while internal joins shift by 8738 characters. Second-pass differences split into global reduction, partition/overlap and trim; fixing baseline cuts leaves +683/+822 bits. Tracked join leaf balance matches the +142-bit global reduction difference, without excluding compensating changes elsewhere. 10 tests and 10443 integer equalities checked; 145.531 s, 1127858176-byte sampled peak RSS. Next: Iban; bounded block displacement profile proposed, no predictor or next study executed.

B6al recovery (2026-10-30): [scientific readout](../../docs/HSI_v2_B6al_Inventory_Cut_Context_Readout_20261030.md), [live findings](HSI_v2_B6al_Live_Findings.md). **4/4 new trajectories complete and separately replayed. Exact block inventory plus both initial cut schedules/depths/512-character masks do not determine terminal mass.** Interior same-D1 control: terminal differences +12268 bits (O), +22802 (S); first-pass counts equal, second-pass counts differ. All 65 partition pieces per control verified through equal lossless encodings; 328 fractions reconciled. 17 pre-run tests plus two readout tests. Small effects versus N0; no approximate-prediction, fractal or binary-correlation conclusion. 399.906 s; 2361597952-byte sampled peak RSS. Next: Iban; diagnose first structural divergence on this pair, no next experiment launched.

B6ak recovery (2026-10-29): [global scientific balance](../../docs/HSI_v2_Global_Balance_After_B6aj_20261029.md), [terminal/excess readout](../../docs/HSI_v2_B6ak_Terminal_Excess_Readout_20261029.md), [live findings](HSI_v2_B6ak_Live_Findings.md). **Twenty saved cells complete; terminal reference dominates all inherited prefix contrasts, but transient excess remains nonzero.** All 416 prefix cell-effect signs reproduced by the terminal reference. Structural mass is invariant to binary values at fixed full mask; content correlations require another observable. Retrospective accounting uses future T, not an input-only predictor or a copy genealogy. 20 pre-run tests plus one real-run check; 3,692 fractions verified. Initial list-order failure preserved; versioned Patch 1 complete. Next: Iban; structural inventory/placement contrast proposed, no new H.

B6aj recovery (2026-10-28): [inherited/current policy crossover and recap](../../docs/HSI_v2_B6aj_Inherited_Current_Policy_Readout_20261028.md), [live findings](HSI_v2_B6aj_Live_Findings.md). **10/10 new crossed B24 cells complete and separately replayed; ten verified diagonal cells reused.** All k=1..26: no current-policy sign flips at fixed predecessor; three controls flip with inherited context under either current policy. Inherited effect magnitudes exceed current-policy effects throughout this finite family. Stopped totals behave differently: current policy reverses three controls. All source state bits are zero; inherited word/masks/counts/history remain bundled. No independent-history, fractal or information-creation claim. 24 pre-run tests plus one post-run corruption test; 1,944 fractions checked; 851.531 s / 2,374,385,664-byte sampled RSS peak. Next: Iban.

B6ai recovery (2026-10-28): [equal-pass readout](../../docs/HSI_v2_B6ai_Equal_Pass_Readout_20261028.md), [live findings](HSI_v2_B6ai_Live_Findings.md). **All common prefixes k=1..26 compared across ten saved B6ah trajectories and both transitions; zero new H runs.** Three of four B24 controls retain opposite signs between policies at every common k; A rotate is negative under both. Current stopping tails therefore do not explain all partition dependence. B24 still inherits fully completed B23 histories; this is not fixed-k propagation. Retrospective, shared ancestor, no fractal or information-creation claim. 11 pre-run tests plus one post-run corruption check; 2,288 fractions independently recalculated; prior 137-entry package intact. Next: Iban.

B6ah recovery (2026-10-28): [two-cohort partition contrast](../../docs/HSI_v2_B6ah_Cohort_Cut_Contrast_Readout_20261028.md), [live findings](HSI_v2_B6ah_Live_Findings.md). **9/9 new cases complete and separately replayed; original baseline reused.** Two disjoint new B22 cohorts, rotate/reverse controls, historical H versus M+512. B24 normalized effects reverse sign in all four pairs; under original H, three controls fall below the reference and one rises above, so B6ag's four-negative pattern does not generalize to these controls. Post-hoc common-pass/tail accounting identifies stopping-length contributions, without attributing every difference to tails. One ancestor, two related cohorts, two policies; no calibrated significance or fractal conclusion. 35 pre-run tests; 839.766 s / 2,564,661,248-byte sampled peak RSS. Next: Iban.

B6ag v0.2 recovery (2026-10-28): [two-transition lineage readout](../../docs/HSI_v2_B6ag_128MiB_Interiteration_Readout_20261028.md), [live findings](HSI_v2_B6ag_128MiB_Live_Findings.md). **5/5 cases completed and separate observable replays passed.** Four fixed ancestral reorganizations preserve global B22 totals/state but all yield different B23 bit totals: those totals alone do not determine H evolution. B23 paired normalized effects span both signs; all four B24 effects are negative for this small, dependent control set. This is descriptive, cut-dependent and not a fractal-dimension or statistical-significance claim. 29 tests; 420.843 s / 2,572,468,224-byte sampled peak RSS. Previous 16 MiB attempt remains unresolved and preserved; B6ac remains open. Suggested next question: different ancestral cohorts and controls to separate organization from cut effects. Next: Iban.

B6ag recovery (2026-10-28): [interiteration lineage readout](../../docs/HSI_v2_B6ag_Interiteration_Lineages_Readout_20261028.md), [live findings](HSI_v2_B6ag_Live_Findings.md). **Comparison unresolved: baseline B24 exceeded the 16 MiB binary codec limit; no controls evolved, 0/5 paired cases complete.** B22 recovery and full B23 exact retained-word identity pass; two direct B22 aliases and all 28 B23 pass records agree. Fixed ancestral assignments move distinct structural fragments, but admissibility/effects remain untested. 22 tests; 107.312 s; sampled peak RSS 2,569,891,840 bytes. Same exact B23 has a 3.32x larger encoding here: storage cost is representation-dependent. Recommended continuation preserves this scientific design with a separately recorded output-budget revision; no retry launched. Next: Iban.

B6af recovery (2026-10-28): [partition/trim contrast](../../docs/HSI_v2_B6af_Partition_Trim_Readout_20261028.md), [live findings](HSI_v2_B6af_Live_Findings.md). **Same 43 windows, 172/172 operator cases complete.** All 4,015 missing-image bits recover under either no trim or M+512: 1,813 as copies, 2,202 as AND-only. M+512 also loses 707 formerly sensitive bits. Sensitivity totals: 8,065 / 10,506 / 9,171 / 9,171. Controls remain nearly identical in sensitivity; no HSI-specific or fractal signature. 22 tests, 22.672 s / 251.809 MiB. Original H unchanged; B6ac remains open. Recommended next direction: historical sampling independent of processing cuts, with genealogy and structural controls; no next study executed. Next: Iban.

B6ae recovery (2026-10-28): [fixed cut-window study](../../docs/HSI_v2_B6ae_Cut_Windows_Readout_20261028.md), [live findings](HSI_v2_B6ae_Live_Findings.md). **43 windows / 54 relevant chunks / 344 controls complete.** Of 21,509 selected bits: 8,057 have retained copies, 9,437 contribute only to AND and 4,015 have no retained image. Source single-bit sensitivity is 8,065 (copies + 8 unary ANDs); 342 controls preserve it, two add one sensitive bit. All control output changes occur in copies/unary ANDs. Joint thresholds and the post-prune trim mechanism are documented; no HSI-specific or universal inference. 42 tests, 10.281 s / 248.016 MiB. No full H/B24; B6ac verification remains separate. Recommended next step is a bounded segmentation/trim contrast on the same windows, not automatically launched. Next: Iban.

B6ad recovery (2026-10-28): [exceptional-core census](../../docs/HSI_v2_B6ad_Exception_Cohort_Readout_20261028.md), [live findings](HSI_v2_B6ad_Live_Findings.md). **Complete fixed cohort: 34 classes / 61 members / 65 labelled core slots resolve to 35 physical supports, 16 content pairs and 11 leaf types.** All 105 historical responses erase under H; 837 matched controls erase and 3 are literal identities. Whole-leaf inclusion and equal AND explain the common outcome; this observable does not distinguish historical bit order. No unresolved supports, no B24/full-H run, no B6ac reference claim. Separate replay of 942 nontrivial certificates; 67 tests; 315.406 s / 176.930 MiB. Recommended next question concerns information surviving at actual cuts/fringes, under a separately fixed bounded selection. Next: Iban.

B6ac recovery (2026-10-28): [one known historical H update](../../docs/HSI_v2_B6ac_Known_Historical_Update_Readout_20261028.md), [live findings](HSI_v2_B6ac_Live_Findings.md). **Predictor completed; full same-horizon verification remains open.** Symbolic worker completes in 8.609 s with 340,199 temporary nodes; the separate reference exceeds its 500,000-node guard and returns no complete output. Run outcome is resource-stop, not known-h-update-verified. State bytes 2,638,790 → 2,859,926 describe the producer output; saved input cuts match all 12 outer / 514 inner B6ab ranges. 149 tests, 44.187 s total / 328.625 MiB sampled aggregate RAM. No H2 or budget tuning. The [scientific refocus proposal](../../docs/HSI_v2_Post_B6ac_Scientific_Refocus_20261028.md) returns to varied historical contexts and controls using earlier directed certificates, without treating this provisional output as ground truth. Next: Iban.

B6ab recovery (2026-10-28): [one exact local compaction pass](../../docs/HSI_v2_B6ab_Local_Exact_Compaction_Readout_20261028.md), [live findings](HSI_v2_B6ab_Live_Findings.md). E is byte-identical to the retained source. The local pass certifies 43 reuses and saves 136 reachable nodes (0.08217%); full-word equivalence and all 12 outer / 514 inner input cuts agree. Complete hypothetical symbolic bytes are 2,640,956 → 2,638,790; node and byte limits still fail. No historical H or uncertainty was evaluated. The proof is charged separately; 135 tests, 24.312 s and 369.14 MiB sampled RSS. Internal verification under Iban waiver, no Grace PASS. Next proposal: explicitly budget one known H update using measured state/transport costs; no caps changed or continuation executed.

B6aa recovery (2026-10-27): [historical whole-context admission](../../docs/HSI_v2_B6aa_Historical_Symbolic_Preflight_Readout_20261027.md) is **blocked by the unchanged 100,000-node cap**. The exact retained B23 has 165,505 grammar nodes; 99,999 import before the temporary arena fills. Zero uncertain variables and zero H updates; complete symbolic byte cost remains unmeasured. Source integrity and imported-node semantics pass; 115 tests. Runtime 2.328 s / 140.61 MiB sampled RAM. This is a limit of the fixed import, not a compression lower bound. [Live findings](HSI_v2_B6aa_Live_Findings.md) and `results/hsi_v2/historical_symbolic/readout_20261027/` preserve the bounded outcome. Next: Iban; no pending Grace prerequisite.

B6z recovery (2026-10-27): [internally verified, external consultation dispensed with by Iban](../../docs/HSI_v2_B6z_Internal_Closure_20261027.md). No Grace PASS is claimed. The original [cost readout](../../docs/HSI_v2_B6z_Symbolic_Cost_Readout_20261027.md), 144 updates, separate evaluation, 103-test validation and 188-artifact package are preserved; original pending wording is historical. The fixed synthetic uncertainty/copy conclusions remain scoped. The direct decision authorizes the bounded B6aa continuation above.

B6y recovery (2026-10-27): [unified symbolic global context closed with Grace PASS](../../docs/HSI_v2_B6y_Review_Closure_20261027.md), no corrections requested. Closure accepts the fixed 18 transitions / 48 pointwise comparisons, with 32 literal and 16 analytic checks of those same horizons, and distinguishes initial joint information from equal individual marginals. It records the reported reviewer-model switch, original versus reported rerun tests, precise read/process and isolation scope, and receipt of all 56/38/40 B6y/B6x/B6v package entries. The [original readout](../../docs/HSI_v2_B6y_Symbolic_Global_Context_Readout_20261027.md), [audited findings](HSI_v2_B6y_Live_Findings.md), package index and run/evaluation files remain unchanged, including original pending-status wording. Saved receipt: `results/hsi_v2/symbolic_context/review_receipt_20261027/receipt_checks.json`. Historical utility, universal compression and general joint-query solving remain unestablished. No automatic expansion.

B6x recovery (2026-10-27): [compressed global context closed with Grace PASS](../../docs/HSI_v2_B6x_Review_Closure_20261027.md), zero findings. The exact known-content case preserves global dispatch across two fresh-process updates, with full analytic/literal output checks and scoped cost growth. The closure records the 22 original tests, Grace's broader 48-test report, precise tiny-word counting, and receipt of all 38 package entries and both manifests. The [original readout](../../docs/HSI_v2_B6x_Compressed_Global_Context_Readout_20261027.md), [audited findings](HSI_v2_B6x_Live_Findings.md) and package remain unchanged. Uncertain relational integration and historical utility remain open; no next model or historical search follows automatically.

B6w recovery (2026-10-27): [historical relational feasibility gate closed with Grace PASS](../../docs/HSI_v2_B6w_Review_Closure_20261027.md), zero findings. H=P on the unchanged admitted domain at historical geometry; fixed controls and the scoped stop before historical target selection are accepted. Historical utility remains unevaluated. The closure distinguishes the implementation limit from a byte lower bound or general impossibility, and records receipt of all 57 package entries and 52 manifest inputs. The [original readout](../../docs/HSI_v2_B6w_Historical_Relational_Feasibility_Readout_20261027.md), [audited findings](HSI_v2_B6w_Live_Findings.md) and package remain unchanged, including historical pending-status wording. No new adapter or historical search follows automatically.

B6v recovery (2026-10-27): [relational state closed with Grace PASS](../../docs/HSI_v2_B6v_Review_Closure_20261027.md), zero findings. R1/R2 and the 685-configuration / 3,562-configuration-horizon bank are accepted: 20 excess-ambiguity events removed, genuine ambiguity retained and exact marginals checked, including literal unions in 480 complete classes. The closure specifies compatible-class sizes and the full-input grouping used for determinism. Costs remain codec-dependent. The [original readout](../../docs/HSI_v2_B6v_Relational_State_Readout_20261027.md), [audited findings](HSI_v2_B6v_Live_Findings.md) and 40-artifact package remain unchanged. The fixed stop rule is reached.

B6u recovery (2026-10-27): [fixed historical series closed with Grace PASS](../../docs/HSI_v2_B6u_Review_Closure_20261027.md). The [readout](../../docs/HSI_v2_B6u_Historical_Completion_Readout_20261027.md) binds b24:m3581 to retained B23, records its three zero responses and combines them with the six audited B6r/B6s responses. All three members of this inventory class are covered; this is not a global word-occurrence census. The third leaf remains over 70 million characters from adjacent chunks. The closure corrects one audit-prose package hash; all experimental artifacts and the [audited findings](HSI_v2_B6u_Live_Findings.md) are preserved. The stop rule is reached.

B6t recovery (2026-10-27): [conditional cut-survival map closed with Grace PASS](../../docs/HSI_v2_B6t_Review_Closure_20261027.md), zero findings. Grace accepts the exact prefix/suffix conditions, 516/256 parameter regions, 643 constructed certificates and scoped possibility claim. Historical reactivation remains untested beyond B6r/B6s. The original [readout](../../docs/HSI_v2_B6t_Cut_Survival_Readout_20261027.md), [audited findings](HSI_v2_B6t_Live_Findings.md) and 34-artifact package remain unchanged, including their historical pending-status wording.

B6s recovery (2026-10-26): [retained-copy response closed with Grace PASS](../../docs/HSI_v2_B6s_Review_Closure_20261026.md), zero findings. The second fixed occurrence b24:m3111 has zero differing H-output images in the three contexts; its leaf remains over 200 million characters from adjacent chunks. Grace accepts the exact partial-image criterion and explains the repeated margins by equal core/block-origin displacement. The partial branch was exercised synthetically, not by this historical case. The original [readout](../../docs/HSI_v2_B6s_Copy_Reactivation_Readout_20261026.md), [audited findings](HSI_v2_B6s_Live_Findings.md) and 50-artifact package remain unchanged, including their historical pending-status wording.

B6r recovery (2026-10-26): [directed global H certificate closed with Grace PASS](../../docs/HSI_v2_B6r_Review_Closure_20261026.md), zero findings. The six fixed B6q differences are erased at one H pass in W and both terminal-bit frame embeddings; later pure-H outputs agree, while accumulated copies remain different. The original [readout](../../docs/HSI_v2_B6r_Global_H_Core_Response_Readout_20261026.md), [audited findings](HSI_v2_B6r_Live_Findings.md) and 48-artifact package remain unchanged, including the documented absolute-path requirement for verify.

B6q recovery (2026-10-26): [feasibility and certificate recovery closed with Grace PASS](../../docs/HSI_v2_B6q_Review_Closure_20261026.md), zero findings. The [audited findings snapshot](HSI_v2_B6q_Live_Findings.md) links complete local differences, support/rank, operator-transfer checks and manifests. Global H sensitivity remains open; the closure also records Grace's verified descriptive block decomposition. Original artifacts retain their historical pending-status wording.

B6p recovery (2026-10-26): [combined review closed with Grace PASS](../../docs/HSI_v2_B6p_Review_Closure_20261026.md), zero findings. The [audited boundary-information findings](HSI_v2_B6p_Live_Findings.md) link the fixed constructed bank, analytical U/E families, exact marginal support oracle, separate manifests and scientific readout. All 39 package artifacts remain unchanged; their earlier review-pending wording is historical. The historical bridge remains design-only.

B6o recovery (2026-10-26): [combined review and scoped correction closed with substantive PASS](../../docs/HSI_v2_B6o_Review_Closure_20261026.md), no material findings pending. The [audited findings snapshot](HSI_v2_B6o_Live_Findings.md) links the fixed contract, scientific readout, separate manifests and complete response classes. All 42 original package artifacts and all 8/6 stage outputs remain unchanged; earlier review-pending wording is historical.

B6n recovery (2026-10-26): [combined scientific review closed with Grace PASS](../../docs/HSI_v2_B6n_Review_Closure_20261026.md), zero material findings. The [audited findings snapshot](HSI_v2_B6n_Live_Findings.md) links the completed synthetic stages, compact inventory, resource costs and canonical scientific readout; its original review-pending wording is retained as part of the unchanged audit package.

B6m recovery (2026-10-26): [recursive-core/fringe live findings](HSI_v2_B6m_Live_Findings.md) links the canonical scientific readout, verified report and reconciliation. Execution is verified; combined Grace review and its scoped erratum are complete (finite retrospective PASS).

## Purpose

This document explains how to navigate the HSI v2 outputs now living under `results/hsi_v2/`, which scripts produce them, and how to reconstruct the scientific reading from stored artifacts.

It complements, rather than replaces:

- `README.md` for repo-wide orientation
- `Documentation/Results_Data_Guide.md` for the legacy v1 result stack
- `Documentation/HSI_v2_Phase1_Live_Findings.md` for the current scientific interpretation
- `Documentation/HSI_v2_Phase2_Live_Findings.md` for the current post-gate temporal readout
- `Documentation/HSI_v2_Phase2_Visual_Readouts_Plan.md` for planned Phase 2 figures after sensitivity checks
- `Documentation/HSI_v2_Phase2_Reproducibility_Freeze.md` for the frozen Phase 2 paper-support recovery path
- `Documentation/HSI_v2_Phase3_Reproducibility_Freeze.md` for the frozen Phase 3 internal diagnostic recovery path
- `HSI_v2_Decision_Log.md` for methodological defaults and decision history

---

## Current HSI v2 Scope

HSI v2 currently covers three disciplined layers:

1. **Preflight**
   Factor complexity, branching, and early projective-hierarchy discrimination against strong nulls.

2. **Phase 1**
   Local pattern spaces `P_m`, adjacent-scale projections, fibers, moments, and derived readouts of coherence and transport.

3. **Phase 2**
   Post-gate temporal transport prototypes. The current strict objects are:
   - observed-anchored `null_pressure`
   - strict-band transport-defect pilots

4. **Phase 3**
   Pre-geometric defect and spectrum entry point. Current objects include:
   - minimal commuting-square defect plus sparse bridge-graph spectrum pilot
   - lag-conditioned and phase-channel spectral readouts
   - exploratory child-routing quotient graphs, including the pooled-mass weighted quotient
   - direct flow-entropy readouts derived from component-normalized quotient artifacts
   - the robustness matrix comparing canonical `matched-lz`, disjoint-seed `matched-lz`, and `phase-matched-lz` hard-null runs

Phase 3 is frozen for the current manuscript cycle by D-0078. The next scientific cycle is Phase 4, starting from the predictive backlog recorded in D-0079.

The governing discipline remains intentionally narrow:

> read every downstream defect, graph, spectrum, or geometry-facing object as conditional on the non-trivial projective hierarchy established by Phase 1.

Phase 2 and Phase 3 should therefore be read with care:

- it is downstream of the Phase 1 gate
- it is still selective and disciplined
- not every exploratory Phase 2/3 pilot is yet canonical

---

## Script Map

### Preflight layer

| Script | Output family | Role |
|--------|---------------|------|
| `hsi_v2_preflight_factor_complexity.py` | `results/hsi_v2/preflight/preflight-fc__*/` | Runs factor-complexity and branching over one variant/iteration plus nulls |
| `hsi_v2_preflight_report.py` | `results/hsi_v2/preflight/reports/preflight-report__*/` | Consolidates a coherent preflight batch |

### Phase 1 layer

| Script | Output family | Role |
|--------|---------------|------|
| `hsi_v2_phase1_run.py` | `results/hsi_v2/phase1/phase1-tower__*/` and `results/hsi_v2/phase1/nulls/phase1-tower__*/` | Builds one full Phase 1 tower run or one strong-null surrogate run |
| `hsi_v2_phase1_report.py` | `results/hsi_v2/phase1/reports/phase1-report__*/` | Summarizes tower width, retention, survival, entropy, and moments |
| `hsi_v2_phase1_coherence_report.py` | `results/hsi_v2/phase1/reports/phase1-coherence__*/` | Summarizes tail coherence over the last edges of the tower |
| `hsi_v2_phase1_transport_report.py` | `results/hsi_v2/phase1/reports/phase1-transport__*/` | Summarizes transport persistence across consecutive edges |
| `hsi_v2_phase1_gate_map.py` | `results/hsi_v2/phase1/reports/phase1-gate-map__*/` | Builds a compact Porta 1 table plus a 2D gate-plane visual (`retention@last` vs `active_mean_tail`) as `SVG` and optional `PNG` |

### Phase 2 layer

| Script | Output family | Role |
|--------|---------------|------|
| `hsi_v2_phase2_null_pressure_window_sweep.py` | `results/hsi_v2/phase2/window_sweep*/phase2-return-lag-null-pressure__*/` | Runs the strict observed-anchored return-profile opening against nulls over a deep window band |
| `hsi_v2_phase2_transport_defect_strict.py` | `results/hsi_v2/phase2/transport_defect_strict*/phase2-transport-defect-strict__*/` | Runs the strict-band transport-defect pilot on observed-anchored support |
| `hsi_v2_phase2_parent_survival_revalidation.py` | `results/hsi_v2/phase2/parent_survival_revalidation/phase2-parent-survival-revalidation__*/` | Runs the canonical two-stage shell-lag revalidation pipeline: independent lag probe plus lag-aware parent-survival band |
| `hsi_v2_phase2_parent_density_pipeline.py` | `results/hsi_v2/phase2/parent_density_pipeline/phase2-parent-density-pipeline__*/` | Runs the canonical one-command density pipeline: shell-lag revalidation plus partition-level mass retention and survivor-internal density deformation |
| `hsi_v2_phase2_parent_shell_atlas.py` | `results/hsi_v2/phase2/parent_shell_atlas/phase2-parent-shell-atlas__*/` | Builds the lag-aware shell atlas from a canonical revalidation artifact |
| `hsi_v2_phase2_parent_shell_atlas_pipeline.py` | `results/hsi_v2/phase2/parent_shell_atlas_pipeline/phase2-parent-shell-atlas-pipeline__*/` | Runs the canonical one-command shell-atlas pipeline: revalidation plus lag-aware shell atlas |
| `hsi_v2_phase2_parent_shell_atlas_sensitivity.py` | `results/hsi_v2/phase2/parent_shell_atlas_sensitivity/phase2-parent-shell-atlas-sensitivity__*/` | Runs the N2-06 shell-atlas sensitivity sweep over top-k and lag neighborhoods |
| `hsi_v2_phase2_jitter_provenance.py` | `results/hsi_v2/phase2/jitter_provenance/phase2-jitter-provenance__*/` | Builds the N2-07 same-parent temporal provenance readout from a shell-atlas artifact |
| `hsi_v2_phase2_jitter_provenance_sensitivity.py` | `results/hsi_v2/phase2/jitter_provenance_sensitivity/phase2-jitter-provenance-sensitivity__*/` | Builds the N2-07b jitter-provenance sensitivity envelope over N2-06 atlas artifacts |
| `hsi_v2_phase2_child_destination_routing.py` | `results/hsi_v2/phase2/child_destination_routing/phase2-child-destination-routing__*/` | Builds the N2-08 child-destination routing readout over monitored shell parents |
| `hsi_v2_phase2_child_routing_persistence.py` | `results/hsi_v2/phase2/child_routing_persistence/phase2-child-routing-persistence__*/` | Runs N2-09 child-routing persistence over neighboring temporal bands |
| `hsi_v2_phase2_child_routing_lag_response.py` | `results/hsi_v2/phase2/child_routing_lag_response/phase2-child-routing-lag-response__*/` | Runs N2-11 lag-response profiles over an explicit band/lag grid, with automatic Phase 1 prerequisite recovery, frozen-source cache reuse, and optional `--workers` lag-target parallelism |
| `hsi_v2_phase2_phase_channel_width.py` | `results/hsi_v2/phase2/phase_channel_width*/phase2-phase-channel-width__*/` | Builds N2-12 sampled phase-channel width/envelope readouts from lag-response artifacts |
| `hsi_v2_phase2_phase_channel_width_topk_sensitivity.py` | `results/hsi_v2/phase2/phase_channel_width_topk_sensitivity*/phase2-phase-channel-width-topk-sensitivity__*/` | Runs N2-12b top-k sensitivity over sampled phase-channel envelopes |
| `hsi_v2_phase2_phase_channel_transition_graph.py` | `results/hsi_v2/phase2/phase_channel_transition_graph*/phase2-phase-channel-transition-graph__*/` | Builds N2-14 phase-channel transition graphs used as Phase 3 source circuits |
| `hsi_v2_phase2_deficit_jitter_plane.py` | `results/hsi_v2/phase2/visual_readouts/phase2-deficit-jitter-plane__*/` | Renders a deterministic visual plane from audited shell-atlas sensitivity artifacts |

### Phase 3 layer

| Script | Output family | Role |
|--------|---------------|------|
| `hsi_v2_phase3_min_defect_spectrum_pilot.py` | `results/hsi_v2/phase3/min_defect_spectrum/phase3-min-defect-spectrum__*/` | Runs the pre-geometric minimal defect/spectrum pilot: commuting-square defect plus sparse bridge-graph normalized-Laplacian readout |
| `hsi_v2_phase3_defect_spectrum_sensitivity.py` | `results/hsi_v2/phase3/defect_spectrum_sensitivity/phase3-defect-spectrum-sensitivity__*/` | Runs the seed/window sensitivity sweep for the minimal defect/spectrum pilot |
| `hsi_v2_phase3_lag_conditioned_defect_spectrum_pilot.py` | `results/hsi_v2/phase3/lag_conditioned_defect_spectrum/phase3-lag-conditioned-defect-spectrum__*/` | Runs the N3-02 lag-conditioned follow-up: anchor-defined local square evaluated in a lag-shifted candidate window |
| `hsi_v2_phase3_phase_channel_spectral_graph.py` | `results/hsi_v2/phase3/phase_channel_spectral_graph/phase3-phase-channel-spectral-graph__*/` | Runs the N3-03 non-local spectral readout over the audited N2-14 phase-channel transition graph |
| `hsi_v2_phase3_micro_child_routing_spectral_graph.py` | `results/hsi_v2/phase3/micro_child_routing_spectral_graph/phase3-micro-child-routing-spectral-graph__*/` | Runs the N3-04 exploratory micro-spectral graph over child-routing events inside the N3-03 channel scaffold |
| `hsi_v2_phase3_quotient_child_routing_spectral_graph.py` | `results/hsi_v2/phase3/quotient_child_routing_spectral_graph/phase3-quotient-child-routing-spectral-graph__*/` | Runs the N3-05 exploratory prefix/suffix quotient graph over retained child-routing flow |
| `hsi_v2_phase3_weighted_quotient_child_routing_spectral_graph.py` | `results/hsi_v2/phase3/weighted_quotient_child_routing_spectral_graph/phase3-weighted-quotient-child-routing-spectral-graph__*/` | Runs the N3-05b exploratory pooled-mass weighted quotient graph over retained child-routing flow |
| `hsi_v2_phase3_component_quotient_child_routing_spectrum.py` | `results/hsi_v2/phase3/component_quotient_child_routing_spectrum/phase3-component-quotient-spectrum__*/` | Runs the N3-05c component-wise normalized readout over an N3-05b weighted quotient artifact |
| `hsi_v2_phase3_hamming_quotient_child_routing_spectral_graph.py` | `results/hsi_v2/phase3/hamming_quotient_child_routing_spectral_graph/phase3-hamming-quotient-spectral-graph__*/` | Runs the N3-06 exploratory Hamming quotient radius sweep over an N3-05b weighted quotient artifact |
| `hsi_v2_phase3_flow_entropy_readout.py` | `results/hsi_v2/phase3/flow_entropy_readout/phase3-flow-entropy-readout__*/` | Runs the N3-07 direct low-entropy flow readout over an N3-05c component-normalized quotient artifact |
| `hsi_v2_phase3_robustness_matrix.py` | `results/hsi_v2/phase3/robustness_matrix/phase3-robustness-matrix__*/` | Builds the frozen Phase 3 robustness matrix from pinned canonical, disjoint-seed, and phase-matched-LZ artifacts |

Other Phase 2 public scripts exist in the repo, but the current scientific reading should prioritize the strict objects above unless the decision log says otherwise.

---

## Output Layout

### Preflight

`results/hsi_v2/preflight/`

- `preflight-fc__.../factor_complexity.json`
  Raw factor-complexity payload for one variant and its controls.
- `preflight-fc__.../manifest.json`
  Inputs, arguments, paths, and timestamps for the run.
- `reports/preflight-report__...json`
  Machine-readable batch summary.
- `reports/preflight-report__...md`
  Human-readable synthesis.

### Phase 1

`results/hsi_v2/phase1/`

- `phase1-tower__.../dataset.json`
  Dataset metadata and run parameters.
- `phase1-tower__.../pattern_spaces/`
  Stored `P_m` summaries per scale.
- `phase1-tower__.../projection_towers/`
  Projection summaries per policy and edge.
- `phase1-tower__.../fibers/`
  Fiber summaries and per-edge distributions.
- `phase1-tower__.../moments/`
  Moment payloads for `q = 0,1,2,3`.
- `phase1-tower__.../phase1_summary.json`
  Compact single-run summary.
- `phase1-tower__.../manifest.json`
  Inputs, arguments, outputs, and generation metadata.

`results/hsi_v2/phase1/nulls/`

- `phase1-tower__.../dataset.json`
  Same artifact family as an observed Phase 1 run, but explicitly marked as a surrogate through:
  - `config.sequence_kind = "null_surrogate"`
  - `config.null_model`
  - `config.null_seed`
  - `config.source_variant`
- `phase1-tower__.../manifest.json`
  Same manifest structure, with the source snapshot and null-generation arguments preserved.
- `phase1-tower__.../(pattern_spaces|projection_towers|fibers|moments)/`
  The full Phase 1 tower outputs for that surrogate sequence.

Strong-null Phase 1 runs live under `phase1/nulls/` so they do not get mixed into the default observed-batch reports.
The current public strong-null generator includes `markov1`, `matched-lz`, and `phase-matched-lz`; the last one is a seeded LZ-family null that preserves block phase classes while still destroying exact long-range ordering.

`results/hsi_v2/phase1/reports/`

- `phase1-report__...`
  Comparative tower report.
- `phase1-coherence__...`
  Comparative tail-coherence report.
- `phase1-transport__...`
  Comparative transport-persistence report.
- `phase1-gate-map__...`
  Compact Porta 1 table plus `CSV`, `JSON`, `Markdown`, and visual summary artifacts (`SVG`, plus `PNG` when matplotlib is available).

### Phase 2

`results/hsi_v2/phase2/`

- `window_sweep*/phase2-return-lag-null-pressure__.../`
  Strict return-profile comparison runs, with dataset, summary, report, and manifest.
- `transport_defect_strict*/phase2-transport-defect-strict__.../`
  Strict-band transport-defect runs, again with dataset, summary, report, and manifest.
- `parent_survival_revalidation/phase2-parent-survival-revalidation__.../`
  Canonical wrapper runs. Each pipeline run contains:
  - a top-level `summary.json`, `report.md`, and `manifest.json`
  - a nested `probe/phase2-parent-shell-lag-probe__.../` artifact family
  - a nested `lagaware/phase2-parent-survival-band-lagaware__.../` artifact family
- `parent_density_pipeline/phase2-parent-density-pipeline__.../`
  Canonical density wrapper runs. Each pipeline run contains:
  - a top-level `summary.json`, `report.md`, and `manifest.json`
  - a nested `revalidation/phase2-parent-survival-revalidation__.../` artifact family
  - a nested `density/phase2-parent-density-residual__.../` artifact family
  The density readout separates full partition mass retention from survivor-internal deformation. Older exact-only density artifacts should not be read as full partition retention.
- `parent_shell_atlas/phase2-parent-shell-atlas__.../`
  Lag-aware shell atlas artifacts derived from a canonical revalidation run. Each atlas run contains:
  - `structure.csv`, `subtypes.csv`, `patterns.csv`, `concentration.csv`, and `atlas.csv`
  - pooled `net_deficit_mass`, `gross_loss_pressure_sum`, and `jitter_gap_mass`
  - observation-conditional shell subtype summaries for the monitored child universe
- `parent_shell_atlas_pipeline/phase2-parent-shell-atlas-pipeline__.../`
  Canonical shell-atlas wrapper runs. Each pipeline run contains:
  - a top-level `summary.json`, `report.md`, and `manifest.json`
  - a nested `revalidation/phase2-parent-survival-revalidation__.../` artifact family
  - a nested `atlas/phase2-parent-shell-atlas__.../` artifact family
- `parent_shell_atlas_sensitivity/phase2-parent-shell-atlas-sensitivity__.../`
  N2-06 sensitivity wrapper runs. Each sweep contains:
  - a top-level `summary.json`, `report.md`, `manifest.json`, `structure_sensitivity.csv`, `concentration_sensitivity.csv`, and `subtype_sensitivity.csv`
  - nested top-k and lag-specific probe, lag-aware, and atlas artifact families
  - the same `net_deficit_mass`, `gross_loss_pressure_sum`, and `jitter_gap_mass` contract as the atlas
  - automatic Phase 1 input recovery: missing observed towers and requested `markov1` / seeded LZ-family null towers such as `matched-lz` and `phase-matched-lz` are generated before the long sweep starts and recorded in the manifest/report
- `jitter_provenance/phase2-jitter-provenance__.../`
  N2-07 same-parent temporal provenance readouts derived from shell-atlas artifacts. Each run contains:
  - `source_provenance.csv`, `pattern_provenance.csv`, and `window_deltas.csv`
  - `summary.json`, `report.md`, `dataset.json`, and `manifest.json`
  - compensated-loss and provenance-shift fields that separate temporal jitter from uncompensated net deficit
- `jitter_provenance_sensitivity/phase2-jitter-provenance-sensitivity__.../`
  N2-07b sensitivity wrappers across N2-06 atlas artifacts. Each run contains:
  - `source_envelope.csv`, `source_provenance_sensitivity.csv`, and `pattern_provenance_sensitivity.csv`
  - `summary.json`, `report.md`, `dataset.json`, and `manifest.json`
  - stability ranges for compensated-loss share, net-deficit share, and provenance class across top-k and lag
- `child_destination_routing/phase2-child-destination-routing__.../`
  N2-08 child-destination routing readouts over monitored shell parents. Each run contains:
  - `source_routing.csv`, `pattern_routing.csv`, and `routing_rows.csv`
  - `summary.json`, `report.md`, `dataset.json`, and `manifest.json`
  - child-destination retention, candidate reroute share, top-child match mass, and preview-truncation flags
- `child_routing_lag_response/phase2-child-routing-lag-response__.../`
  N2-11 child-routing lag-response profiles over explicit band/lag grids. Each run contains:
  - `lag_response.csv` and `source_response.csv`
  - `summary.json`, `report.md`, and `manifest.json`
  - automatic Phase 1 prerequisite recovery for observed, `markov1`, `matched-lz`, and `phase-matched-lz` inputs
  - frozen source cache reuse under `results/hsi_v2/source_cache/frozen_sources/` by default
  - optional `--workers N`: the wrapper warms the cache with the largest-required target in each band, then parallelizes remaining lag targets with child scripts silenced and wrapper-level heartbeat/progress output
- `phase_channel_width*/phase2-phase-channel-width__.../`
  N2-12/N2-12b channel-width and top-k sensitivity artifacts derived from lag-response outputs. These are diagnostic, not manuscript-facing claims by themselves.
- `phase_channel_transition_graph*/phase2-phase-channel-transition-graph__.../`
  N2-14 transition-graph artifacts used as source circuits by Phase 3 quotient and flow-entropy readouts.
- `visual_readouts/phase2-deficit-jitter-plane__.../`
  Deterministic Phase 2 visual readouts. The deficit-jitter plane contains:
  - `deficit_jitter_plane.svg`
  - `deficit_jitter_plane.png`
  - `deficit_jitter_points.csv`
  - `summary.json`, `report.md`, and `manifest.json`
- exploratory families such as `phase2-return-lag__...`, `phase2-sparse-graph__...`, `phase2-square-cocycle__...`, and `phase2-defect-pilot__...`
  Useful for search-space recovery, but not all of them are current canonical evidence.

### Phase 3

`results/hsi_v2/phase3/`

- `min_defect_spectrum/phase3-min-defect-spectrum__.../`
  Minimal pre-geometric defect/spectrum pilots. Each run contains:
  - `dataset.json`
  - `summary.json`
  - `report.md`
  - `compact_rows.csv`
  - `manifest.json`
  The readout combines `delta_square`-style commuting-square defects with sparse bridge graph metrics and a normalized-Laplacian spectrum. It is not a geometry claim.
- `defect_spectrum_sensitivity/phase3-defect-spectrum-sensitivity__.../`
  Seed/window sensitivity sweeps over the minimal pilot. Each run contains:
  - `summary.json`
  - `report.md`
  - `compact_rows.csv`
  - `manifest.json`
  The current accepted internal readout is that the minimal object rejects `markov1` but is not a `matched-lz` separator.
- `lag_conditioned_defect_spectrum/phase3-lag-conditioned-defect-spectrum__.../`
  N3-02 lag-conditioned pilots. Each run contains:
  - `dataset.json`
  - `summary.json`
  - `report.md`
  - `compact_rows.csv`
  - `source_summary.csv`
  - `manifest.json`
  The current smoke readout is that a single-lag local square keeps B/E coherent and rejects `markov1`, but is still shadowed by `matched-lz`.
- `phase_channel_spectral_graph/phase3-phase-channel-spectral-graph__.../`
  N3-03 non-local spectral readouts over N2-14 transition-graph artifacts. Each run contains:
  - `summary.json`
  - `report.md`
  - `series_summary.csv`
  - `transition_counts.csv`
  - `graph_nodes.csv`
  - `graph_edges.csv`
  - `manifest.json`
  The current readout is accepted-internal after Grace's N3-03 audit and D-0068.

- `micro_child_routing_spectral_graph/phase3-micro-child-routing-spectral-graph__.../`
  N3-04 exploratory micro-spectral child-routing graphs. Each run contains:
  - `summary.json`
  - `report.md`
  - `graph_summary.csv`
  - `graph_nodes.csv`
  - `graph_edges.csv`
  - `manifest.json`
  The current smoke readout is unaudited and should be treated as a design probe, not as a Phase 3 separator.

- `quotient_child_routing_spectral_graph/phase3-quotient-child-routing-spectral-graph__.../`
  N3-05 exploratory prefix/suffix quotient graphs. Each run contains:
  - `summary.json`
  - `report.md`
  - `graph_summary.csv`
  - `graph_nodes.csv`
  - `graph_edges.csv`
  - `manifest.json`
  The current smoke readout is unaudited and indicates that unit edge presence is too coarse; pooled mass weights are now tested separately by N3-05b.

- `weighted_quotient_child_routing_spectral_graph/phase3-weighted-quotient-child-routing-spectral-graph__.../`
  N3-05b exploratory pooled-mass quotient graphs. Each run contains:
  - `summary.json`
  - `report.md`
  - `graph_summary.csv`
  - `graph_nodes.csv`
  - `graph_edges.csv`
  - `manifest.json`
  The accepted internal D-0069 reading is weighted flow-capacity over a fixed prefix/suffix quotient: observed `B/E` retain high flow, `matched-lz` is reduced, and `markov1` has no quotient flow. It is not a connected-geometry claim.

- `component_quotient_child_routing_spectrum/phase3-component-quotient-spectrum__.../`
  N3-05c component-wise normalized quotient readouts derived from N3-05b artifacts. Each run contains:
  - `summary.json`
  - `report.md`
  - `source_summary.csv`
  - `component_summary.csv`
  - `manifest.json`
  The accepted internal D-0069 reading is that observed `B/E` remain lower-entropy / less diffuse than `matched-lz` after removing absolute mass scale inside the fixed 24-component prefix/suffix quotient.

- `hamming_quotient_child_routing_spectral_graph/phase3-hamming-quotient-spectral-graph__.../`
  N3-06 exploratory Hamming quotient radius sweeps derived from N3-05b artifacts. Each run contains:
  - `summary.json`
  - `report.md`
  - `graph_summary.csv`
  - `graph_nodes.csv`
  - `graph_edges.csv`
  - `manifest.json`
  The accepted-negative D-0070 reading is that Hamming radius fuses the prefix/suffix scaffold, but the connectivity transition is shared by observed B/E and `matched-lz`; Hamming connectivity is not a geometric separator.

- `flow_entropy_readout/phase3-flow-entropy-readout__.../`
  N3-07 direct flow-entropy readouts derived from N3-05c artifacts. Each run contains:
  - `summary.json`
  - `report.md`
  - `flow_entropy_summary.csv`
  - `manifest.json`
  The accepted internal D-0071/D-0074 reading is that observed `B/E` score `4/4` as `strict-low-entropy-flow` against the strongest `matched-LZ` seed envelope in both negative and positive channels. As of D-0075, the scorer can also use the seeded LZ-family envelope present in a rerun artifact, including `phase-matched-lz`. This is an internal routing-thermodynamic closure, not a geometry or paper-facing Phase 3 claim.

- `flow_entropy_readout_independent_seeds/phase3-flow-entropy-readout__.../`
  Disjoint-seed N3-07 reruns. These artifacts verify that the low-entropy-flow readout is not an artifact of the canonical `matched-lz` seed family.

- `flow_entropy_readout_phase_matched_lz_reval/phase3-flow-entropy-readout__.../`
  N3-07 reruns against the stronger seeded `phase-matched-lz` null family. These artifacts show that the raw phase-channel scaffold can weaken while the component-normalized flow-entropy discriminator still survives.

- `robustness_matrix/phase3-robustness-matrix__.../`
  Frozen Phase 3 robustness synthesis. Each run contains:
  - `summary.json`
  - `report.md`
  - `robustness_matrix.csv`
  - `case_summary.csv`
  - `manifest.json`
  The default script arguments point to exact timestamped artifacts, not to modification-time "latest" directories.

---

## How to Reconstruct a Result

### If you want the scientific interpretation first

Read:

1. `Documentation/HSI_v2_Phase1_Live_Findings.md`
2. `Documentation/HSI_v2_Phase2_Live_Findings.md`
3. the latest `phase1-report__...md`
4. the latest `phase1-coherence__...md`
5. the latest `phase1-transport__...md`

### If you want to audit one run end to end

Read:

1. `manifest.json`
2. `phase1_summary.json`
3. `fibers/fibers_prefix.json`
4. `fibers/fibers_suffix.json`
5. `moments/moments_prefix.json`
6. `moments/moments_suffix.json`

### If you want to know whether a conclusion is canonical or provisional

Check:

- `HSI_v2_Decision_Log.md` for accepted defaults and methodological decisions
- `Documentation/HSI_v2_Phase1_Live_Findings.md` for current interpretation
- `Documentation/HSI_v2_Phase2_Live_Findings.md` for the current strict Gate 2 readout
- `Documentation/HSI_v2_Phase3_Reproducibility_Freeze.md` for the frozen Phase 3 internal diagnostic stack

---

## Current Phase 1 Taxonomy

Based on the current `3 x 1,000,000` bit batch with scales `8,12,16,20,24,28,32`:

- `B/E/I` -> coherent
- `F` -> rigid
- `M/N` -> crystalline
- `A/J/L` -> collapsed
- `K` -> trivial

This taxonomy is supported by three stacked report layers:

1. tower richness
2. tail coherence
3. transport persistence

The key point is not only that some towers persist. It is that **different kinds of towers persist for different mechanisms**.

---

## Interpretation Boundaries

What HSI v2 currently supports:

- a non-trivial projective hierarchy exists in the HSI family
- not all persistent hierarchies are equivalent
- `B/E/I` are richer than rigid or crystalline controls in the current observable stack

What HSI v2 does **not** yet support:

- a final geometric theory
- a complete causal-flow theory replacing v1 transfer entropy
- the claim that persistence alone is HSI-specific

---

## Minimal Command Reference

```powershell
# Preflight on one run
python .\hsi_v2_preflight_factor_complexity.py --variant B --iteration 20 --segment-bits 1000000 --num-segments 3 --m-min 8 --m-max 32

# Preflight summary
python .\hsi_v2_preflight_report.py --variants B,E,I,F,A,J,K,L,M

# Phase 1 on one run
python .\hsi_v2_phase1_run.py --variant B --iteration 20 --segment-bits 1000000 --num-segments 3

# Phase 1 on one strong-null surrogate
python .\hsi_v2_phase1_run.py --variant B --iteration 20 --segment-bits 1000000 --num-segments 3 --null-model shuffled --null-seed 17

# Phase 1 comparative summaries
python .\hsi_v2_phase1_report.py
python .\hsi_v2_phase1_coherence_report.py
python .\hsi_v2_phase1_transport_report.py
python .\hsi_v2_phase1_gate_map.py

# Phase 2 shell atlas pipeline
python .\hsi_v2_phase2_parent_shell_atlas_pipeline.py --profile canonical-all

# Phase 2 shell atlas sensitivity sweep
python .\hsi_v2_phase2_parent_shell_atlas_sensitivity.py --profile canonical-sensitivity

# Phase 2 same-parent jitter provenance
python .\hsi_v2_phase2_jitter_provenance.py

# Phase 2 jitter provenance sensitivity
python .\hsi_v2_phase2_jitter_provenance_sensitivity.py

# Phase 2 child-destination routing
python .\hsi_v2_phase2_child_destination_routing.py

# Phase 2 deficit-jitter visual plane
python .\hsi_v2_phase2_deficit_jitter_plane.py

# Phase 3 robustness matrix from pinned artifacts
python .\hsi_v2_phase3_robustness_matrix.py
```

---

## Recommended Reading Order

For experimental recovery:

1. `README.md`
2. `Documentation/HSI_v2_Report_and_Data_Guide.md`
3. `Documentation/HSI_v2_Phase1_Live_Findings.md`
4. `Documentation/HSI_v2_Phase2_Live_Findings.md`
5. `Documentation/HSI_v2_Phase3_Reproducibility_Freeze.md`
6. `HSI_v2_Decision_Log.md`

For paper writing:

1. `Documentation/HSI_v2_Phase1_Live_Findings.md`
2. `Documentation/HSI_v2_Phase2_Live_Findings.md`
3. latest `phase1-report__...md`
4. latest `phase1-coherence__...md`
5. latest `phase1-transport__...md`
6. `Documentation/HSI_v2_Phase3_Reproducibility_Freeze.md`
7. `HSI_v2_Decision_Log.md`

For external review:

1. `manifest.json` of the target run
2. report markdown and matching JSON
3. `Documentation/HSI_v2_Phase1_Live_Findings.md`
4. `Documentation/HSI_v2_Phase2_Live_Findings.md`
5. `Documentation/HSI_v2_Phase3_Reproducibility_Freeze.md`
6. `HSI_v2_Decision_Log.md`

For visual readout planning:

1. `Documentation/HSI_v2_Phase2_Visual_Readouts_Plan.md`
2. latest `parent_shell_atlas_sensitivity/.../summary.json`
3. latest `parent_shell_atlas_sensitivity/.../structure_sensitivity.csv`
4. latest `parent_shell_atlas_sensitivity/.../concentration_sensitivity.csv`
5. latest `parent_shell_atlas_sensitivity/.../subtype_sensitivity.csv`


### B6bu — fixed larger cohorts and direct-copy certificates

Base: `results/hsi_v2/historical_cohort_feasibility/`. `B22_fixed_provenance_20261102/selection.json` records all attempts, selected cohorts, exact coordinates, global contexts, provenance and mate supports. `coverage.json`, `copy_certificate.json`, `summary.json` and `manifest.json` describe the producer. `readout_20261102/` contains separate complete-parent literal certificates, `verification.json`, `readout_notes.json`, `cohort_coverage.png` and the additive `package_index.json`. Frozen protocol/review/validation precede execution.

Two complete 32-site cohorts; 267,911,922 locally compatible occurrences indexed, not a full globally eligible census. 44 protected selected sites have certified mates; 20 are outside the two direct copies, not independent new information. The saved `direct_copy_families` field also counts physical markers for unprotected sites, so it is not an independent sample size. No W-R association score, permutation law, historical intervention, global P or H was calculated. 415 tests; positive certificates verified through literal P and separate exact source algebra. Read [live findings](HSI_v2_B6bu_Live_Findings.md) for limits and the pending next question.


### B6bv — Q versus QP on both fixed B6bu cohorts

Base: `results/hsi_v2/provenance_weight_permutation/`. `B22_Q_QP_20261102/cohorts.json` binds the 32 selected targets of each cohort, excluding support mates. `source_certificates.json` preserves the prior exact certificates. Four `cohort{0,1}_{quarters,quarters_provenance}.json` files contain all block and complete-law histograms, labelled/content/reach multiplicities, exact moments, tails/ties and finite-law calibration. `cohort{0,1}_analysis.json` and `analysis.json` preserve every primary W and secondary Z result and the noncausal nested mean balance. `B6bt_reference_analysis.json` is historical context only.

`readout_20261102/verification.json` records raw labelled block enumeration plus packed integer-polynomial combination: 485,536 permutations, 6,321 bins, 155 checks. `readout_notes.json` adds the complete post-run algebraic mean-shift decomposition by quarter. `conditional_provenance.png`, `report_manifest.json` and `package_index.json` identify the figure and additive delivery. No new source decoding, P/H, intervention or cohort selection. Read [live findings](HSI_v2_B6bv_Live_Findings.md); conditional CDF positions are not HSI p-values or evidence of genealogical independence.

### B6bw — B23 selection, certification and Q/QP transfer

Base: `results/hsi_v2/cohort_scale_transfer/`. Four phase directories under `B23_Q_QP_20261102/` preserve separate summaries, manifests and logs. `select/` binds retained B23/B22 sources, exact copies, all admission attempts, selected coordinates and coverage. `certify/` preserves positive complete-parent literal P and separate exact interval certificates, cohort vectors and support mates. `laws/` stores all four block/complete histograms and exact W/Z analyses. `verify/verification.json` records 494,096 raw labelled block permutations, packed integer-polynomial combination, 5,148 checked bins and 155 checks.

`readout_20261102/readout_notes.json` compares all B22/B23 cohorts and checks the retrospective two-provenance mean-shift identity in every applicable quarter. `B22_B23_conditional_comparison.png`, `report_manifest.json` and additive `package_index.json` provide the delivery. 64 admissions in 68 attempts, 46 protected direct-copy targets, 18 outside, 12 distinct texts; no genealogical independence inferred. Positive certification uses 708 local P calls and 2,792 interval-summary checks; no global P/H or historical intervention. Total phase time 26.595 s, sampled peak RSS approximately 421.3 MiB. Read [live findings](HSI_v2_B6bw_Live_Findings.md); 441 tests pass, 161 frozen code identities, internal review under the Grace waiver. B24 has not run; its payload exceeds the current independent parser's 16 MiB ceiling.

### B6bx — B24 transfer and the six-cohort balance

Base: `results/hsi_v2/cohort_b24_transfer/`. Fresh `B24_Q_QP_20261102/{select,certify,laws,verify}/` directories use the same phase artifact layout as B6bw, with separate manifests and captured logs. The existing `interiteration_lineages_binary.binary` uses an explicit 128 MiB input budget; old readers and all 161 predecessor code identities remain intact. Source/copy identities bind retained B24 against the entire retained B23 word. `select/selection.json` records 66 attempts and 64 admissions; `coverage.json` exposes two complete variable cohorts, 46 protected targets, 18 outside and no cross-cohort physical target repeat. Ten distinct words across 64 targets do not imply independent information. Positive certificates use 688 local P calls and 2,934 exact interval-summary checks.

`laws/` preserves every block and complete-law histogram, all W/Z analyses and multiplicities. `verify/verification.json` records 494,096 raw labelled block permutations, integer-polynomial combination, 6,579 checked bins and 155 checks. `readout_20261102/readout_notes.json` contains all six B22/B23/B24 comparisons and exact quarter mean-shift identities; the joint figure, report manifest and additive package accompany it. No pooled historical test or causal interpretation. 452 tests pass; total phase time 208.219 s, sampled peak approximately 2,039.5 MiB, no ceiling hit. Read [live findings](HSI_v2_B6bx_Live_Findings.md). STOP after the joint balance; no further experiment has been prepared or executed.

### B6by A — matching the saved material and dependency-path inventories

Base: `results/hsi_v2/common_inventory_comparison/`. `B22_B23_B24_matched_20261102/match/` binds the old selections, certificates and law cohorts in `source_certificates.json`, enriches exact target words and rank paths in `cohorts.json`, and retains previous analyses in `reference_analyses.json`. `cohort{0,1}_match.json` records every block's common-signature counts by size, all maximal signatures, chosen marginal inventories, deterministic representatives and every historical subset realizing the chosen signatures. `cohort{0,1}_analysis.json` contains empty-support/degenerate status, any common laws, all depth-specific original positions and exact alternate-subset residual ranges. Margins are matched separately; full surrounding trees and joint content/context pairs are not matched.

`verify/verification.json` records independent size-first enumeration of 3,952 subsets and raw labelled/polynomial checks of the singleton laws: 6 block permutations and 24 coefficient checks. The first matched triple is empty; the second retains only one W=67/Z=27/R=0 target per depth. No other subset under these constraints has a variable QP statistic. This is a verified feasibility boundary, not an empirical zero or a composition explanation. 474 tests pass, including opposite-coupling synthetic cases and explicit limits of inherited source validation. Time 1.172 s, sampled peak approximately 46.9 MiB. `readout_20261102/` holds notes, `common_inventory_coverage.png`, report manifest and additive package. Read [live findings](HSI_v2_B6by_Live_Findings.md). No new source decoding, P/H, intervention or cohort search.


### B6bz A — fixed common-support banks and directed certificates

Base `results/hsi_v2/common_support_bank/`; run `B22_B23_B24_fixed_bank_20261102/`. `bank22/`, `bank23/`, `bank24/` retain all 1,024 attempts, admissions/rejections, global contexts, literal candidates and partial direct-copy ancestry in `bank.json`; source bindings and parse metadata accompany each bank. `match/matching.json` retains exact material/path catalogs, all common pair signatures, physical multiplicities and predetermined representatives for every quarter/provenance block. `cert22/`, `cert23/`, `cert24/` hold literal and full-path certificates for 12 witnesses each. `verify/verification.json` records all-pair and fixed-attempt verification. Every phase has a frozen-code and predecessor-manifest chain; no source score was calculated.

`readout_20261102/` contains notes, `direct_copy_families.json`, `common_support_coverage.png`, report manifest and additive package. Six occupied blocks all have common nondegenerate support; six other blocks are empty. 1,741 signatures are counted per block, not independent observations. No shared direct-copy anchors were found in the bank, but unknown/internal repetition remains. 495 tests; 272,648 pairs checked; 522 exact interval queries; 414 local literal P calls. Phase total 199.032 s, sampled peak 2,043.1 MiB, no ceiling hit. Read [live findings](HSI_v2_B6bz_Live_Findings.md). Same 12 witnesses per depth could support a subsequent small matched conditional contrast; that stage has not run.


### B6ca — all 64 assignments on the immutable B6bz witnesses

Base `results/hsi_v2/matched_pair_assignments/`; run `B22_B23_B24_64_assignments_20261102/`. `enumerate/source_certificates.json` binds the original B6bz selections and positive literal/path certificates; `cohorts.json` retains the 36 original witness IDs, literal contents, rank paths, weights, reaches and ancestry. `analysis.json` stores all 64 canonically labelled assignments for each depth, block contributions, W/Z histograms with multiplicities, moments, tails/ties/quantiles, original positions, normalized residuals and exact cross-depth block balances. Do not interpret a mask as relative to each original: donor and destination orders are common to all depths. The original masks are 36, 1 and 55.

`verify/verification.json` records 192 physical-order permutations, 192 canonical states checked, six polynomial products and 270 histogram coefficients. Extraction/rational rendering/balance assembly are shared and disclosed. `readout_20261102/` holds notes, `matched_assignment_contrast.png`, report manifest and additive package. W originals S=279/277/367 share reference mean 298 and denominator 428: residuals −19/428, −21/428, +69/428. B24 has 61 lower, 2 tied, 1 higher assignment, not a historical p-value. Same margins, different original coupling in this pilot; not a causal composition explanation of prior cohorts. 520 tests; total phases 1.094 s and sampled peak 35.6 MiB; no new source decoding/P/H/intervention. Read [live findings](HSI_v2_B6ca_Live_Findings.md). STOP; no alternate-representative study has run.

### B6cb A — exhaustive representatives of the six unchanged inventories

Base `results/hsi_v2/representative_sensitivity/`; run `B22_B23_B24_all_representatives_20261102/`. `prepare/catalog.json` records all 104 involved groups, 115 physical pairs and original indices; `reference.json` keeps the unchanged B6ca 64-assignment law. `cert22/`, `cert23/`, `cert24/` contain directed literal/path certificates for all 40/31/33 groups. `enumerate/B{22,23,24}_cohorts.json` retain every Cartesian choice, compatibility, mask, partial direct-copy repetition flag, all 64 mask counts and exact W/Z histograms. `analysis.json` contains fixed-reference residuals, physical-frequency summaries, original positions, block orientations and finite cross-depth differences.

All 12,096/2,100/28,800 cohorts are compatible; only 2/2/1 masks occur. W residual ranges are [−45/428,−19/428], [−21/428,−9/428], and {+69/428}; signs invariant, B22/B23 ordering not invariant. These are overlapping physical cohorts, not independent samples, and the inventory scope remains fixed. `verify/verification.json` checks all pairs/cohorts via separate joins, recursion and sorted-interval checks; rational summaries and difference assembly are shared. Certificates total 1,424 source queries, 128,842 context characters and 1,168 local P calls. 539 tests pass, six phases total 83.750 s, sampled peak 2,004.1 MiB. No new H/global P/interventions/candidates. `readout_20261102/` holds notes, `representative_sensitivity.png`, report manifest and additive package. Read [live findings](HSI_v2_B6cb_Live_Findings.md). STOP; alternate-inventory sensitivity has not run.


### B6cc A — eight fixed alternative inventory panels

Base `results/hsi_v2/inventory_sensitivity/`; run `B22_B23_B24_eight_inventories_20261103/`. `prepare/selection.json` records the eight fixed indices per block, marginal signatures, first coordinate-ordered representatives, all selected records and global conflicts. The selector uses floor(j*(m−1)/8), j=1..8, with the original signature index 0 excluded. All eight panels are compatible; no replacement. `cert22/`, `cert23/`, `cert24/` certify all 76/76/80 distinct groups. `analyze/cohorts.json` retains the 24 cohorts; `analyses.json` holds all eight panel-specific references, canonical states, W/Z histograms, moments, original positions and block differences; `panel_summary.json` retains all outcomes, sign/order counts and shared-ID multiplicities.

B24 exceeds both other depths in panels 3/4/6, but the old negative/negative/positive pattern occurs in 0/8. B24−B22 signs: 6 positive, 1 tie, 1 negative; B24−B23: 4 positive, 4 negative. Panel 7 has delta S_W −92/−40 against B22/B23. These deterministic panels share groups; frequencies are not population probabilities. Only one physical witness per signature/depth is used, and B6cb's exhaustive representative result is not transferred to these new inventories. `verify/verification.json` checks all 144 selected pairs, 1,536 physical/canonical assignments, 48 polynomial products and 2,244 coefficients. Rational presentation, extraction and summary assembly are shared and disclosed. Certificates: 3,250 queries, 1,753,008 context characters, 3,008 local P calls. 560 tests; phases total 105.422 s, sampled peak 2,007.3 MiB. No H/global P/interventions/new candidates. `readout_20261103/` holds notes, `inventory_sensitivity.png`, report manifest and additive package. Read [live findings](HSI_v2_B6cc_Live_Findings.md). STOP; no follow-up representative study has run.


### B6cd A — all representatives of B6cc panel 7

Base `results/hsi_v2/inversion_sensitivity/`; run `B22_B23_B24_panel7_all_representatives_20261103/`. `prepare/matched.json` binds unchanged panel 7 signatures (B6bz indices 471/117/191/378/7/351); `catalog.json` records all physical pairs/IDs/original indices, and `reference.json` retains the exact panel-specific 64-assignment law. `cert22/`, `cert23/`, `cert24/` certify all 41/47/43 groups. `enumerate/B{22,23,24}_cohorts.json` retain every choice, compatibility, mask and partial copy repetition, all 64 mask counts and W/Z histograms. `analysis.json` holds physical-frequency summaries, original positions, block orientations, exact Cartesian differences and strict inversion verdict. The centre is not refitted: total W=1338, E(S_W)=669; total Z=564, E(S_Z)=282.

All 4,950/51,840/75,600 cohorts are compatible, with 8/8/4 masks. No original sign is invariant. W residual ranges: [−19/446,+77/1338], [−79/1338,+5/1338], [−77/1338,+37/1338]. B24−B22 range [−77/669,+47/669]; B24−B23 [−41/669,+58/669]. Both have either sign and no ties. These are dependent physical combinations, not independent replicates or population probabilities. `verify/verification.json` verifies all 185 pairs and 132,390 cohorts, and checks universal inversion independently through score extrema; rational summaries and difference histogram assembly are shared. `readout_20261103/extreme_witnesses.json` contains exact attaining masks, pair indices and cohort IDs, alongside notes, `inversion_sensitivity.png`, report manifest and additive package. 586 tests pass; 1,700 source queries, 879,021 context characters and 1,738 local P calls; phases total 145.346 s, sampled peak 2,004.8 MiB. No H/global P/interventions/new candidates. Read [live findings](HSI_v2_B6cd_Live_Findings.md). STOP; no subsequent synthesis or experiment has run.

- 2026-11-05: [B6dj — referència de còpia 2 viable en les sis cel·les](HSI_v2_B6dj_Live_Findings.md).

- 2026-11-05: [B6dk — primer pilot de referència en còpia 2](HSI_v2_B6dk_Live_Findings.md).

- 2026-11-05: [B6dl — dos lots de còpia 2 i balanç del bloc](HSI_v2_B6dl_Live_Findings.md).

- 2026-11-06: [B6dm - contextual forecast preparation stopped at certificate coverage](HSI_v2_B6dm_Live_Findings.md);922 sites,48 missing certificates,zero draws or original scores.

- 2026-11-06: [B6dn - complete fixed cohort certification](HSI_v2_B6dn_Live_Findings.md);922 sites preserved,18 recovered and30 new directed certificates.

- 2026-11-06: [B6do - numerical preparation insufficient](HSI_v2_B6do_Live_Findings.md);all16 model batches fail ESS,zero target original scores.

- 2026-11-06: [B6dp - balanced proposal qualifies6/8 cohorts](HSI_v2_B6dp_Live_Findings.md);global preparation insufficient,two estimates pending,zero target scores;block checkpoint.

- B6dq (2026-11-06): [all context forecasts numerically qualified](HSI_v2_B6dq_Live_Findings.md); target originals still closed.

- B6dr (2026-11-06): [frozen context-prediction contrast](HSI_v2_B6dr_Live_Findings.md); criterion fails in both lots, full domain retained.

- B6ds (2026-11-06): [finite5x8table sufficiency and block recap](HSI_v2_B6ds_Live_Findings.md); exact observable limit, no predictor rescue.

- B6dt (2026-11-06): [saved table-lineage feasibility](HSI_v2_B6dt_Live_Findings.md); exact copy transport, no selected longitudinal links.


B6du (2026-11-06): full40type census B22/B23/B24; exactcopybalance and posthoc pathcorrespondence, negative predictor unchanged. See HSI_v2_B6du_Live_Findings.md and canonical docs/HSI_v2_B6du_Global_Type_Census_Readout_20261106.md.


B6dv (2026-11-06): two prespecified pathimages; primary2/4 and directional failure retained. See HSI_v2_B6dv_Live_Findings.md and docs/HSI_v2_B6dv_Path_Rule_Extension_Readout_20261106.md.


B6dw (2026-11-06): exact signed saved-count balance with cancellation; no predictionrepair. See HSI_v2_B6dw_Live_Findings.md and docs/HSI_v2_B6dw_Signed_Path_Balance_Readout_20261106.md.


B6dx (2026-11-06): [transformació conjunta exacta sota P](HSI_v2_B6dx_Live_Findings.md); desplaçament de contingut, ancoratge al pare i flancs necessaris. Verificació sintètica; cap nou recompte històric.


B6dy (2026-11-06): [testimoni històric conjunt realitzat](HSI_v2_B6dy_Live_Findings.md); primera ocurrència prefixada en B22 F0→F1, flancs i context complet certificats; abast de reconstrucció retinguda, sense inferència de freqüències.


B6ea (2026-11-10): [certificat de dues unions](HSI_v2_B6ea_Live_Findings.md); mateix motiu ancestral de rang9 reduït a8 i incorporat al context nou.


B6eb (2026-11-10): [cens de65unions](HSI_v2_B6eb_Live_Findings.md);461grups físics,396reaparellaments i65parelles conservades. Cens d’extrems, no transport complet.


B6ec (2026-11-10): [suport de65parelles conservades](HSI_v2_B6ec_Live_Findings.md);4transports complets i61casos amb buits, sense confondre suport amb paraula.


B6ed (2026-11-10): [perfil global H/P i síntesi del bloc](HSI_v2_B6ed_Live_Findings.md); totals pròxims i cua sensible al procediment. P arriba a rang 21 i H a 27 sobre el mateix F0 històric. Recapitulació canònica: docs/HSI_v2_B6ea_B6ed_Synthesis_20261110.md, a l’arrel del workspace. Cap nova etapa en execució.


B6ee (2026-11-10): [derivació del perfil Fibonacci i frontera](HSI_v2_B6ee_Live_Findings.md). Regla de còpia/acumulació → recurrència exacta; embolcall supervivent certificat. Controls AND/XOR mostren que el perfil no determina el contingut. Prova i readout canònics en docs/HSI_v2_B6ee_Profile_Derivation_20261110.md i docs/HSI_v2_B6ee_Profile_Derivation_Readout_20261110.md a l’arrel del workspace.


B6ef (2026-11-10): [disposició amb còpies coherents](HSI_v2_B6ef_Live_Findings.md). Pilot sintètic:36/16/1 assignacions, sensibilitat de veïnatge i invariància a còpia; singleton separat d’insensibilitat. Cal definir la genealogia condicionada abans d’un contrast històric. Readout canònic: docs/HSI_v2_B6ef_Coherent_Arrangement_Readout_20261110.md a l’arrel del workspace.


B6ei (2026-11-10): [suport de màscares en finestres més àmplies](HSI_v2_B6ei_Live_Findings.md).48finestres,3147ocurrències,31textos/31màscares, cap alternativa en rangs2..5 observats. Reconstrucció separada completa; negatiu limitat a la selecció.


B6ej (2026-11-10): [suport històric amb màscara i composició iguals](HSI_v2_B6ej_Live_Findings.md).35suports certificats,27parells físics/8parells de textos; amb igual nombre d’uns,15/2. Rang1, evidència exposada reconciliada; cap mobilitat genealògica ni novetat dinàmica certificada. Continuació validada, aturada anterior conservada.


B6ek (2026-11-10): [mobilitat amb còpies conjuntes en projecció declarada](HSI_v2_B6ek_Live_Findings.md).85bits:2orígens/2assignacions;127bits:falta segon contingut dins del domini. Genealogia de reconstrucció B6ag, inventaris declarats i context estructural; no genealogia causal única ni T.


B6el (2026-11-10): [fixed flank sensitivity](HSI_v2_B6el_Live_Findings.md). Original294/337 versus coherent swap296/337; two-state conditional sensitivity, not exceptional-order or dynamic-persistence evidence. Results: results/hsi_v2/flank_assignment/.


B6em (2026-11-10): [descendants and cuts](HSI_v2_B6em_Live_Findings.md). Local B23-state swap: saved complete-leaf certificates imply equal transformed suffix, while two direct B24 copies retain the flank contrast. Conditional deduction, no new H run or ancestral B22 trajectory. Results: results/hsi_v2/descendant_cuts/.


B6en (2026-11-10): [coherent controls at cuts](HSI_v2_B6en_Live_Findings.md). Fixed-bank feasibility: 12 candidates among 117 eligible origins; first pair and four mandatory images certified. Partial target image, no H-survival claim. Results: results/hsi_v2/cut_control_support/.


B6eo (2026-11-10): [fixed coherent pair trim response](HSI_v2_B6eo_Live_Findings.md). Eight input differences give ten images: eight same-AND memberships and two trimmed copies, zero retained differences. Exact H(W) equality for local fixed-complement swap; not next-frame/B24. Results: results/hsi_v2/fixed_pair_trim_response/.

- [B6ep fixed candidate responses](HSI_v2_B6ep_Live_Findings.md): B6ep: twelve fixed coherent-copy controls, seven exact erasures and five certified responses (Hamming distances 4, 2, 2, 2, 2); no unresolved case. Separate interventions in H(W), not independent samples or actual next-frame/B24 evidence.

- [B6eq actual historical frame](HSI_v2_B6eq_Live_Findings.md): B6eq: the same twelve coherent-copy controls in actual frame (W0)1; one certified response of four bits, eleven exact erasures, no unresolved cases. Actual dispatch11 outer/513 inner; separate internal checker. Later-pass persistence and complete B24 are not established.

- [B6er second historical pass](HSI_v2_B6er_Live_Findings.md): B6er: the four fixed B6eq survivors jointly collapse in one seam-crossing 105-bit leaf; exact second-H distance zero. All twelve fixed interventions agree by H2 (eleven by prior H1 equality), while accumulated literal copies remain distinct. Separate internal checker; no universal-erasure claim.

- [B6es copy / transient / aggregate recap](HSI_v2_B6es_Live_Findings.md): reviewed synthesis and analytical next-direction proposal; no new historical experiment.

- [B6et joint AND feasibility](HSI_v2_B6et_Live_Findings.md): B6et: exact joint coherent-assignment activation criterion and seven illustrative support domains (17 assignments), independently checked. Cooperative activation, constraint-forced blocking and constant collective sums distinguished; no historical H realisation or new historical cohort claimed.

- **B6eu (2026-11-11):** [Coherent historical joint family](HSI_v2_B6eu_Live_Findings.md). All126 assignments of10 origins certified using saved files;2 whole F1 words with equal ones,1 whole H2 word;59 fixed zeros block activation. Complete joint dependency map, no new source decode. Results: `results/hsi_v2/historical_joint_family/`.

- **B6ev (2026-11-11):** [Complete AND capacity obstruction](HSI_v2_B6ev_Live_Findings.md).91 required distinct bits from a127-bit/54-one source force at least37zeros; all169 saved donor records screened,19same-mask records/5texts leave at least53prefix zeros. Target-only impossibility in declared envelopes, no new H/source run. Results: `results/hsi_v2/and_capacity_certificate/`.

- **B6ew (2026-11-11):** [Fixed seam capacity search](HSI_v2_B6ew_Live_Findings.md). One new113-bit context, no intervention support in saved117-origin pool; two inherited complete AND0s additionally block same-composition expansions. No informative capacity pass or joint search; existence of another activatable context remains open. Directed B23 prefix, no fullH/B24.

- **B6ex (2026-11-11):** [Broader fixed seam cohort](HSI_v2_B6ex_Live_Findings.md).15joins/4newtargets;2invariantAND0,2control-support blockers. Neworigin118pool gives real28≤44 capacity pass but singleton text/5nonprimitive fixedzeros prevent activation. No joint solver or positivewitness; analytical control-support extension proposed.


### B6ey — maximal bit-run controls (2026-11-12)

387 origins/774 linked sites;269 nonprimitive in24classes alltext-unique within(kind,length,ones), factor1. Primitive family12960 assignments; both fixed targets blocked by capacity40>20 and9>5. Graph verifies82copied tokens andwholepool. No completeH/B24 orprobabilityclaim. Canonical: docs/HSI_v2_B6ey_Bit_Run_Controls_Readout_20261112.md; results/hsi_v2/bit_run_controls/; Documentation/HSI_v2_B6ey_Live_Findings.md.


B6ez (2026-11-12): cataloginjectivity lemma; finiteconstructioncensus NOTRUN, lateattemptblockedtimeguard. See Documentation/HSI_v2_B6ez_Live_Findings.md andresults/hsi_v2/bit_run_uniqueness/.


### B6ez renewal — verified, 2026-11-12

Superseding executionstatus only, originalstoppedattempt retained: all22depths0..21 completed, independentautomaton/literal0..8/summarycheckPASS. Catalogmisses1/2/3 at19/20/21, zero marginalcollisions atallfixedroots. No all-depth/hybrid inference. Readout: docs/HSI_v2_B6ez_Bit_Run_Uniqueness_Renewal_Readout_20261112.md. Live: Documentation/HSI_v2_B6ez_Renewal_Live_Findings.md. Results: results/hsi_v2/bit_run_uniqueness_renewal/.


### B6fa — Terminal-zero mechanism (2026-11-12)

Paired factual/always-zero recurrence, depths 0–21, verified. Omitting zeros from step 17 explains the three fixed exceptions by an exact source recurrence and genealogy. Always-zero removes catalog misses in the fixed domain; both policies retain per-root marginal uniqueness. At depth 21, physical nonprimitive counts agree but distinct texts are 57 versus 41. No all-depth or hybrid H claim. See Documentation/HSI_v2_B6fa_Live_Findings.md, canonical docs/HSI_v2_B6fa_Terminal_Zero_Origin_Readout_20261112.md and results/hsi_v2/terminal_zero_origin/.


### B6fb — Fixed-schedule all-depth uniqueness (2026-11-12)

Structural induction, internally reviewed: every maximal binary run of every globally projected frame is unique at its (length, ones) within a fixed terminal schedule. Scope excludes naked snapshots, arbitrary substrings, schedule pooling and hybrid H; it does not determine order or relations between runs. All 1,728 bounded comparisons and two negative scope controls verified. See Documentation/HSI_v2_B6fb_Live_Findings.md, canonical docs/HSI_v2_B6fb_Fixed_Schedule_Uniqueness_Proof_20261112.md and its Readout, and results/hsi_v2/nonprimitive_uniqueness/.


### B6fc — 2026-11-12

Bounded synthetic H closure pilot: 72 fixed geometries and three references fully verified. Zero within-output nonprimitive equal-margin collisions under actual H; no-trim ablation collides in 39 cases. H differs from P in all 72 sweep cases, which does not establish nonuniqueness. No historical-scale claim. See `Documentation/HSI_v2_B6fc_Live_Findings.md` and `results/hsi_v2/hybrid_closure/`.


### B6fd — Retained fragment adjacency, 2026-11-12

Exact retained-fragment reconstruction and an exhaustive finite F4 H family: 514 of 7,750 geometries contain within-output equal-margin nonprimitive word collisions; 67 positive outputs are balanced. All 7,825 new and saved cases verified. The selected 0010/0100 witness uses the no-drop branch and also occurs without trim. No historical-scale or admissible-control claim. See [live findings](HSI_v2_B6fd_Live_Findings.md) and `results/hsi_v2/fragment_adjacency/`.


### B6fe — Balanced trim collision, 2026-11-12

Fixed F4 19/12 certificate: 0010101 and 1010100 share margins 7/3. A 12-token trim removes 10 duplicate images plus external 0). Restoring the full 12-token gap preserves balance and removes all nonprimitive collision classes, with other deletions unchanged. Exact identity and restoration verification passed; restoring only external 0) is not yet tested. See [live findings](HSI_v2_B6fe_Live_Findings.md) and `results/hsi_v2/trim_collision/`. Synthetic mechanism only.


### B6ff — External two-token restoration, 2026-11-12

Restoring only external `0)` in the fixed 19/12 case removes all nonprimitive margin collisions while preserving the ten duplicate-image deletions and every other deletion. The first selected chain splits, the second persists; final/minimum parenthesis balance becomes -1. Independent identities, dual construction and whole-word scans passed. This is not a balanced repair or historical control. See [live findings](HSI_v2_B6ff_Live_Findings.md) and `results/hsi_v2/excess_trim/`.


### B6fg — Separate token restoration, 2026-11-12

Restoring the external zero alone or closing parenthesis alone removes all nonprimitive collision classes in the fixed case. Zero-only lengthens the word to 8/3 and preserves the exact parenthesis sequence, but is not a prefix drop. Close-only preserves the binary sequence and splits the word, with balance -1. Both keep 107 deletion identities. Original/joint endpoints reused; two new arms verified. See [live findings](HSI_v2_B6fg_Live_Findings.md) and `results/hsi_v2/single_token_trim/`. No historical or inventory-preserving-control claim.


### B6fh — Input donor support, 2026-11-12

Complete F4 census: 13 groups, 26 maximal runs, 11 mask/length classes. Two run classes supply 44 distinct-word disjoint pairs; complete groups have no donor diversity. A pre-execution correction removed unnecessary per-site ones matching. Five fixtures and independent source/census verification passed. Donor support exists, but copy coherence, enclosing inventories, output margins and collision variation remain untested. No H run. See [live findings](HSI_v2_B6fh_Live_Findings.md) and `results/hsi_v2/donor_support/`.


### B6fi — Copy and inventory rigidity, 2026-11-12

All2,048 full-circuit assignments of11 birth bits were enumerated; only the original preserves the F4 maximal-run inventory. Independent genealogy/search checks pass. A separate consensus proof fixes18/19 origins without AND; exact total ones fixes the sole final bit, proving the direct-copy/inventory domain is also a singleton. The raw consensus test remains labelled incomplete; conservation is a distinct analytic corollary. No H/output collision test. See [live findings](HSI_v2_B6fi_Live_Findings.md) and `results/hsi_v2/copy_inventory/`.


### B6fj — Post-H inventory feasibility, 2026-11-12

The saved F4 H19/12 state remains a singleton: only the original survives direct-copy constraints among 5,400 inventory redistributions, and only one birth assignment/source survives among 2,048 full-circuit assignments. Independent checks agree. Donor consensus anchors 25/27 retained origins; complete word membership and multiplicities explain the remaining bits. Its raw incomplete flag is retained. No subsequent H or collision-variation test. See [live findings](HSI_v2_B6fj_Live_Findings.md) and `results/hsi_v2/post_h_inventory/`. The result is finite and source-specific.


### B6fk — Prefixed post-H feasibility ladder, 2026-11-13

Six saved F4/F5/F6 × inner16/32 states, overlap4, all certify only the original C1 word through independently checked copy/inventory deductions. No exhaustive assignment search was needed or performed; four spaces exceed the old enumeration caps. All six masks are unbalanced, so this is not a balanced-tree replication. C2 output uniqueness follows by inclusion/membership, with birth counts uncomputed. See [live findings](HSI_v2_B6fk_Live_Findings.md) and `results/hsi_v2/post_h_ladder/`. No next H or collision test; no replacement or unresolved case.


### B6fl — Balanced post-H selection, 2026-11-13

The prefixed selector validates 36 balanced cases in the 72-sweep bank and selects six depth/outer strata. Every selected case certifies a singleton C1 output. Two F4 cases share the same word, so six geometry cases represent five distinct outputs; 30 balanced cases remain untested. 180 checked deductions fix 366 run slots, with no exhaustive enumeration or raised caps. C2 output singleton follows by inclusion/membership; birth counts uncomputed. See [live findings](HSI_v2_B6fl_Live_Findings.md) and `results/hsi_v2/balanced_post_h_ladder/`. No next H, collision contrast or universal-rigidity claim.


### B6fm — constraint sufficiency (2026-11-13)

Observed run vocabulary and copies leave at most one suffix bit free in the six fixed B6fl cases; total output ones closes that freedom. Exact multiplicities unnecessary in this conditional hierarchy. Read `Documentation/HSI_v2_B6fm_Live_Findings.md`; canonical parent-workspace readout `docs/HSI_v2_B6fm_Constraint_Sufficiency_Readout_20261113.md`; results `results/hsi_v2/constraint_sufficiency/`. Internal validation, no universal claim.


### B6fn — positional reconstruction criterion (2026-11-13)

Same six B6fl geometry cases: positional donor supports and certified copies have exactly the same complete word sets as whole donor vocabulary plus copies. All copy classes are anchored by a unanimous donor coordinate, except the final suffix in five cases; total ones resolves it. Read `Documentation/HSI_v2_B6fn_Live_Findings.md`; canonical parent-workspace readout `docs/HSI_v2_B6fn_Positional_Sufficiency_Readout_20261113.md`; results `results/hsi_v2/positional_sufficiency/`. Six geometries/five words, finite retrospective constraint result, not an HSI universality claim.


### Recapitulació científica completa fins a B6fn — 2026-11-13

Llegir primer `Documentation/HSI_v2_Complete_Research_Recap_Live_Findings_20261113.md`. Síntesi canònica al workspace pare: `docs/HSI_v2_Complete_Research_Recap_20261113.md`; annex `docs/HSI_v2_Complete_Research_Recap_Source_Index_20261113.md`. Cobreix antecedents HSI v2, B22/B23/B24 i les 171 etapes B6 fins a B6fn, separant demostracions condicionades, certificats finits, observacions i preguntes obertes. Fonts/identitats: `results/hsi_v2/complete_research_recap/20261113/`. Documentació retrospectiva, cap nou experiment o canvi de manuscrit.


### Definició de l’organització contingut–context — B6fo, 2026-11-13

Disseny i revisió interna, sense execució: `docs/HSI_v2_B6fo_Content_Context_Target_Definition_20261113.md` fixa coincidència de zeros en dependències de reducció, controls de còpies/composició i diagnòstic físic separat sota H. Revisió: `docs/HSI_v2_B6fo_Content_Context_Target_Internal_Review_20261113.md`. Paquet: `results/hsi_v2/content_context_target/definition_20261113/`. El pilot instrumental continua pendent de contracte i codi revisats.


### B6fp pilot de contingut i context — 2026-11-13

Pilot sintètic complet i revisat:14 casos, controls A/B, indicador C i resposta física Y. Preservar zeros de cada tram fixa tots els AND primitius d’una passada H; C i Y poden variar per mecanismes diferents. Recuperació: `Documentation/HSI_v2_B6fp_Content_Context_Pilot_Live_Findings_20261113.md`, informe canònic `docs/HSI_v2_B6fp_Content_Context_Pilot_Readout_20261113.md` i `results/hsi_v2/content_context_pilot/`. Cap aplicació històrica executada.


### B6fq — incidències de còpia dels sis casos guardats (2026-11-13)

Sis casos petits construïts, revisats internament: quatre sense suport per a C i dos F6 amb C variable sota A. Amb B, les restriccions de còpia i zeros per tram fixen tota l’assignació en els sis casos. Resultat finit; no és una mesura de B22/B23/B24. Llegir `Documentation/HSI_v2_B6fq_Saved_Copy_Incidence_Live_Findings_20261113.md`; informe canònic al workspace pare `docs/HSI_v2_B6fq_Saved_Copy_Incidence_Readout_20261113.md`; paquet reproduïble `results/hsi_v2/copy_incidence/delivery_manifest_20261113.json`.
