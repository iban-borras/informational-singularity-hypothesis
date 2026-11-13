# B6n Core response and exception inventory

Date: 2026-10-26. Status: authorized execution and computational checks complete; Grace's bounded combined scientific review pending.

The reduced clock/context state matched an independent literal oracle on all 2,055 fixed main cases and 10 directed cases at horizons 0–8: 18,585 case-horizon comparisons, zero mismatches. Of the main cases, 2,040 contain informative context; 15 are empty-context controls. There are 4,065 checked context-collapse events. The separate updater reads serialized reduced states only, without importing the case builder or oracle.

The candidate analytical sufficiency proposition concerns the survival and collapse value of initially labelled external context under ideal simultaneous pruning P. A same-state pair has different context survival under chunked/trimming H, explicitly refuting extension of this descriptor to that H geometry. Neither result predicts historical HSI density, establishes minimality, or identifies a physical complexity threshold.

The inventory read 27 compact JSON/CSV inputs (10,938,255 bytes), with no source payload or SQLite reads. It reconciles 668 classes / 5,900 labelled rows, including 34 mismatch classes / 61 rows / 32 distinct global first-witness coordinates. Component addresses and plan/grammar/score references form the same 34-class partition; they do not reduce it to fewer causal families. Two classes contain an additional mismatched core not located by the compact first-witness export. Bands 24–38 are scales of the B23 census, not iterations.

Validation: 72 tests and 112 subtests PASS. Synthetic prepare+evaluate recorded 2.653 active seconds and 72.66 MiB sampled aggregate peak RSS; inventory summary recorded 1.094 seconds and 76.75 MiB. These are small-bank measurements, not general runtime bounds. Resource stops explicitly report `resource-unresolved`.

## Reading order

1. [Canonical scientific readout](../../docs/HSI_v2_B6n_Core_Response_And_Exception_Inventory_Readout_20261026.md).
2. [Approved proposal](../../docs/HSI_v2_B6n_Minimal_Predictive_State_Proposal_v0.1.md) and [implementation note](../../docs/HSI_v2_B6n_Implementation_20261026.md).
3. [Synthetic summary](../results/hsi_v2/minimal_predictive_state/synthetic_20261026_evaluation/summary.json), [directed witnesses](../results/hsi_v2/minimal_predictive_state/synthetic_20261026_evaluation/directed_checks.json), [prepare manifest](../results/hsi_v2/minimal_predictive_state/synthetic_20261026/manifest.json) and [evaluation manifest](../results/hsi_v2/minimal_predictive_state/synthetic_20261026_evaluation/manifest.json).
4. [Inventory summary](../results/hsi_v2/minimal_predictive_state/inventory_20261026/summary.json), [witness groups](../results/hsi_v2/minimal_predictive_state/inventory_20261026/witness_groups.json), [dependency gaps](../results/hsi_v2/minimal_predictive_state/inventory_20261026/dependency_gaps.json) and [inventory manifest](../results/hsi_v2/minimal_predictive_state/inventory_20261026/manifest.json).
5. [Fibonacci necessity and scope](../../docs/HSI_v2_Fibonacci_Necessity_And_Scope_20261026.md), distinguishing established D-0156 from its new auxiliary counteroperator pending review.

Public entry points: `hsi_v2_b_core_response_state.py` (explicit prepare/evaluate stages) and `hsi_v2_b_core_exception_inventory.py`. Reproduction requires a fresh output directory and a newly computed prepare-manifest hash. Completed runs are preserved; no heavy B6m rerun, new generation, B24 intervention or additional source reading follows automatically.
