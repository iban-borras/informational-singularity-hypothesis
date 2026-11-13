# B6o Autonomous interval-state response

Date: 2026-10-26. Status: implementation, internal validation and fixed synthetic execution complete; one bounded combined Grace review pending.

The autonomous serialized state preserves exact labelled masks and conservative zero-count intervals under the specified historical H. All 6,996 cases / 34,980 case-horizon comparisons pass structural, schedule, per-run value-containment and lossless-control checks. This is finite verification; the analytical containment argument is separate.

In the complete response panel, halo 0 determines 52/80 retained collapse events. The remaining 28 are irreducibly ambiguous within the encoded initial classes, with no excess abstract ambiguity observed in that panel. Halo 1 determines 80/80 while losing initial bit order in 16/32 cases; its aggregate initial codec cost equals the lossless control (1,248 bytes). Halo 2 is lossless in this panel. These results establish neither a universal minimum nor long-horizon exact values or historical HSI prediction.

Only 540/6,996 cases have retained collapse events; 6,456 do not. There are 984 local events, 844 retained. Counts across halos, cases and horizons are not independent statistical replicates. Validation: 99 tests and 91 subtests pass. Recorded cumulative active time: 7.104 seconds; sampled aggregate peak RSS: 103.61 MiB; one update worker. No historical source payload or SQLite reads occurred.

## Recovery

1. [Canonical scientific readout](../../docs/HSI_v2_B6o_Autonomous_Interval_State_Readout_20261026.md).
2. [Fixed contract](../../docs/prereg/HSI_v2_B6o_Autonomous_Interval_State_v0.1.md) and [analytical preparation](../../docs/HSI_v2_B6o_Cut_Response_Analytical_Preparation_20261026.md).
3. [Evaluation summary](../results/hsi_v2/cut_response_state/synthetic_A_20261026_evaluation/summary.json), [case results](../results/hsi_v2/cut_response_state/synthetic_A_20261026_evaluation/case_results.json) and [complete response classes](../results/hsi_v2/cut_response_state/synthetic_A_20261026_evaluation/response_classes.json).
4. [Prepare manifest](../results/hsi_v2/cut_response_state/synthetic_A_20261026/manifest.json), [evaluation manifest](../results/hsi_v2/cut_response_state/synthetic_A_20261026_evaluation/manifest.json) and [review package index](../results/hsi_v2/cut_response_state/readout_A_20261026/package_index.json).

Public runner: `hsi_v2_b_cut_response_state.py`. Prepare and evaluate are separate explicit stages; evaluate binds the prepare-manifest SHA. Reproduction uses a new output directory. Completed artifacts, Level 0 and manuscript remain unchanged; no historical payload reading, new HSI generation or B24 intervention follows automatically.
