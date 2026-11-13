# B6ao v0.2 live findings — frozen E transfers, with event-specific scope

2026-10-31. Complete and internally validated under Grace waiver. [Canonical readout](../../docs/HSI_v2_B6ao_v02_Fixed_Predictor_Readout_20261031.md).

- Authorized correction uses exactly the twelve previously disclosed provisional pairs, six near/six far, 24 distinct windows. All word/mask/delta, inventory, prefix and full initial D1 O/S certificates passed before responses. v0.1 unchanged at zero-response feasibility stop.
- Exact B6an model bytes reused; no fit or normalization update. 24 control-policy evaluation rows plus two references, all Graph/Rope replayed. Each forecast saved before either target engine.
- **E passes every predeclared robustness condition.** MAE 1085.58 bits vs C 1904.05, G 1903.16, Z 1941.42: reductions 42.99%, 42.96%, 44.08%. Gains vs C in both distance families, 9/12 whole controls, no policy worsening, all twelve whole-control deletions retain advantage (693.88–953.68 bits MAE margin).
- P8 MAE 1158.20 improves averages and both families but wins C in 7/12 controls, below the required eight; complete gate false. No threshold relaxation. P8-over-E incremental gate false; P32 remains secondary.
- E's O/S MAE 883.96/1287.20, C 2394.35/1413.75. E wins individual rows 9/12 under O and 5/12 under S. E sign errors 11/24; this is magnitude-error benefit, not reliable sign prediction.
- **Post-hoc event decomposition narrows the benefit:** five rows have one fewer next-input chunk, actual responses +4653..+5731 bits, E MAE 765.87 vs C 4950.60. Remaining nineteen rows have unchanged chunk count, E MAE 1169.72 vs C 1102.33. Gains survive deleting any one control but are concentrated in an event class. Frozen model term for chunk count contributes +4662.7 bits in each of those five rows; algebraic contribution is not causation or a derived law.
- Cost: 1029.703 s, sampled peak RSS 1156784128 bytes, 19159459 main-output bytes, one worker. Graph evaluation feature acquisition 12.328 s vs H2 182.501 s; source+H1+features 446.765 s. Recorded inference zero is timer resolution, not zero work. Models 3953 bytes, E vector 57–117 bytes; full acquired cut descriptors 505772–510288 bytes. No autonomous reduced-state claim.
- 31 tests, including 750 inherited literal/Graph/Rope pass comparisons; 40248 integer equalities and 24 forecasts reconciled. Internal review only; shared profile instrumentation, separate numerical kernels.

Main manifest: `results/hsi_v2/fixed_predictor_distance/B23_two_distance_families_20261031/manifest.json`, SHA-256 `957BF5D8A5E048DA1340409F412D33E242D2BB69F289EC55224DA843AD0EF7F7`.

Readout manifest: `results/hsi_v2/fixed_predictor_distance/readout_20261031/manifest.json`, SHA-256 `3E856D49B5CD89D9C7BE726951D287B7157BD815029CFD02BF0466970836D99D`. Post-hoc `frozen_E_contributions.json` and `partition_event_diagnostic.json` are separately bound in the delivery index.

Recommended next question: can partition/overlap/trim accounting explain the large-response event and separate it from unchanged-count residuals, with an independently fixed new contrast? Avoid expanding profiles or refitting these evaluation rows as validation. Shared B23 ancestor, finite source selector, no cross-iteration/physical/fractal/universal claim. B6ac remains open. No next run launched. Next: Iban.
