# B6az A — joint trim contrast ineligible at one mixed boundary

2026-11-01. [Scientific readout](../../docs/HSI_v2_B6az_Three_Trim_Counterfactual_Readout_20261101.md). [Delivery package](../results/hsi_v2/rank_trim_counterfactual/readout_20261101/package_index.json).

Status `stopped-ineligible`: factual F2→F3 full-word replay and complete H report verified, but no historical counterfactual produced. Trims 63/64 admit certified duplicate lengths 4420/4372 instead of 10000, restoring 5580/5628 output characters with balances +1/0. Trim 65 fails right-boundary factorization: one AND crosses from overlap into outside material. All other admission conditions pass. No partial treatment or retry.

The mixed source leaf is F2 [31999969996,31999970083), 85 bits plus parentheses: opening+3 bits in overlap, 82 bits+closing outside. From saved summaries, its full-chunk P output index is 4522. The isolated overlap-image length 4526 is not a certified trim. Proposed only: explicit keep/remove-mixed trims 4522/4523, keeping all other operations fixed. The two proposed outputs would differ only in one bit and should have the same parenthesis matching. Their expected +4 interior balance is a conditional deduction, not an executed result; original B6az +3 expectation had an unmet separability condition.

23 final tests; initial helper-import collection error corrected before production and preserved. 904 saved-record checks. Producer 49.719 s, sampled peak 1897705472 bytes (~1.77 GiB), 1480421 output bytes, one worker. No historical counterfactual-word oracle execution; its fixture test passed. Prior 867 package entries unchanged. Internal review only, no external PASS.

No claim that rank32 pairing survives or disappears under an executed treatment; no individual-trim effect, replacement-group search, later F4 evolution, universal/fractal inference, manuscript change or B6ac closure. Next: Iban, explicit mixed-bit treatment choice before new code.
