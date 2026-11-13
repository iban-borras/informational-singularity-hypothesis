# B6ae — Fixed cut-window response map

2026-10-28. **43/43 windows complete; 54 relevant chunks separately checked; 344 controls.** Internal validation under Iban's option-A authorization and current external-consultation waiver. No Grace audit claimed.

Canonical [readout](../../docs/HSI_v2_B6ae_Cut_Windows_Readout_20261028.md), [protocol](../../docs/prereg/HSI_v2_B6ae_Cut_Windows_v0.1.md), run `results/hsi_v2/cut_windows/B23_fixed_20261028/`, evidence/figure `results/hsi_v2/cut_windows/readout_20261028/`.

- Fixed selection from prior cut metadata: 11 outer boundaries, both overlap anchors at 16 evenly indexed inner seams. 43 nonoverlapping 512-character windows; 43 distinct words, not independent histories. Retained B23, one H with original R/M/O and origin.
- 21,509 selected bits: **8,057 retained copies, 9,437 AND-only contributors, 4,015 without a retained image**. Of copied bits, 843 are partial global leaves and 7,214 are nonleaf binary runs. These are mask categories, not a new B6m fringe classification.
- 8,065 source bits are individually effective: 8,057 copies plus 8 unary-AND bits. No selected source multi-input AND is sensitive to an individual selected-bit flip. Individual insensitivity does not mean no joint influence.
- All 344 controls change output. Across comparisons, 31,102 changed copied tokens and 28 changed unary AND tokens; no multi-input AND changes value. Only `window-005` / `outer-1`, anchor 32,317,132,982, has changed AND tokens or sensitivity. Two density controls increase its sensitive count 134→135 by changing a seven-bit leaf from five zeros to one; 342 controls preserve the original sensitive positions/counts. No positive HSI-specific discrimination or inference claim.
- Saved-map deduction: 100 retained multi-AND images need 5–115 simultaneous bit flips inside the window to change; 38 are fixed by an external zero. These thresholds are post-run deductions, not additional performed interventions, and need not preserve density. Eight additional AND images are unary.
- All 4,015 no-image bits are right of inner-stop anchors, outside the preceding chunk and removed by the following chunk's post-prune trim. Input overlap and output trim are in different processed coordinates. No whole-source gap census or segmentation-robustness test was performed.
- 42 tests, including 1,035 small literal-H word/window configurations. All selected words/ranks, global outer dispatch, map offsets, AND supports/counts and trims checked separately. Runtime 10.281 s, sampled peak 248.016 MiB, one worker, no limit/retry. No SQLite/raw gzip/B24/full-H construction/B6ac output. B6ac verification stays open.

Recommendation: a bounded segmentation/trim contrast on the same windows, explicitly a different control operator, to distinguish robust content effects from boundary-dependent processing. Do not launch automatically. No fractal, cross-dimensional or physical-necessity claim. Next: Iban.
