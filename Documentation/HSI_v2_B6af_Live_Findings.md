# B6af — Fixed-window partition/trim contrast

2026-10-28. Completed bounded 2x2 contrast; internal validation and separate implementation checks. No external Grace audit claimed.

Canonical record: `../../docs/HSI_v2_B6af_Partition_Trim_Readout_20261028.md`.
Protocol: `../../docs/prereg/HSI_v2_B6af_Partition_Trim_Contrast_v0.1.md`.
Run: `../results/hsi_v2/partition_trim_contrast/B23_fixed_20261028/`.
Reconciliation, figure and package: `../results/hsi_v2/partition_trim_contrast/readout_20261028/`.

Same 43 B6ae windows / 21,509 bits / 344 control words. Keep R=30,000,000,000 and input overlap O=10,000; compare M=500,000,000 or 500,000,512, with output trim T=10,000 or 0. The three altered cases are control operators; historical H is unchanged.

| Case | Any retained copy | Retained AND only | No retained image | Single-bit sensitive |
|---|---:|---:|---:|---:|
| baseline | 8,057 | 9,437 | 4,015 | 8,065 |
| no_trim | 10,498 | 11,011 | 0 | 10,506 |
| m_plus_512 | 9,163 | 12,346 | 0 | 9,171 |
| m_plus_512_no_trim | 9,163 | 12,346 | 0 | 9,171 |

All 4,015 original missing-image bits recover the same exact C/A assignment under either intervention: 1,813 copies and 2,202 AND-only contributions. Removing trim also converts 628 AND-only bits into copies. Changing M loses 707 previously copied/sensitive bits, all left of the original inner-stop anchors, while gaining the 1,813 recovered copies. Thus loss of image and loss of sensitivity are separate properties.

At shifted M, removing trim leaves every source/control sensitive-position set and all source categories unchanged, while retaining more output images. Original-to-shift gains/losses: +1,813/−707 sensitive input bits. No-trim original gains +2,441/−0. The trim effect therefore depends on partition. There are 16,159 bits with the same category in all four cases, not a claim of universal invariance.

All 344 controls change output in each case. In every operator the same 342 preserve source sensitivity and the same two density controls in window-005 add one sensitive bit. Source AND sensitivity is still only eight unary ANDs; all observed control output changes occur in copies/unary ANDs, none in multibit AND values. Controls preserve the structural mask and do not test whether that mask's organization is special. No HSI-specific or fractal signature established.

172/172 window/operator cases complete; 99 distinct relevant chunks mapped under two trim rules. 22 tests pass, including 4,140 new literal configurations. Runtime 22.672 s, sampled peak 251.809 MiB, one worker. No full H, B24, raw snapshot or SQL; B6ac full-reference verification remains open. Previous B6ae package preserved. Run manifest SHA-256 `DFE8EF290921F24744884D6AA03A235C48CEE18DF6C955111A76E33EEB2190CA`; numeric reconciliation SHA-256 `4DDA523992E8D02337948E30B0018D9FBB9C1A0C1B730E7D46F6B10D47FA18E1`.

Interpretation is conditional on windows selected at original cuts. No census around shifted cuts, no independent-window assumption, no Shannon-information measurement. The current question is answered; recommended next direction is a more diverse historical sample independent of processing cuts, with genealogical dependence and structural controls, to test cross-scale persistence. That direction still requires a concrete fixed design; nothing further has been executed. Next: Iban.
