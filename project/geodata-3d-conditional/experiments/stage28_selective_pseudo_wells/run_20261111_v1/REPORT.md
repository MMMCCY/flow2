# Stage28 selective pseudo-wells

Completed on LabRS from main at 366a8e28597ea32f350ebee7a3c6b70df858b334.
One synthetic Stage26 case, seed 42. The observed traces, fixed A slowness,
nominal update, original conditions and 512-total layout were reused.

## Condition quality

The two pre-registered inversions took 0.222 s and 0.167 s. The impedance
criterion retained 22,108 of 26,156 candidate voxels. Cross-column support
removed another 191, including 177 wrong and 14 correct labels. Selected
retained 21,917 voxels in 503 columns, and had 91.75% accuracy (1,808 errors),
compared with D at 79.98% (5,237 errors) and equal-count thinning at 90.52%
(2,077 errors). The matched control shared 20,755 points (94.70%) with Selected.

Selected kept 58 correct target labels from 247 true target candidate points,
compared with 59 for full D and 53 for thinning. It abstained on 127 of 247
target points and retained 62 wrong labels at true target points. The rule
mostly reduced errors and provided little target coverage. At the same mask,
the prior labels had 93.98% accuracy, with 1,319 errors. The update changed
1,006 labels, making 22 wrong-to-right and 511 right-to-wrong changes.

## Generated structure

On the fixed common domain U, the hits per 1,933 reference voxels were
446 (A), 524 (D0), 191 (D), 487 (Selected), 566 (Prior-same-mask) and
413 (Matched-thinning). The corresponding false positives were 2,149,
3,092, 965, 1,940, 2,097 and 1,874. Fixed cap-box IoU was 0.132, 0.167,
0.030, 0.152, 0.187 and 0.104. Full raw9 component counts were 15, 17,
26, 18, 11 and 15 with 26-neighbor connectivity. The selected output reduced
underground air from 2,246 (D) to 1,328. A and Prior-same-mask had zero.
Full data relative L2 from the decoded hard labels was 4.007 for D, 3.098
for Selected and 1.777 for Prior-same-mask.

Selecting sparse depths helped relative to full D and improved target coverage
and precision relative to matched thinning in this run. Its gain over A was
limited, and Prior-same-mask outperformed it on common-domain target hits,
IoU, and cap-box IoU. Prior-same-mask reused the observation-influenced mask.
This tests the contribution of the updated labels at those specific locations.
The two perturbations only test robustness to the fixed regularization changes
with shared observations, codebook and time-depth mapping. They provide no
calibration against alternative slowness models or field uncertainty.

## Run and artifacts

Commands in COMMANDS.md were run from project/geodata-3d-conditional.
The CPU smoke tested agreement, boundary ambiguity, a single-column component,
and the distinction between unknown and known air. Historical assets were hash
checked. Three new distinct arms used 32 steps each, 96 velocity calls total
and approximately 20.7 s summed per-arm time. All original and pseudo
conditions were preserved. The three arms used the registered seed42 tensor
and unchanged frozen EMA/embedding identity. Stage26 predictions were reused.
No retries, aliases, additional seeds, threshold tuning, or model changes.
The evaluation used only frozen predictions. See PROTOCOL.json, receipts,
condition hashes, evaluation/*.csv, and the fixed section plot.
