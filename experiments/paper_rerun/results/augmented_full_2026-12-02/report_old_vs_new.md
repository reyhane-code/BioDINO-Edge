# 8-view recomputation: old vs new report (Phase 0/1)

Date: 2026-12-02
Source run: `experiments/paper_rerun/results/augmented_full_2026-12-02/`
Analysis: `analysis_8view.json` / `analysis_8view.md`

## 1. Headline PlantVillage (30 episodes)

| Metric | Current paper (single-view / sweep) | New method-consistent 8-view |
|---|---:|---:|
| Inductive | 95.08 ± 1.27 (single-view) | **96.19 ± 1.12** |
| Transductive (monolithic Tier-2) | 97.41 ± 0.71 (single-view); 97.96 ± 0.50 (8-view sweep) | **97.95 ± 0.49** |
| Full cascade | 97.36 ± 0.69 (single-view); 97.93 ± 0.48 (prior 8-view run) | **97.93 ± 0.48** |
| Cascade FNR | 0.79 ± 0.36 (single-view) / 0.60 ± 0.29 (prior 8-view) | **0.60 ± 0.29** |
| Fast-exit | 14.02 ± 2.25 (single-view) / 11.95 ± 2.78 (prior 8-view) | **11.95 ± 2.78** |
| Weighted latency | 149.84 ms (single-view) / 152.0 ms (prior 8-view) | **152.01 ± 2.91 ms** |
| FPS | 6.7 (single-view) / 6.6 (prior 8-view) | **6.58 ± 0.13** |

Decision: use the new 8-view run as the single source of truth. Change `97.96 ± 0.50` to `97.95 ± 0.49` in abstract/highlights; cascade `97.93 ± 0.48` and FNR `0.60 ± 0.29` stay. Latency `152.0 ms` is unchanged at one decimal.

## 2. Statistical significance (Table 8)

| Test | Current (single-view) | New 8-view |
|---|---:|---:|
| Paired Δ (trans − ind) | +2.33 pp [1.91, 2.74] | **+1.76 pp [1.45, 2.07]** |
| Paired t | p = 2.2e-12 | **p = 6.88e-12** |
| Wilcoxon | p = 1.9e-9 | **p = 1.73e-06** |
| Sign test | 30/0/0, p = 1.86e-9 | **30/0/0, p = 1.86e-9** |
| Cohen's d_z | 2.11 | **2.01** |
| McNemar (canonical) | 219 vs 54, 273 discordant, p = 9.75e-25 | **161 vs 54, 215 discordant, p = 1.50e-13** |
| Cascade vs monolithic | not tested (0.05 pp stated) | **−0.02 pp, t p = 0.0039; Wilcoxon p = 0.00127; 2/16/12** |

Conclusion change: transductive gain remains strongly significant, but smaller. The cascade is now **0.02 pp lower with a statistically detectable paired difference**. The text should say "operationally negligible, though detectable in the paired design," not "negligible delta" alone.

## 3. Component ablation (Table 9, canonical 8-view)

| Configuration | Current (single-view) | New 8-view (canonical) |
|---|---:|---:|
| Tier-1 DINOv2 | 87.26 | **87.83** |
| BioCLIP alone | 92.60 | **93.54** |
| Text only | 19.20 | **19.18** |
| Static blend (8-view) | 93.90 | **94.66** |
| + Fisher alignment | 96.05 | **97.22** |
| + Transductive | 98.06 | **98.37** |
| Peak episode | 98.67 | **98.87** |

Conclusion change: the raw-5-shot static-blend row should be removed (all 8-view). Fisher gain over the 8-view static blend is **+2.56 pp** (was +1.89 vs raw 5-shot); transductive adds **+1.15 pp** (was +2.01). The narrative should be re-based on the 8-view static blend.

30-episode means (for text): static blend **92.84 ± 1.40**, Fisher ind **96.19 ± 1.12**, trans **97.95 ± 0.49**.

## 4. Feature ablation (Table 10, 30 episodes)

| Feature space | Current single-view ind/trans | New 8-view ind/trans |
|---|---:|---:|
| 896-D | 95.08 / 97.41 | **96.19 / 97.95** |
| BioCLIP 512-D | 94.31 / 96.51 | **95.33 / 97.11** |
| DINOv2 384-D | 90.60 / 95.54 | **93.51 / 96.30** |

Paired contributions (transductive):
- DINOv2 added: **+0.84 pp**, 30/0/0, p ≈ 0.
- BioCLIP added: **+1.65 pp**, 30/0/0, p ≈ 0.
- Old values were +0.90 and +1.86 pp. Both remain significant; slightly smaller.

## 5. Calibration / AURC (Table 15, canonical 8-view)

| Row | Current single-view | New 8-view |
|---|---:|---:|
| Tier-1 raw ECE / MCE / Brier / AURC | 32.07 / 38.07 / 0.344 / 3.95 | **32.89 / 39.21 / 0.337 / 3.59** |
| Tier-1 temp ECE / Brier (full) | 1.21 / 0.194 | **1.70 / 0.177** (held-out 1.24 / 0.181) |
| Shannon gate AURC / risk / coverage | 3.33 / 0.21 / 10.03 | **2.99 / 0.00 / 10.02** |
| Tier-2 inductive ECE / Brier | 17.44 / 0.111 | **18.60 / 0.096** |
| Tier-2 transductive ECE / Brier / AURC | 19.43 / 0.085 / 1.82 | **19.80 / 0.079 / 0.94** |
| Tier-2 T=0.50 ECE / Brier (full) | 0.51 / 0.040 | **0.17 / 0.032** (held-out 0.30 / 0.034) |

Conclusion: calibration remains strong; gate AURC and Tier-2 AURC improve. Table caption becomes all-8-view (no mixed single-view note).

## 6. Threshold sweep (Table 16, 30 episodes)

| τ | Current fast/Tier-1/cascade/latency | New 8-view |
|---|---:|---:|
| 0.10 | 61.76 / 96.64 / 96.09 / 99.83 | **59.78 / 96.91 / 96.64 / 101.91** |
| 0.20 | 34.39 / 99.08 / 97.21 / 128.50 | **31.56 / 98.97 / 97.74 / 131.46** |
| 0.35 | 14.02 / 99.69 / 97.36 / 149.84 | **11.95 / 99.73 / 97.93 / 152.01** |
| 0.50 | 5.15 / 100.00 / 97.28 / 159.13 | **4.09 / 99.93 / 97.95 / 160.24** |
| no fast path | 97.28 / 164.52 | **97.95 / 164.52** |

## 7. Tier routing (Table 17, τ=0.35, 30 episodes)

| Path | Current single-view | New 8-view |
|---|---:|---:|
| Tier-1 fast | 14.02 / 99.69 / 0.25 / 59.78 | **11.95 / 99.73 / 0.16 / 59.78** |
| Tier-2 escalated | 85.98 / 96.98 / 0.87 / 164.52 | **88.05 / 97.68 / 0.66 / 164.52** |
| Full cascade | 97.36 / 0.79 / 149.84 | **97.93 / 0.60 / 152.01** |

## 8. Transductive sensitivity (Table 18, 30 episodes)

| Sweep | Current single-view | New 8-view |
|---|---:|---:|
| support 1/2/3/5/10× | 97.42 / 97.44 / 97.41 / 97.32 / 97.21 | **97.97 / 97.97 / 97.95 / 97.92 / 97.84** |
| threshold 0.5/0.6/0.7/0.8/0.9 | 97.41 / 97.41 / 97.41 / 95.98 / 95.39 | **97.95 / 97.95 / 97.95 / 97.12 / 96.43** |
| buffer 5/10/20/40/80 | 96.36 / 96.97 / 97.41 / 97.51 / 97.67 | **97.18 / 97.56 / 97.95 / 98.10 / 98.24** |

Conclusion change: 3× is no longer the mean-best (1×/2× are +0.02 pp). 3× is still within noise; the text should justify 3× by anchor robustness, not by lowest variance. Buffer 20 remains ~99.7% of the 80-anchor plateau.

## 9. Per-class / confusion (Table 20, Figure 4, canonical 8-view)

| Metric | Current single-view | New 8-view |
|---|---:|---:|
| Accuracy | 98.06 (peak 98.67) | **98.37 (peak 98.87)** |
| Macro precision / recall / F1 | 0.968 / 0.982 / 0.974 | **0.971 / 0.985 / 0.978** |
| Cross-species confusion | 0.021% | **0.011%** |

Per-class values changed modestly; the table and confusion matrix must be regenerated. Potato Healthy: P 0.855, R 1.000, F1 0.922 (old 0.839/0.993/0.910).

## 10. Figures 2–3

- AURC max-prob / gate / refined: **3.59 / 2.99 / 0.94** (old 3.95 / 3.33 / 1.82).
- Canonical gate at τ=0.35: coverage **10.02%**, risk **0.00%**, Tier-1 accepted accuracy **100%**.
- Tau sweep canonical values are in `analysis_8view.json` (`tau_sensitivity`); regenerate both figures.

## 11. PlantDoc restructuring

Main field result stays **5-way 5-shot 8-view: 84.94 ± 11.15%**.

Remove the single-run 27-way **52.38%** everywhere:
- Abstract, Introduction contribution 4, Conclusion.
- Results §6.1 text and Table 6 row.
- Table 7 Laplacian 27-way row (keep 5-way 84.94 vs 65.73).
- Appendix A.3 Table A.22 27-way rows (keep 5-way only).
- Dedup text: keep 30-seed dedup 58.40→59.19; remove the seed=42 single-run 55.56→56.50.

Move the **27-way 30-seed stress test** to the appendix (currently commented in `05_results.tex`):
- 58.40 ± 3.47 acc; 58.50 ± 3.68 F1; 2.72 ± 1.30 FNR; 15.03 ± 2.25 cross-species; 23.30 ± 3.25 ECE.
- Include Static Blend, Fisher inductive, Fisher transductive w=1/w=2, cascaded row.
- The equal-coverage/crop-guided 30-seed analysis can move with it or be dropped; recommend moving it.

## 12. Tables that remain single-view (baseline parity only)

- Table 3 (comparative baselines)
- Table 4 (fair baselines)
- Table 5 (streaming LaplacianShot)
- Table A.21 (shot ladder)

All other tables/figures become 8-view; remove their single-view labels.

## 13. Narrative changes to review before rewriting

1. Cascade vs monolithic is statistically detectable (0.02 pp, p=0.004); qualify "negligible."
2. Component ablation must be re-based on the 8-view static blend; Fisher gain becomes +2.56 pp, transductive +1.15 pp (canonical).
3. Feature ablation contributions become +0.84 (DINOv2) and +1.65 (BioCLIP) pp; still significant.
4. Support weight 3× is no longer numerically best (1×/2× +0.02 pp); justify 3× by anchor robustness.
5. PlantDoc main result becomes 5-way 5-shot only; 27-way 30-seed stress test moves to appendix.

## 14. Proposed next steps (Phase 2/3, after approval)

1. Rewrite PlantDoc sections/tables (remove 52.38; add appendix 30-seed table).
2. Replace PlantVillage tables/figures with the 8-view values above.
3. Update abstract/highlights/intro/conclusion and the single-view/8-view protocol paragraph.
4. Update the response letter (items 1, 2, 5, 8, 10) and highlights.
5. Recompile, check table numbering/cross-references, and re-run the final consistency check.

No manuscript edits have been made in this phase.
