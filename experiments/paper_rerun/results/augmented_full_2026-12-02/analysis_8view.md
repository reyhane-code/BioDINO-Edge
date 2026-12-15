# 8-view PlantVillage analysis (30 episodes)

## Component summary (mean ± std, %)

- tier1: acc 87.37 ± 1.37; F1 85.49 ± 1.63
- dino_only: acc 87.37 ± 1.37; F1 85.49 ± 1.63
- bio_only: acc 91.22 ± 1.49; F1 88.62 ± 1.67
- text_only: acc 19.18 ± 0.02; F1 18.49 ± 0.06
- static_blend: acc 92.84 ± 1.40; F1 90.86 ± 1.53
- fisher896_ind: acc 96.19 ± 1.12; F1 95.55 ± 1.15
- fisher896_tr: acc 97.95 ± 0.49; F1 97.54 ± 0.52
- fisher512_ind: acc 95.33 ± 1.13; F1 94.38 ± 1.30
- fisher512_tr: acc 97.11 ± 0.72; F1 96.38 ± 0.88
- fisher384_ind: acc 93.51 ± 1.41; F1 92.51 ± 1.70
- fisher384_tr: acc 96.30 ± 0.73; F1 95.74 ± 0.90
- cascaded_ind: acc 96.18 ± 1.12; F1 95.54 ± 1.15
- cascaded_tr: acc 97.93 ± 0.48; F1 97.51 ± 0.50
- fast_exit: 11.95 ± 2.78

## Significance

- inductive_vs_transductive: Δ=1.76 pp, t p=6.88e-12, Wilcoxon p=1.73e-06, sign p=1.86e-09, W/L/T=30/0/0, dz=2.01
- cascade_vs_monolithic: Δ=-0.02 pp, t p=0.00394, Wilcoxon p=0.00127, sign p=0.00131, W/L/T=2/16/12, dz=-0.57
- mcnemar_canonical_ind_vs_tr: discordant=215, p=1.5e-13
- mcnemar_canonical_cascade_vs_monolithic: discordant=0, p=1

## Feature ablation

- 896-D: ind 96.19 ± 1.12; trans 97.95 ± 0.49
- 512-D: ind 95.33 ± 1.13; trans 97.11 ± 0.72
- 384-D: ind 93.51 ± 1.41; trans 96.30 ± 0.73

## Calibration (canonical)

- Tier-1 raw ECE 32.89%, MCE 39.21%, Brier 0.337, AURC 3.59%
- Tier-1 temp T=0.256, ECE 1.70%, Brier 0.177
- Gate: AURC 2.99%, coverage 10.02%, risk 0.00%
- Tier-2 ind ECE 18.60%, Brier 0.096
- Tier-2 trans ECE 19.80%, Brier 0.079, AURC 0.94%
- Tier-2 T=0.5 ECE 0.17%, Brier 0.032

## Tier routing (tau=0.35)

- fast_coverage: 11.95 ± 2.78
- fast_acc: 99.73 ± 0.37
- fast_fnr: 0.16 ± 0.40
- deep_coverage: 88.05 ± 2.78
- deep_acc: 97.68 ± 0.57
- deep_fnr: 0.66 ± 0.33
- full_acc: 97.93 ± 0.48
- full_fnr: 0.60 ± 0.29
- latency: 152.01 ± 2.91

## Latency

- fast-exit 11.95 ± 2.78%
- weighted 152.01 ± 2.91 ms
- FPS 6.58 ± 0.13

## Per-class (canonical)

- accuracy 98.37%, macro F1 97.76%, cross-species 0.011%