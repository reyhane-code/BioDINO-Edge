# BioDINO-Edge: Gradient-Free Cascades of Frozen Vision Foundation Models for On-Device Few-Shot Plant Disease Diagnosis

BioDINO-Edge is a dual-tier, gradient-free few-shot diagnostic architecture for edge plant pathology. It cascades an INT8 DINOv2 Small visual encoder (Tier-1 fast path) with an INT8 BioCLIP ViT-B vision--language companion (Tier-2 deep path) via an entropy-margin uncertainty gate, adapting to novel foliar pathogens in closed form via analytical Ledoit--Wolf shrinkage covariance estimation and streaming transductive recalibration without backpropagation or cloud connectivity.

---

## Pipeline Architecture (`pipeline/`)

The `pipeline/` directory contains the core inference engine, mathematical solvers, model export scripts, and edge benchmarking tools:

* **`biodino_edge_pipeline.py`**: Primary two-tier inference pipeline. Implements the dynamic cascade, Shannon-entropy gating, multi-view test-time augmentation, and soft-anchored transductive recalibration.
* **`core_math.py`**: Analytical algebraic routines:
  * Closed-form Fisher Linear Discriminant Analysis (Fisher-LDA) projection.
  * Analytical Ledoit--Wolf shrinkage for regularizing small-sample covariance matrices.
  * Streaming FIFO anchor buffer recalibration using relative top-$k$ confidence ranking.
* **`taxonomic_prompts.py`**: Botanical text prompt templates and taxonomic class definitions used to initialize zero-shot textual prototypes via BioCLIP.
* **`data_engine.py`**: Dataset ingestion, stratified few-shot support/query sampling, and preprocessing transforms for PlantVillage and PlantDoc.
* **`export_edge_models.py`**: Script to export PyTorch foundation backbones (DINOv2 Small, BioCLIP ViT-B) to ONNX and produce INT8 dynamically quantized `MatMul` weights (`quantize_dynamic`, `QuantType.QInt8`), matching the deployed Android binaries.
* **`benchmark_engine.py`**: Benchmarking harness for measuring inference latency, per-tier routing proportions, memory (PSS), and thermal stability on edge CPU.
* **`demo_predict.py`**: Standalone command-line inference script for running few-shot diagnosis on sample leaf images.

---

## Experiments Suite (`experiments/`)

The `experiments/` directory houses the modular validation suites used to evaluate the system across laboratory and in-the-wild field benchmarks:

* **`transductive_validation/`**:
  * `run_transductive_validation.py`: 30-episode Monte Carlo hypothesis testing comparing inductive baseline vs. transductive inference (paired $t$-test, Wilcoxon signed-rank, and exact Binomial Sign Test).
  * `compute_canonical_single_run.py`: Canonical 11-class PlantVillage evaluation over 9,330 test queries.
* **`baseline_comparison/`**:
  * `run_controlled_baselines.py`: Controlled comparisons against Tip-Adapter, nearest centroid classifiers, and fine-tuned linear probes under identical 5-shot splits.
* **`routing_calibration_validation/`**:
  * `run_routing_validation.py`: Evaluates uncertainty gating thresholds ($\tau \in [0.05, 0.70]$), risk--coverage curves, Area Under the Risk--Coverage Curve (AURC), Expected Calibration Error (ECE), and Maximum Calibration Error (MCE).
* **`augmentation_sensitivity/`**:
  * `run_augmentation_sensitivity.py`: Multi-view support augmentation sweeps ($V \in \{1, 2, 4, 8, 16\}$ views) analyzing accuracy gains versus enrollment latency.
* **`quantization_accuracy/`**:
  * `run_quantization_accuracy.py`: Verifies numerical parity and accuracy shifts between FP32 PyTorch models and INT8 ONNX binaries.
  * `run_plantdoc_5way_quantization.py`: FP32-vs-INT8 audit on PlantDoc under the 50-episode 5-way 5-shot protocol, reading the exact paper split from `experiments/paper_rerun/plantdoc_split_manifest.csv` (`results/quantization_plantdoc_5way.json`).
  * `run_plantdoc_ladder.py`: Evaluates in-the-wild PlantDoc performance across 50 Monte Carlo episodes (5-way 5-shot) and simultaneous 27-class stress testing.
* **`dinov2_ablation_gate_scenario/`**:
  * `run_feature_ablation.py`: Step-by-step component ablation isolating individual backbones, botanical text priors, Fisher alignment, and transductive adaptation.
* **`paper_rerun/`**:
  * `run_canonical_rerun.py`: Deterministic verification of canonical benchmark numbers.
  * `run_batchsize_sensitivity.py`: Evaluates streaming query performance and compares against LaplacianShot under varying batch sizes.
  * `diagnose_plantdoc_wsup.py`: Evaluates sensitivity of field transductive adaptation across support weighting factors ($w_{\text{sup}} \in \{1, 2, 3\}$).
  * `run_mcnemar_brier_dedup_audit.py`: Computes instance-level McNemar test on 9,330 PlantVillage queries, exact Binomial Sign Tests, multiclass Brier Score across PlantVillage and PlantDoc, and the 246-leaf MD5 deduplication audit (`results/mcnemar_brier_dedup_audit_2026-11-30.json`).
  * `run_plantdoc_27way_30seed_and_cropguided.py`: Runs the 30-seed 27-way PlantDoc stress test (252 full and 246 deduplicated queries), equal-coverage comparisons, and INT8/8-view crop-guided and species-router verification (`results/plantdoc_27way_30seed_and_cropguided_2026-11-30.json`).
  * `run_plantdoc_5way_11way.py`: Full 50-episode 5-way 5-shot PlantDoc comparison under Fresh Draw and Fixed Pool settings (`results/plantdoc_5way_50ep_2026-11-29.json`, `results/plantdoc_5way_50ep_summary_2026-11-29.md`).
  * `RESULTS_2026-11-30.md` & `results/plantdoc_{official,consistent,8view_full}_2026-11-23.json`: Reproducible provenance mapping and PlantDoc official-release partition audits.
* **`edge_device_benchmark/`**:
  * On-device profiling scripts and raw benchmark reports recorded on physical ARM64 hardware.

---

## Validated Results Summary

### 1. PlantVillage Benchmark (11 Classes, 5-Shot, 30 Monte Carlo Episodes)

Headline values use the **deployed 8-view support protocol** (each support leaf expanded to 8 augmented views, $N = 440$). Single-view values are retained only in the controlled comparison tables so every baseline sees identical features.

| Configuration / Metric | Value | Notes |
| :--- | :---: | :--- |
| **Inductive Baseline (8-view, 30 ep)** | 96.19% $\pm$ 1.12% | Analytical Fisher-LDA with Ledoit--Wolf shrinkage |
| **Transductive Recalibrated (Tier-2, 8-view)** | **97.95% $\pm$ 0.49%** | +1.76 pp gain (30/30 wins, $d_z = 2.01$; McNemar $\chi^2 = 53.25$, $p = 1.50 \times 10^{-13}$) |
| **Full Cascaded Edge System (8-view)** | **97.93% $\pm$ 0.48%** | 11.95% $\pm$ 2.78% Tier-1 fast exit, 152.01 ms mean stream latency (6.58 FPS), 0.60% $\pm$ 0.29% FNR |
| **Peak Single-Episode Accuracy** | **98.87%** | Macro F1-score: 98.26% |
| **Canonical Single Run (8-view)** | **98.37%** | Macro F1 97.76%; 0.42% FNR (30 of 7,125 infected leaves missed) |
| **Cross-Species Confusion Rate** | **0.011%** | 1 query of 9,330; residual errors stay within host species |
| **Tier-1 Calibration (held-out)** | **ECE 1.24% / Brier 0.181** | Temperature scaling $T \approx 0.26$ on a 50% calibration split; held-out MCE 29.98% |
| **Tier-2 Calibration ($T=0.50$)** | **ECE 0.17% full / 0.30% held-out; Brier 0.032 / 0.034** | Worst-bin MCE 72.83% full / 64.97% held-out (sparse bins) |
| **Selective Routing Quality (AURC)** | **2.99% (Gate) / 0.94% (Tier-2)** | Risk--coverage AUC under Shannon gating ($\tau = 0.35$); raw Tier-1 max-prob 3.59% |
| **Tier-1 Fast Path at $\tau=0.35$** | **99.73% $\pm$ 0.37% acc, 0.16% $\pm$ 0.40% FNR** | 11.95% coverage; 88.05% escalate to Tier-2 |
| **Tier-2 Escalated Path** | **97.68% $\pm$ 0.57% acc, 0.66% $\pm$ 0.33% FNR** | 88.05% coverage at 164.52 ms |

*Single-view controlled comparison (Tables 3--4 of the manuscript): 95.08% inductive / 97.41% transductive, used only for baseline parity.*

#### Controlled Baseline Comparison (single-view reference features, 11-class 5-shot)

| Method | 5-way 1-shot | 5-way 5-shot | 11-class Acc. | 11-class Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot BioCLIP | 38.89±12.78 | 38.86±12.79 | 19.18±0.02 | 18.49 |
| Tip-Adapter | 45.15±13.42 | 68.63±12.80 | 49.97±1.62 | 46.54 |
| Prototypical Networks | 88.44±9.13 | 97.45±2.03 | 93.28±1.24 | 92.47 |
| BioDINO-Edge (inductive) | 88.45±9.12 | 97.96±1.85 | 95.08±1.27 | 94.51 |
| **BioDINO-Edge (transductive)** | **93.42±6.83** | **98.77±1.68** | **97.41±0.71** | **97.09** |

#### Transductive Baselines on Identical 896-D Features (11-class, 5-shot)

| Method | 11-class Acc. | 11-class Macro F1 |
| :--- | :---: | :---: |
| TIM | 91.40±1.38 | 89.20 |
| Prototype rectification | 94.82±0.59 | 93.66 |
| LaplacianShot | **98.49±0.59** | **98.70** |
| BioDINO-Edge (transductive) | 97.41±0.71 | 97.09 |

LaplacianShot is stronger on the *offline* 11-class pool (98.49 vs 97.41), but it requires the complete query batch at once. Under sequential streaming it loses its advantage (see the streaming table below).

#### Sequential Streaming vs. Batch Access (11-class, 5-shot; single-view reference)

| Strategy | LaplacianShot (%) | BioDINO-Edge (%) | $\Delta$ (pp) |
| :--- | :---: | :---: | :---: |
| One leaf at a time (no buffer) | 93.12 | **96.12** | +3.00 |
| Growing buffer, 25 | 86.50 | **96.12** | +9.62 |
| Growing buffer, 100 | 90.17 | **96.12** | +5.96 |
| Growing buffer, 200 | 93.48 | **96.12** | +2.65 |
| Whole query set (lab protocol) | **96.38** | 96.12 | −0.25 |

8 paired episodes of 600 queries. Positive $\Delta$ favours BioDINO-Edge ($p < 0.01$ for streaming/buffered rows; $p = 0.68$ for full-batch access). The anchor queue is fixed-capacity, so accuracy does not depend on external buffering.

#### Component Ablation (11-class PlantVillage, 8-view canonical run)

| Configuration | Acc. (%) | Macro F1 (%) |
| :--- | :---: | :---: |
| (1) Fast-Path DINOv2 Small alone | 87.83 | 86.05 |
| (2) Deep-Path BioCLIP ViT-B alone | 93.54 | 90.74 |
| (3) Text prototypes only | 19.20 | 18.55 |
| (4) Static cosine blend (8-view aug.) | 94.66 | 92.21 |
| (5) + Regularized Fisher alignment | 97.22 | 96.28 |
| (6) + Transductive recalibration (single run) | 98.37 | 97.76 |
| *30-episode means (rows 5/6)* | *96.19 / 97.95* | *95.55 / 97.54* |
| *Peak statistical episode* | *98.87* | *98.26* |

Rows (1)–(6) are the canonical single run, not 30-episode means: the headline means are 96.19% (inductive) and 97.95% (transductive). The peak row exceeds the mean because it is the best of 30 stochastic support draws.

#### Foundation Encoder Contribution (30 identical episodes, 8-view)

| Fisher feature space | Dim | Inductive (%) | Transductive (%) |
| :--- | :---: | :---: | :---: |
| BioCLIP + DINOv2 (full) | 896 | **96.19±1.12** | **97.95±0.49** |
| BioCLIP alone | 512 | 95.33±1.13 | 97.11±0.72 |
| DINOv2 alone | 384 | 93.51±1.41 | 96.30±0.73 |

Removing DINOv2 costs 0.84 pp transductive; removing BioCLIP costs 1.65 pp. The two encoders contribute complementary signal.

#### Hyperparameter Sensitivity (30 episodes, 8-view)

| Sweep | Setting | Acc. (%) |
| :--- | :--- | :---: |
| Support weight | 1× / 2× / **3×** / 5× / 10× | 97.97 / 97.97 / **97.95** / 97.92 / 97.84 |
| Anchor threshold | 0.50 / 0.60 / **0.70** / 0.80 / 0.90 | 97.95 / 97.95 / **97.95** / 97.12 / 96.43 |
| Buffer capacity | 5 / 10 / **20** / 40 / 80 | 97.18 / 97.56 / **97.95** / 98.10 / 98.24 |

Bold marks the deployed setting. Higher anchor thresholds starve the buffer; larger capacities add under 0.3 pp while bounding memory stays cheap.

#### Covariance Conditioning and Augmentation (8-view sweep)

| Condition | $N$ | $\rho^*$ | $\kappa(\hat{\Sigma})$ | Ind. (%) | Trans. (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $v=1$ | 55 | 0.573±0.005 | 5.7×10² | 95.08±1.27 | 97.37±0.73 |
| $v=2$ | 110 | 0.580±0.009 | 5.9×10² | 95.50±1.21 | 97.67±0.57 |
| $v=4$ | 220 | 0.420±0.012 | 8.8×10² | 95.80±1.25 | 97.81±0.63 |
| **$v=8$** | 440 | 0.258±0.008 | 1.4×10³ | **96.09±1.20** | **97.96±0.50** |
| Geometric only | 440 | 0.229±0.008 | 1.6×10³ | 95.99±1.26 | 97.92±0.40 |
| Photometric only | 440 | 0.104±0.002 | 5.5×10³ | 94.70±1.90 | 97.31±0.61 |
| Replicate-8 (control) | 440 | 0.072±0.001 | 9.6×10³ | 95.05±1.28 | 97.01±0.79 |

Pure replication collapses shrinkage and degrades conditioning; geometric transforms supply the real sample variance. Photometric jitter contributes little directional variance.

#### Per-Class Diagnostic Metrics (9,330 test leaves, canonical 8-view run)

| Pathology | Precision | Recall | F1 | Test leaves |
| :--- | :---: | :---: | :---: | :---: |
| Apple Scab | 0.978 | 0.942 | 0.960 | 625 |
| Apple Black Rot | 0.943 | 0.998 | 0.970 | 616 |
| Apple Cedar Rust | 0.967 | 0.989 | 0.978 | 270 |
| Apple Healthy | 0.999 | 0.987 | 0.993 | 1,640 |
| Grape Black Rot | 0.977 | 0.977 | 0.977 | 1,175 |
| Grape Esca | 0.980 | 0.980 | 0.980 | 1,378 |
| Grape Leaf Blight | 1.000 | 0.997 | 0.999 | 1,071 |
| Grape Healthy | 0.993 | 1.000 | 0.996 | 418 |
| Potato Early Blight | 0.999 | 0.991 | 0.995 | 995 |
| Potato Late Blight | 0.992 | 0.976 | 0.984 | 995 |
| Potato Healthy | 0.855 | 1.000 | 0.922 | 147 |
| **Macro average** | **0.971** | **0.985** | **0.978** | **9,330** |

Potato Healthy reaches F1 0.922 under severe class imbalance (147 healthy vs ≈2,000 infected leaves) while retaining 1.000 recall, so symptomatic foliage is not missed.

### 2. PlantDoc In-The-Wild Field Benchmark (27 Classes, Real-World Foliage)

| Evaluation Setting | BioDINO-Edge | Baseline / Comparison | Notes / Delta ($\Delta$) |
| :--- | :---: | :---: | :--- |
| **5-Way 5-Shot Episodic (50 Episodes, Canonical)** | **84.94% $\pm$ 11.15%** | 65.73% $\pm$ 12.86% (LaplacianShot) | **+19.21 pp** (Binomial Sign Test 46W/3L/1T, $p = 6.98 \times 10^{-11}$) |
| **5-Way 5-Shot Fresh Draw (50 Episodes, FP32 Cache)** | **85.75% $\pm$ 10.75%** | 84.30% $\pm$ 11.42% (Static Blend) | F1 **85.64%** vs. 83.71% ($p = 0.018$); Cross-Species **4.17%** |
| **27-Way Stress Test (Single Run, `seed=42`)** | 52.38% | 30.56% (LaplacianShot) | *Superseded:* reported for reference only; the manuscript uses the 30-seed distribution below |
| **27-Way Stress Test (30 Seeds FP32, 252 / 246 Dedup)** | **58.40% / 59.19%** | 57.45% / 58.14% (Static Blend) | Macro F1 **58.50%** (+2.07 pp, $p = 8.78 \times 10^{-4}$); FNR **2.72%** ($p = 0.0015$); +0.79 pp after MD5 deduplication |
| **Crop-Guided 27-Way (Known Host Species)** | **65.48% (INT8)** | 69.85% $\pm$ 2.16% (30-seed FP32) | Conditioned within host crop species without automated router errors |

#### PlantDoc 27-Way Stress Test (30 seeds, 252 field queries, 8-view)

| Method | Acc. (%) | Macro F1 (%) | FNR (%) | Cross-Species (%) | ECE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static logit blend (0.65 bio + 0.35 dino) | 57.45±3.12 | 56.43±3.49 | 3.44±1.41 | 16.03±2.01 | **9.58±2.28** |
| **BioDINO-Edge (transductive, $w_{\text{sup}}=1$)** | **58.40±3.47** | **58.50±3.68** | **2.72±1.30** | **15.03±2.25** | 23.30±3.25 |
| Cascaded Edge ($\tau=0.35$, $w_{\text{sup}}=1$) | 57.46±3.27 | 57.49±3.51 | 3.00±1.34 | 15.42±2.29 | 22.24±3.08 |

Each episode draws 135 fresh training leaves ($27 \times 5$) via `random.Random(42+17e)`. The accuracy gain over Blend is +0.95 pp (95% CI [−0.10, +2.01], $p = 0.075$, not significant), but Macro F1 (+2.07 pp, $p = 8.78\times10^{-4}$) and FNR (−0.72 pp, $p = 0.0015$) are significant. Static Blend keeps lower raw ECE because Fisher shrinkage produces sharper logits before temperature scaling.

#### Equal-Coverage Selective Ranking (27-way, 30 seeds)

At matched coverage (24.03% ± 3.05%), ranking by Shannon confidence: transductive Fisher-LDA accepts **91.48% ± 3.67%** correctly, Static Blend **90.25% ± 4.26%**, and the DINOv2-only Tier-1 gate only **76.74% ± 5.92%** before escalation. The gain comes from the Fisher and BioCLIP stages, not the visual gate alone.

#### Species Routing (INT8 / 8-view)

The species router identifies the host with 77.78% top-1 (89.29% top-2, 94.05% top-3; 82.28% ± 2.49% across 30 FP32 seeds). Committing that guess as a hard route yields 46.83% end-to-end (56.57% ± 3.24% over 30 FP32 seeds) — below the 50.79% of the flat 27-way classifier, so soft crop priors beat a hard router when the host assignment is uncertain.

#### Release Robustness (Appendix A.3)

The headline 84.94% is on the 2,668/252 working redistribution. Repeating the 5-way evaluation on the official GitHub release (2,342/236) gives 82.17% ± 12.86% transductive (80.33% ± 13.94% inductive, macro F1 81.48% ± 13.48%); Welch $t = 1.15$, $p = 0.25$, so the difference is not significant. An MD5 audit found six test images byte-identical to training samples, none in the 135 support leaves; the 27-way 30-seed test shifts from 58.40% to **59.19%** on the sanitized 246-leaf set (+0.79 pp).

### 3. Physical Edge Device Hardware Profiling (Samsung Galaxy S24 FE, ARM64 CPU, INT8)

| Metric | Measured Value | Operational Scope |
| :--- | :---: | :--- |
| **Tier-1 Latency (DINOv2 Small INT8)** | **59.78 ms** | $\approx$16.7 FPS burst throughput for routine foliage |
| **Tier-2 Latency (BioCLIP ViT-B + Fisher)** | **164.52 ms** | $\approx$6.1 FPS deep escalation for ambiguous foliage |
| **Cascaded Average Latency ($p_{95}$)** | **152.01 ms (196.36 ms)** | $\approx$6.6 FPS mean stream throughput (satisfies $\le 170$ ms stream-level average budget) |
| **Sustained Thermal Throughput (600 s Soak)** | **4.26 FPS** | Continuous 100%-duty-cycle thermal envelope on passively cooled handset |
| **Novel-Class Algebraic Solve** | **0.53 s** | Closed-form EJML Cholesky parameter solve on device |
| **Novel-Class Total Enrollment** | **$\approx$8.0 s** | 5 leaves $\times$ 8-view augmentation (40 feature views at 200.1 ms/view) |
| **Peak RAM Footprint** | **497.45 MB** | Peak Proportional Set Size (PSS) memory |
| **Storage Footprint** | **22.8 MB APK** | Standalone base engine ($\approx$107.3 MB total with companion) |

Testbed: Samsung SM-S721B (Galaxy S24 FE), Exynos 2400e, Android 17 (API 37), arm64-v8a / 10 cores, 7,224.3 MB RAM, ONNX Runtime 1.18.0 CPUExecutionProvider, 4 intra-op / 2 inter-op threads, static INT8 with NNAPI disabled.

#### Per-Stage Latency Breakdown ($n = 100$ iterations after 10 warm-up runs)

| Pipeline Stage | Mean ± std (ms) | Median (ms) | $p_{95}$ (ms) |
| :--- | :---: | :---: | :---: |
| Input preprocessing & normalization | 2.59±0.67 | 2.36 | 4.36 |
| Tier-1 DINOv2 Small visual encoder | 57.18±9.13 | 51.50 | 68.84 |
| Uncertainty gate routing decision | <0.01 | <0.01 | <0.01 |
| Tier-2 BioCLIP ViT-B encoder & Fisher solve | 104.74±17.39 | 94.20 | 124.97 |
| Classification output assembly | <0.01 | <0.01 | <0.01 |
| **Cascaded pipeline end-to-end** | **145.37±47.61** | **147.77** | **196.36** |
| Monolithic Tier-2 (all queries) | 164.52±26.77 | 148.73 | 196.36 |

The 145.37 ms cascade is a per-query measurement on the 11-query handset set, not the 9,330-query stream average (152.01 ms). Both rows share $p_{95} = 196.36$ ms because 82% of handset frames (88.05% across 30 episodes) escalate to Tier-2.

#### Closed-Form Adaptation Cost ($N = 440$, $d = 896$, $C = 11$)

| Adaptation Stage | Time (ms) | Complexity |
| :--- | :---: | :---: |
| Support feature extraction (440 augmented views) | 88,055.60 | $O(N(C_{\text{dino}}+C_{\text{bio}}))$ |
| Empirical scatter matrix accumulation | 146.19±2.15 | $O(Nd^2)$ |
| Frobenius Ledoit–Wolf shrinkage estimation | 4.49±0.85 | $O(Nd)$ |
| Cholesky decomposition of regularized covariance | 332.00±2.52 | $O(d^3/3)$ |
| Discriminant projection solve ($W, b$) | 51.31±3.68 | $O(Cd^2)$ |
| **Algebraic adaptation total** | **533.99±6.29** | $O(d^3/3 + Nd^2)$ |
| Complete end-to-end adaptation | 88,589.60 | $O(N(C_{\text{dino}}+C_{\text{bio}}) + d^3/3)$ |

Initializing a full 11-class catalog costs 88.06 s of one-time feature extraction (≈200.1 ms per augmented view, ≈1.6 s per leaf); a single novel class (5 leaves, 40 views) costs ≈8.0 s. Only the 0.53 s algebraic solve is the closed-form part.

### 4. Quantization Resilience (FP32 vs. INT8 ONNX, 8-View Support)

Measured by running the deployed FP32 and INT8 ONNX binaries on identical data (`experiments/quantization_accuracy/`). PlantVillage is a canonical single split; PlantDoc is the 50-episode 5-way 5-shot mean on the working 2,668/252 split.

| Dataset | Stage | FP32 (%) | INT8 (%) | $\Delta$ (pp) |
| :--- | :--- | :---: | :---: | :---: |
| PlantVillage (11-class) | Tier-1 DINOv2 | 87.33 | 87.59 | +0.26 |
| | BioCLIP alone | 92.71 | 92.29 | −0.42 |
| | Fisher ensemble | 96.29 | 96.68 | +0.39 |
| | $+$ transductive | 98.32 | 98.08 | −0.24 |
| PlantDoc (5-way) | Tier-1 DINOv2 | 75.38 | 74.87 | −0.51 |
| | BioCLIP alone | 84.26 | 84.20 | −0.06 |
| | Fisher ensemble | 82.60 | 82.16 | −0.44 |
| | $+$ transductive | 85.71 | 85.01 | −0.70 |
| | Cascaded edge | 83.68 | 83.16 | −0.52 |

No PlantDoc stage loses more than 0.70 pp. Transductive recalibration still recovers 2.85 pp over the inductive Fisher projection under INT8 (3.11 pp under FP32), so quantization does not weaken the adaptation step. Note that the absolute PlantDoc values here come from a fixed 135-leaf support pool and are not numerically identical to the 84.94% cached-embedding headline: the inductive stage reproduces to within 0.01 pp (82.601 here vs 82.597 in Table 6), while the transductive stage reads 85.71% here versus 84.94% there. Use the FP32-vs-INT8 delta, not cross-table absolute comparisons.

### 5. Routing Threshold Sensitivity (8-view support protocol, 30 episodes)

| Threshold policy | Fast-exit (%) | Tier-1 Acc. (%) | Cascaded Acc. (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Aggressive ($\tau=0.10$) | 59.78±3.66 | 96.91±0.96 | 96.64±0.68 | 101.91±3.83 |
| Moderate ($\tau=0.20$) | 31.56±3.62 | 98.97±0.73 | 97.74±0.49 | 131.46±3.80 |
| **Selected ($\tau=0.35$)** | **11.95±2.78** | **99.73±0.37** | **97.93±0.48** | **152.01±2.91** |
| Conservative ($\tau=0.50$) | 4.09±1.57 | 99.93±0.20 | 97.95±0.49 | 160.24±1.64 |
| No fast path (monolithic Tier-2) | 0.00 | – | 97.95±0.49 | 164.52 |

Aggressive policies maximize throughput but drop Tier-1 accuracy below 99%, letting diseased leaves escape undetected. Conservative policies reach 99.93% Tier-1 accuracy but strangle coverage at 4.09%. $\tau=0.35$ balances both.

#### Selective Ranking at the Deployed Operating Point

| Path | Coverage (%) | Accuracy (%) | FNR (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Tier-1 fast path (accepted) | 11.95±2.78 | **99.73±0.37** | **0.16±0.40** | **59.78** |
| Tier-2 escalated path | 88.05±2.78 | 97.68±0.57 | 0.66±0.33 | 164.52 |
| **Cascaded deployment (full stream)** | **100.00** | 97.93±0.48 | 0.60±0.29 | 152.01±2.91 |

The cascade is 0.02 pp below the monolithic Tier-2 classifier (paired $t$-test $p = 0.0039$; Wilcoxon $p = 0.00127$) for a 12.5 ms latency saving — statistically detectable, operationally negligible.
