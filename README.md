# BioDINO-Edge: Gradient-Free Cascades of Frozen Vision Foundation Models for On-Device Few-Shot Plant Disease Diagnosis

![BioDINO-Edge Architecture](assets/fig_architecture.png)

**BioDINO-Edge** is a two-tier, gradient-free few-shot plant disease diagnosis architecture built to minimize missed infections (**false-negative rate, FNR**) and mobile inference latency entirely on device. Rather than fine-tuning neural backbones or concatenating embeddings into a single covariance matrix, BioDINO-Edge extracts frozen **DINOv2 Small** (384-D) and **BioCLIP ViT-B** (512-D) embeddings in separate feature spaces, fits per-backbone regularized Fisher Linear Discriminant Analysis (Fisher-LDA) heads via analytical Ledoit--Wolf shrinkage, and fuses them with BioCLIP botanical text priors without backpropagation or cloud offloading.

At inference time, Tier-1 applies a calibrated 384-D DINOv2 Mahalanobis head with Bayesian healthy-class cost weighting ($\beta_h = 0.70$). A dual-metric Shannon confidence gate ($\tau = 0.90$) with a **non-healthy fast-exit filter** resolves clear diseased leaves in **43.10 ms** (23.20 FPS), while forwarding uncertain queries and *every* healthy-flagged leaf to the multimodal Tier-2 path (**125.22 ms**) for deep split-backbone verification and online FIFO transductive recalibration.

---

## Repository Structure

### Core Pipeline (`pipeline/`)

* **`core_math.py`**: Analytical mathematical primitives: per-backbone regularized Fisher-LDA / Mahalanobis fitting (`fit_mahalanobis`, `fit_split_mahalanobis`), Ledoit--Wolf shrinkage covariance estimation, calibrated logit scaling ($s_{\text{cal}} = 0.0438$, $s_{\text{split}} = 0.02$), Bayesian healthy-class cost weighting ($\beta_h = 0.70$), dual-metric Shannon confidence gating (`cascade_route`), and transductive centroid/covariance recalibration (`refine_transductive`).
* **`biodino_edge_pipeline.py`**: End-to-end two-tier evaluation pipeline supporting inductive, transductive, and cascaded execution across 8-view and single-view support protocols.
* **`biodino_hierarchical_pipeline.py`**: Crop-guided prior conditioning and automated species-router evaluation for 27-way field foliage.
* **`taxonomic_prompts.py`**: Positive-only histological BioCLIP prompt templates across crops and foliar pathologies (omitting negated healthy descriptions to prevent text-prototype drift toward disease clusters).
* **`data_engine.py`**: Stratified few-shot episode sampling, 8-view geometric/photometric support expansion, and MD5 exact-duplicate filtering between training and test partitions.
* **`export_edge_models.py`**: Exports DINOv2 Small (Tier-1) and BioCLIP ViT-B (Tier-2 companion) to ONNX with dynamic INT8 `MatMul` quantization (`QuantType.QInt8`).
* **`benchmark_engine.py` & `demo_predict.py`**: Hardware latency harness and standalone single-leaf CLI inference tool.

### Validation & Reproduction Suite (`experiments/`)

Manuscript tables map directly to the verified evaluation artifacts and on-device Galaxy S24 FE logs:

* **`experiments/baseline_comparison/run_controlled_baselines.py`** → `plantvillage_singleview_baselines.json` (**Tables 3–4, A.21**): Single-view controlled comparison against zero-shot BioCLIP, Tip-Adapter, ridge regression, multinomial logistic regression, Prototypical Networks, BD-CSPN, TIM, and LaplacianShot across 11-class and 5-way ($1, 5, 10, 15$-shot) regimes.
* **`experiments/paper_rerun/run_batchsize_sensitivity.py`** → `results/streaming_chunk_size_sensitivity.json` (**Table 5**): Sequential and chunked streaming comparison ($B \in \{1, 25, 100, 200, \text{all}\}$) against LaplacianShot and Label Propagation.
* **`experiments/paper_rerun/run_laplacianshot_plantdoc.py`**, **`run_plantdoc_5way_50ep_comparison.py`**, & **`run_cascade_b070_matched.py`** → `results/plantdoc_5way_laplacianshot_baseline.json`, `results/eightview_cascade_matched_results.json` (**Tables 6, 10, 17**): 50-episode 5-way 5-shot fresh-support evaluation on official PlantDoc (2,342 train / 236 test), safety bias ($\beta_h$) / non-healthy fast-exit ablations, and field calibration metrics.
* **`experiments/transductive_validation/run_transductive_validation.py`** → `plantvillage_transductive_validation.json` (**Tables 7–9, 18**): 30-episode 8-view PlantVillage hypothesis testing (paired $t$, Wilcoxon, Binomial Sign Test), component/encoder ablations, and transductive hyperparameter sensitivity sweeps ($w_{\mathrm{sup}}$, $\tau_{\text{anchor}}$, buffer capacity).
* **`experiments/quantization_accuracy/run_split_mahal_quantization.py`** & **`run_split_mahal_quantization_fresh.py`** → `results/plantvillage_fp32_int8_quantization_audit.json`, `results/plantdoc_fresh_support_quantization_audit.json` (**Table 11**): FP32-vs-INT8 ONNX numerical parity audit on PlantVillage and fresh-support PlantDoc.
* **`experiments/edge_device_benchmark/`** → `results/mobile_cpu_profiling_report.json` (**Tables 2, 12, 15, 16**): Physical on-device ARM64 CPU profiling on Samsung Galaxy S24 FE (latency, 600 s thermal soak, PSS memory, closed-form Cholesky adaptation breakdown).
* **`experiments/routing_calibration_validation/run_routing_and_calibration_validation.py`** → `uncertainty_routing_and_calibration.json` (**Tables 13–14, 17, 20; Figs. 2–4**): Tier-separated accuracy/FNR/latency, $\tau \in [0.50, 0.98]$ sweep, temperature-scaled calibration (ECE, MCE, Brier, AURC), and canonical 9,330-leaf confusion/per-class metrics.
* **`experiments/augmentation_sensitivity/run_augmentation_sensitivity.py`** → `results/multiview_augmentation_sensitivity.json` (**Table 19**): Support view-count sweep ($v \in \{1, 2, 4, 8\}$), geometric vs. photometric ablations, and `Replicate-8` Ledoit--Wolf shrinkage control.
* **`experiments/paper_rerun/run_plantdoc_27way_30seed_and_cropguided.py`** → `results/plantdoc_27way_30seed_cropguided_dedup.json` (**Appendix A.3–A.4, Table A.22**): 30-seed 27-way PlantDoc stress test (`236` official queries and `225` MD5-deduplicated queries), equal-coverage selective ranking, and INT8/FP32 crop-guided routing.
* **`experiments/paper_rerun/plot_evaluation_figures.py`**: Regenerates publication figures (`fig_architecture`, `fig_tau_sensitivity`, `fig_risk_coverage`, `fig_calibration`, `fig_confusion`).

---

## Validated Benchmark Results (Manuscript Tables 3–20 & A.21–A.24)

### 1. PlantVillage Benchmark (11 Novel Classes across Apple, Grape, Potato; 5-Shot)

Headline results use the deployed **8-view support-expanded protocol** ($N = 440$ support views per episode, $9,330$ queries across 30 episodes; $\beta_h = 0.70$, $\tau = 0.90$, non-healthy fast-exit filter). Controlled comparison tables (Tables 3–5) use single-view reference features so every baseline sees identical support and query embeddings.

| Metric / Operating Mode | Measured Value | Manuscript Ref. | Notes |
| :--- | :---: | :---: | :--- |
| **Cascaded Edge System (8-view, 30 ep)** | **96.72% $\pm$ 0.91%** | Tables 10, 13–14 | **0.65% $\pm$ 0.30% FNR**, **84.92 $\pm$ 2.67 ms** stream mean (**11.78 FPS**) |
| **Transductive Split-Fisher (Monolithic Tier-2)** | **96.78% $\pm$ 0.90%** | Tables 7–10, 14 | +0.48 pp over inductive (28/2 wins, $p = 3.16 \times 10^{-8}$, Binomial $p = 8.68 \times 10^{-7}$) |
| **Inductive Split-Fisher Baseline (8-view)** | 96.30% $\pm$ 1.03% | Tables 7, 9 | **0.68% $\pm$ 0.30% FNR** |
| **Tier-1 Fast-Exit Path ($\tau = 0.90$, non-healthy exit)** | **99.15% $\pm$ 0.40%** | Table 13 | **49.07% $\pm$ 3.25% coverage**, **0.00% $\pm$ 0.00% FNR**, **43.10 ms** latency |
| **Tier-2 Escalated Path (remaining queries)** | 94.39% $\pm$ 1.52% | Table 13 | 50.93% $\pm$ 3.25% coverage, 1.82% $\pm$ 0.83% FNR, 125.22 ms latency |
| **Canonical Single Run / Peak Episode** | 96.69% / **98.47%** | Tables 8, 20 | Macro F1 **0.960**, **0.90% FNR**, **0.054%** cross-species confusion (5/9,330) |
| **Calibrated Probability / Selective Risk** | **ECE 0.59% / AURC 0.41%** | Table 17 | Held-out split at $T=0.41$ (0.34% full ECE, MCE 11.77%, Brier 0.056) |

#### Controlled Baseline Parity & Streaming Resilience (Tables 3–5, Single-View Reference)

| Method | 5-Way 1-Shot | 5-Way 5-Shot | 11-Class Acc. | 11-Class F1 | 11-Class FNR ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-shot BioCLIP (512-D) | 38.89$\pm$12.78 | 38.86$\pm$12.79 | 19.18$\pm$0.02 | 18.49 | 34.00 |
| Tip-Adapter (512-D / 896-D) | 45.15 / -- | 68.63 / 73.02 | 49.97 / 55.60 | 46.54 / 51.15 | 28.68 / -- |
| Ridge / Multinomial Logistic (896-D) | -- / -- | 97.74 / 97.67 | 93.83 / 93.63 | 92.47 / 92.52 | -- / -- |
| Prototypical Networks (896-D) | 88.44$\pm$9.12 | 97.45$\pm$2.03 | 93.28$\pm$1.24 | 92.46 | 1.68 |
| TIM / BD-CSPN (896-D, full batch) | -- / -- | 96.43 / 98.22 | 91.40 / 94.82 | 89.20 / 93.66 | -- / -- |
| LaplacianShot (896-D, full offline batch) | -- | **99.50$\pm$0.82** | **98.49$\pm$0.59** | **98.70** | **0.10** |
| **BioDINO-Edge Inductive (Split 512+384-D)** | 88.78$\pm$8.70 | 97.97$\pm$2.01 | 95.14$\pm$1.21 | 94.80 | 0.78 |
| **BioDINO-Edge Transductive (Split 512+384-D)** | **95.25$\pm$6.39** | 98.66$\pm$1.33 | 96.52$\pm$0.96 | 96.19 | 0.69 |

Under sequential/chunked streaming (**Table 5**, 30 paired episodes, 600 queries/episode):
* **One leaf at a time ($B=1$)**: BioDINO-Edge **95.44%** (**0.58% FNR**) vs. LaplacianShot 94.22% (1.56% FNR), $+1.22$ pp.
* **Chunked ($B=25$ / $100$ / $200$)**: BioDINO-Edge **95.51% / 95.64% / 96.33%** (**1.20% / 1.13% / 0.83% FNR** transductive; **1.14% / 1.02% / 0.75%** cascaded) vs. LaplacianShot 39.73% / 70.78% / 87.30% (**27.56% / 13.26% / 5.17% FNR**).

### 2. In-The-Wild PlantDoc Evaluation (Official Release: 2,342 Train / 236 Test, 27 Classes)

| Evaluation Setting | BioDINO-Edge | Comparator | Statistical Comparison | Ref. |
| :--- | :---: | :---: | :--- | :--- |
| **5-Way 5-Shot (50 Ep., Fresh Support)** | **84.91% $\pm$ 10.21%** (Trans.)<br>**84.13% $\pm$ 10.45%** (Casc.) | 60.93% $\pm$ 15.84% (LaplacianShot)<br>83.09% $\pm$ 12.37% (Static Blend) | **+23.98 pp** vs. LapShot (48/2 wins, paired $p = 1.44 \times 10^{-18}$, Binomial $p = 2.27 \times 10^{-12}$); F1 **+2.22 pp** ($p=0.034$) and **FNR 0.92% vs. 1.56%** ($p=0.020$) vs. Static Blend | Table 6, Table 17 |
| **27-Way Stress Test (30 Seeds, 236 Queries)** | **57.25% $\pm$ 2.98%** (Trans.)<br>57.08% $\pm$ 3.00% (Casc.) | 57.29% $\pm$ 2.85% (Static Blend) | Top-1 accuracy tied ($p = 0.93$), **Macro F1 56.64% vs. 55.37%** ($p = 0.025$), **FNR 1.58% vs. 3.97%** ($p = 1.38 \times 10^{-7}$, Binomial $p = 8.05 \times 10^{-7}$) | Appendix A.4, Table A.22 |
| **27-Way Clean MD5-Dedup (225 Queries)** | **58.46% $\pm$ 2.93%** (Trans.)<br>58.28% $\pm$ 2.95% (Casc.) | 58.65% $\pm$ 3.04% (Static Blend) | Removing 11 exact train--test duplicates raises accuracy by $+1.21$ pp (no optimistic leakage) | Appendix A.3 |

### 3. On-Device Hardware Profiling (Samsung Galaxy S24 FE, ARM64 CPU, INT8 ONNX)

Testbed (**Table 2**): Samsung SM-S721B (`r12s`), Exynos 2400e (`s5e9945`), Android 17 (API 37), `arm64-v8a` 10-core CPU, 7,224.3 MB RAM, ONNX Runtime 1.18.0 (`CPUExecutionProvider`, 4 intra-op / 2 inter-op threads, NNAPI disabled).

| Metric | Measured Value | Manuscript Ref. | Operational Context |
| :--- | :---: | :---: | :--- |
| **Tier-1 Latency (DINOv2 INT8)** | **43.10 ms** (**23.20 FPS**) | Tables 12–13, 15 | Preprocess 1.88 ms + encoder 41.20 ms + Shannon gate 0.02 ms |
| **Tier-2 Monolithic Latency (BioCLIP + Split Fisher)** | **125.22 ms** | Tables 12–13 | Incremental Tier-2 cost: 82.12 ms |
| **30-Episode Weighted Mean Stream Latency** | **84.92 $\pm$ 2.67 ms** (**11.78 FPS**) | Table 13 | 32.2% latency reduction vs. monolithic Tier-2 ($49.07\%$ fast exit) |
| **11-Query Handset Run / $p_{95}$ Tail** | 125.22 ms / **138.75 ms** | Table 12 | 0.00% handset fast-exit at $\tau=0.90$; intermittent budget $\overline{L}_{\text{inf}} \le 170$ ms |
| **Sustained Continuous Throughput (600 s Soak)** | **5.48 FPS** (3,290 queries) | Table 15 | 100%-duty-cycle passive thermal envelope (thermal status $0 \rightarrow 1$) |
| **Closed-Form Adaptation (Algebra / Extraction)** | **137.84 ms (0.14 s)** / **70.69 s** | Table 16 | Split-Fisher algebra **0.14 s** (joint 896-D: 306.18 ms / 0.31 s); **$\approx$6.43 s** feature extraction per 5-leaf novel class |
| **Memory & Storage Footprint** | **454.53 MB PSS** / **107.3 MB** | Section 4.5, Table 15 | Transient init peak 495.60 MB (308.37 MB after Tier-2 load); APK $\approx$22.8 MB (`22.0 MB` Tier-1 + `85.3 MB` Tier-2 ONNX) |
| **Quantization Shift (FP32 $\rightarrow$ INT8)** | **$-0.14$ pp** (PV) / **$-0.60$ pp** (PD) | Table 11 | Cascaded accuracy delta under INT8 ONNX binaries |

---

## Citation

If you use this codebase or benchmark artifacts in your research, please cite:

```bibtex
@article{alsaadi2026biodinoedge,
  title   = {BioDINO-Edge: Gradient-Free Cascades of Frozen Vision Foundation Models for On-Device Few-Shot Plant Disease Diagnosis},
  author  = {Javidi Alsaadi, Reyhane and Samadzadeh, Mohammad Reza},
  year    = {2026},
  note    = {Manuscript submitted for publication; code and reproducible artifacts at https://github.com/reyhane-code/BioDINO-Edge}
}
```
