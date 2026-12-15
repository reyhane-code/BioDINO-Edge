# -*- coding: utf-8 -*-
"""
Audit Script 2: PlantDoc 27-Way 30-Seed Evaluation (#1b, #4),
Equal-Coverage / Abstention Comparison (#1a), and INT8 8-View Crop-Guided Verification (#1c).
================================================================================================
Uses:
  - cache_artifacts/pd_official_8view_embeddings.pt (Official PlantDoc 27-way 30-seed & dedup audit)
  - cache_artifacts/pv_novel_embeddings.pt (for PV equal-coverage abstention comparison)
  - cache_artifacts/biodino_mobile_int8.onnx & biodino_companion_int8.onnx (for INT8/8-view
    verification of hierarchical MoE / crop-guided mode)

Outputs: experiments/paper_rerun/results/plantdoc_27way_30seed_cropguided_dedup.json
"""

import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats as sstats
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "pipeline"), str(ROOT / "experiments" / "quantization_accuracy")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.biodino_hierarchical_pipeline import EdgeConfig, evaluate_hierarchical_moe  # noqa: E402
from pipeline.core_math import (  # noqa: E402
    S_CAL_DEFAULT,
    S_SPLIT_DEFAULT,
    apply_healthy_cost,
    calculate_shannon_confidence,
    cascade_route,
    compute_class_prototypes,
    fit_split_mahalanobis,
)
from pipeline.data_engine import (  # noqa: E402
    compute_clean_test_mask,
    find_healthy_indices,
    load_plantdoc,
    load_plantvillage,
)
import open_clip  # noqa: E402
import run_quantization_accuracy as R  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "results" / "plantdoc_27way_30seed_cropguided_dedup.json"
MANIFEST_CSV = ROOT / "experiments" / "paper_rerun" / "plantdoc_split_manifest.csv"
PD_OFFICIAL_ROOT = ROOT / "plantdoc_extracted" / "PlantDoc-Dataset-master"
PD_CACHE = ROOT / "cache_artifacts" / "pd_official_8view_embeddings.pt"
PV_CACHE = ROOT / "cache_artifacts" / "pv_novel_embeddings.pt"

SEED = 42
K_SHOT = 5
N_VIEWS = 8
N_SEEDS = 30
SCALE = 20.0
W_TEXT = 0.20
W_BASE = 0.65
W_LDA = 0.75
BETA_H = 0.70
TAU = 0.90

PD_HEALTHY_NAMES = {
    "Apple_leaf", "Bell_pepper_leaf", "Blueberry_leaf", "Cherry_leaf",
    "Peach_leaf", "Raspberry_leaf", "Soyabean_leaf", "Strawberry_leaf",
    "Tomato_leaf", "grape_leaf",
}


def species_of(name: str) -> str:
    if name.startswith("Bell_pepper"):
        return "bell_pepper"
    return name.split("_")[0].lower()


def bin_stats(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce = 0.0, 0.0
    n_tot = len(conf)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        n = int(m.sum())
        if n == 0:
            continue
        gap = abs(float(correct[m].mean()) - float(conf[m].mean()))
        ece += gap * n / n_tot
        mce = max(mce, gap)
    return 100.0 * ece, 100.0 * mce


def aurc_score(scores: np.ndarray, correct: np.ndarray) -> float:
    order = np.argsort(-scores)
    cs = correct[order].astype(np.float64)
    k = np.arange(1, len(cs) + 1)
    return float(100.0 * (1.0 - np.cumsum(cs) / k).mean())


def multiclass_brier(probs: np.ndarray, y: np.ndarray, C: int) -> float:
    onehot = np.eye(C, dtype=np.float64)[y]
    return float(np.mean(np.sum((probs.astype(np.float64) - onehot) ** 2, axis=-1)))


def eval_metrics(preds: np.ndarray, probs: np.ndarray, targets: np.ndarray,
                 healthy_idx: List[int], species_arr: np.ndarray, C: int) -> Dict[str, float]:
    acc = float(accuracy_score(targets, preds) * 100.0)
    f1 = float(f1_score(targets, preds, average="macro", zero_division=0) * 100.0)
    diseased = ~np.isin(targets, healthy_idx)
    fnr = float(np.isin(preds, healthy_idx)[diseased].sum() / diseased.sum() * 100.0) if diseased.sum() > 0 else 0.0
    cross = float((species_arr[targets] != species_arr[preds]).mean() * 100.0)
    maxp = probs.max(axis=-1)
    corr = (preds == targets).astype(np.float64)
    ece, mce = bin_stats(maxp, corr)
    brier = multiclass_brier(probs, targets, C)
    aurc_mp = aurc_score(maxp, corr)
    shannon_c = calculate_shannon_confidence(torch.tensor(probs, dtype=torch.float32), C).numpy()
    aurc_sh = aurc_score(shannon_c, corr)
    return dict(acc=acc, f1=f1, fnr=fnr, cross_species=cross, ece=ece, mce=mce,
                brier=brier, aurc_maxp=aurc_mp, aurc_shannon=aurc_sh)


def selective_at_coverage(scores: np.ndarray, preds: np.ndarray, targets: np.ndarray,
                          healthy_idx: List[int], coverage_frac: float) -> Dict[str, float]:
    n = len(targets)
    k = max(1, min(n, int(round(coverage_frac * n))))
    idx = np.argsort(-scores)[:k]
    acc = float(np.mean(preds[idx] == targets[idx]) * 100.0)
    dis = ~np.isin(targets[idx], healthy_idx)
    fnr = float(np.isin(preds[idx], healthy_idx)[dis].sum() / dis.sum() * 100.0) if dis.sum() > 0 else 0.0
    return dict(coverage_pct=float(100.0 * k / n), n_accepted=int(k), acc=acc, risk=100.0 - acc, fnr=fnr)


def paired_stats(a: np.ndarray, b: np.ndarray, label: str) -> Dict:
    diff = b - a
    n = len(diff)
    sd = float(diff.std(ddof=1))
    t_v, p_t = sstats.ttest_rel(b, a)
    try:
        w_v, p_w = sstats.wilcoxon(b, a)
    except ValueError:
        w_v, p_w = float("nan"), float("nan")
    wins, losses, ties = int((diff > 0).sum()), int((diff < 0).sum()), int((diff == 0).sum())
    p_sign = float(sstats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    ci = float(sstats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return dict(
        pair=label, n=n, mean_a=float(a.mean()), mean_b=float(b.mean()),
        mean_diff_pp=float(diff.mean()), std_diff_pp=sd,
        ci95_diff_pp=[float(diff.mean() - ci), float(diff.mean() + ci)],
        paired_t=float(t_v), paired_p=float(p_t),
        wilcoxon_w=float(w_v), wilcoxon_p=float(p_w),
        sign_p=p_sign, wins_b=wins, losses_b=losses, ties=ties,
        cohens_dz=float(diff.mean() / sd) if sd > 0 else float("inf"),
    )


def run_30seed_27way() -> Dict:
    """Runs 30 independent seeds (42 + 17*ep) on PlantDoc 27-way using cached 8-view embeddings."""
    pd_cache = torch.load(PD_CACHE, map_location="cpu", weights_only=False)
    classes = pd_cache["classes"]
    C = len(classes)
    tr_y = pd_cache["train_labels"].numpy()
    tr_bio8 = pd_cache["train_bio_8view"]
    tr_dino8 = pd_cache["train_dino_8view"]
    te_y = pd_cache["test_labels"].numpy()
    te_bio = pd_cache["test_bio"]
    te_dino = pd_cache["test_dino"]
    te_paths = pd_cache["test_paths"]
    text_protos = pd_cache["text_protos"]

    if "clean_test_mask" in pd_cache:
        clean_mask = pd_cache["clean_test_mask"].numpy().astype(bool)
    else:
        cm_list, _ = compute_clean_test_mask(pd_cache["train_paths"], te_paths)
        clean_mask = np.array(cm_list, dtype=bool)
    n_all = int(len(te_y))
    n_clean = int(clean_mask.sum())

    healthy_idx = [i for i, c in enumerate(classes) if c in PD_HEALTHY_NAMES]
    species_arr = np.array([species_of(c) for c in classes])
    tr_idx_by_c = [np.where(tr_y == c)[0].tolist() for c in range(C)]

    cfg = EdgeConfig(seed=SEED, k_shot=K_SHOT)
    te_joint = torch.cat([te_bio, te_dino], dim=-1)
    te_joint_np = te_joint.numpy()

    methods = [
        "static_blend", "static_blend_b070", "tier1_mahal_cal_b070",
        "split_ind_b070", "split_tr_b070", "casc_b070_t090_nohf",
        "text_only", "dino_only", "bio_only",
    ]
    per_seed = {m: [] for m in methods}
    per_seed_clean = {"static_blend": [], "static_blend_b070": [], "split_ind_b070": [], "split_tr_b070": [], "casc_b070_t090_nohf": []}
    fast_exits = []
    hier_crop_guided, hier_hard_top1, hier_router_top1 = [], [], []
    cov_grid = [0.20, 0.40, 0.60, 0.80, 1.00]
    eq_cov_records: Dict[str, Any] = {"gate_matched": [], **{str(c): {"static_blend": [], "split_tr_b070": [], "casc_b070_t090_nohf": []} for c in cov_grid}}

    for ep in range(N_SEEDS):
        rng = random.Random(SEED + ep * 17)
        si = []
        for c in range(C):
            sh = tr_idx_by_c[c].copy()
            rng.shuffle(sh)
            si.extend(sh[:K_SHOT])
        si_np = np.array(si)
        sb = tr_bio8[si_np].reshape(-1, 512)
        sd = tr_dino8[si_np].reshape(-1, 384)
        sy = torch.repeat_interleave(torch.tensor(tr_y[si_np], dtype=torch.long), N_VIEWS)
        sj = torch.cat([sb, sd], dim=-1).numpy()
        sy_np = sy.numpy()

        dp = compute_class_prototypes(sd, sy, C)
        bp = F.normalize((1.0 - W_TEXT) * compute_class_prototypes(sb, sy, C) + W_TEXT * text_protos, dim=-1)
        dl = SCALE * (te_dino @ dp.t())
        bl = SCALE * (te_bio @ bp.t())
        tl = SCALE * (te_bio @ text_protos.t())

        blend_prob = F.softmax(W_BASE * bl + (1.0 - W_BASE) * dl, dim=-1).numpy()
        blend_b070_prob = apply_healthy_cost(blend_prob, healthy_idx, BETA_H)

        sp = fit_split_mahalanobis(
            sb, sd, sy_np, te_bio, te_dino, text_protos, C,
            support_weight=1, max_anchors=2, conf_threshold=None,
            s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT, scale=SCALE, w_lda=W_LDA,
        )
        t1_b070_prob = apply_healthy_cost(sp["t1_prob_raw"], healthy_idx, BETA_H)
        split_ind_prob = apply_healthy_cost(sp["split_ind_prob"], healthy_idx, BETA_H)
        split_tr_prob = apply_healthy_cost(sp["split_tr_prob"], healthy_idx, BETA_H)
        casc = cascade_route(sp["t1_prob_raw"], sp["split_tr_prob"], healthy_idx, C,
                             beta_h=BETA_H, tau_conf=TAU, nohf=True)
        casc_prob = casc["casc_prob"]
        fast_mask = casc["fast_mask"]
        fast_exits.append(float(100.0 * fast_mask.mean()))

        probs_map = {
            "static_blend": blend_prob,
            "static_blend_b070": blend_b070_prob,
            "tier1_mahal_cal_b070": t1_b070_prob,
            "split_ind_b070": split_ind_prob,
            "split_tr_b070": split_tr_prob,
            "casc_b070_t090_nohf": casc_prob,
            "text_only": F.softmax(tl, dim=-1).numpy(),
            "dino_only": F.softmax(dl, dim=-1).numpy(),
            "bio_only": F.softmax(bl, dim=-1).numpy(),
        }
        preds_probs = {k: (pb.argmax(axis=-1), pb) for k, pb in probs_map.items()}
        for m, (pr, pb) in preds_probs.items():
            per_seed[m].append(eval_metrics(pr, pb, te_y, healthy_idx, species_arr, C))

        # Deduplicated clean official subset
        for m in per_seed_clean:
            pr, pb = preds_probs[m]
            per_seed_clean[m].append(eval_metrics(pr[clean_mask], pb[clean_mask], te_y[clean_mask], healthy_idx, species_arr, C))

        # Equal-coverage / abstention comparison
        cov_t1 = float(fast_mask.mean())
        t1_pred = t1_b070_prob.argmax(axis=-1)
        blend_pred, tr_pred, casc_pred = preds_probs["static_blend"][0], preds_probs["split_tr_b070"][0], preds_probs["casc_b070_t090_nohf"][0]
        if cov_t1 > 0:
            sb_scores = calculate_shannon_confidence(torch.from_numpy(blend_prob).float(), C).numpy()
            tr_scores = calculate_shannon_confidence(torch.from_numpy(split_tr_prob).float(), C).numpy()
            eq_cov_records["gate_matched"].append({
                "coverage_pct": 100.0 * cov_t1,
                "tier1_gate_acc": float(np.mean(t1_pred[fast_mask] == te_y[fast_mask]) * 100.0),
                "static_blend_at_same_cov": selective_at_coverage(sb_scores, blend_pred, te_y, healthy_idx, cov_t1)["acc"],
                "split_tr_at_same_cov": selective_at_coverage(tr_scores, tr_pred, te_y, healthy_idx, cov_t1)["acc"],
            })
        sb_mp = blend_prob.max(axis=-1)
        tr_mp = split_tr_prob.max(axis=-1)
        ca_mp = casc_prob.max(axis=-1)
        for cov in cov_grid:
            eq_cov_records[str(cov)]["static_blend"].append(selective_at_coverage(sb_mp, blend_pred, te_y, healthy_idx, cov)["acc"])
            eq_cov_records[str(cov)]["split_tr_b070"].append(selective_at_coverage(tr_mp, tr_pred, te_y, healthy_idx, cov)["acc"])
            eq_cov_records[str(cov)]["casc_b070_t090_nohf"].append(selective_at_coverage(ca_mp, casc_pred, te_y, healthy_idx, cov)["acc"])

        # Hierarchical MoE / Crop-Guided across 30 seeds
        h_res = evaluate_hierarchical_moe(sj, sy_np, te_joint_np, te_y.tolist(), classes, cfg, device=torch.device("cpu"))
        hier_crop_guided.append(h_res["crop_guided"]["accuracy"])
        hier_hard_top1.append(h_res["hard_router_top1"]["accuracy"])
        hier_router_top1.append(h_res["router_accuracy"]["top1"])

    def summarize(records: List[Dict[str, float]]) -> Dict:
        out = {}
        for k in records[0].keys():
            v = np.array([r[k] for r in records], dtype=np.float64)
            m, sd = float(v.mean()), float(v.std(ddof=0))
            ci = float(1.96 * sd / np.sqrt(len(v)))
            out[k] = dict(mean=m, std=sd, ci95=[m - ci, m + ci], min=float(v.min()), max=float(v.max()))
        return out

    summary = {m: summarize(per_seed[m]) for m in methods}
    summary_clean = {m: summarize(per_seed_clean[m]) for m in per_seed_clean}

    acc_sb = np.array([r["acc"] for r in per_seed["static_blend"]])
    acc_sb07 = np.array([r["acc"] for r in per_seed["static_blend_b070"]])
    acc_ind = np.array([r["acc"] for r in per_seed["split_ind_b070"]])
    acc_tr = np.array([r["acc"] for r in per_seed["split_tr_b070"]])
    acc_ca = np.array([r["acc"] for r in per_seed["casc_b070_t090_nohf"]])
    f1_sb = np.array([r["f1"] for r in per_seed["static_blend"]])
    f1_tr = np.array([r["f1"] for r in per_seed["split_tr_b070"]])
    f1_ca = np.array([r["f1"] for r in per_seed["casc_b070_t090_nohf"]])
    fnr_sb = np.array([r["fnr"] for r in per_seed["static_blend"]])
    fnr_sb07 = np.array([r["fnr"] for r in per_seed["static_blend_b070"]])
    fnr_tr = np.array([r["fnr"] for r in per_seed["split_tr_b070"]])
    fnr_ca = np.array([r["fnr"] for r in per_seed["casc_b070_t090_nohf"]])

    paired = {
        "split_ind_vs_static_blend_acc": paired_stats(acc_sb, acc_ind, "split_ind_b070 minus static_blend (acc)"),
        "split_tr_vs_static_blend_acc": paired_stats(acc_sb, acc_tr, "split_tr_b070 minus static_blend (acc)"),
        "split_tr_vs_static_blend_b070_acc": paired_stats(acc_sb07, acc_tr, "split_tr_b070 minus static_blend_b070 (acc)"),
        "casc_vs_static_blend_acc": paired_stats(acc_sb, acc_ca, "casc_b070_t090_nohf minus static_blend (acc)"),
        "split_tr_vs_split_ind_acc": paired_stats(acc_ind, acc_tr, "split_tr_b070 minus split_ind_b070 (acc)"),
        "split_tr_vs_static_blend_f1": paired_stats(f1_sb, f1_tr, "split_tr_b070 minus static_blend (f1)"),
        "casc_vs_static_blend_f1": paired_stats(f1_sb, f1_ca, "casc_b070_t090_nohf minus static_blend (f1)"),
        "split_tr_vs_static_blend_fnr": paired_stats(fnr_sb, fnr_tr, "split_tr_b070 minus static_blend (fnr)"),
        "casc_vs_static_blend_fnr": paired_stats(fnr_sb, fnr_ca, "casc_b070_t090_nohf minus static_blend (fnr)"),
        "casc_vs_static_blend_b070_fnr": paired_stats(fnr_sb07, fnr_ca, "casc_b070_t090_nohf minus static_blend_b070 (fnr)"),
    }

    eq_summary = {
        "gate_matched": {
            k: dict(mean=float(np.mean([r[k] for r in eq_cov_records["gate_matched"]])),
                    std=float(np.std([r[k] for r in eq_cov_records["gate_matched"]])))
            for k in ("coverage_pct", "tier1_gate_acc", "static_blend_at_same_cov", "split_tr_at_same_cov")
        } if eq_cov_records["gate_matched"] else None,
        "coverage_sweep": {
            str(cov): {
                m: dict(mean=float(np.mean(eq_cov_records[str(cov)][m])),
                        std=float(np.std(eq_cov_records[str(cov)][m])))
                for m in ("static_blend", "split_tr_b070", "casc_b070_t090_nohf")
            }
            for cov in cov_grid
        },
        "fast_exit_pct": dict(mean=float(np.mean(fast_exits)), std=float(np.std(fast_exits))),
    }

    hier_30 = {
        "crop_guided_acc": dict(mean=float(np.mean(hier_crop_guided)), std=float(np.std(hier_crop_guided))),
        "hard_router_top1_acc": dict(mean=float(np.mean(hier_hard_top1)), std=float(np.std(hier_hard_top1))),
        "router_top1_acc": dict(mean=float(np.mean(hier_router_top1)), std=float(np.std(hier_router_top1))),
    }

    return dict(
        n_seeds=N_SEEDS,
        seed_rule="42 + 17*ep",
        n_test_all=n_all,
        n_test_clean=n_clean,
        summary_official_all=summary,
        summary_clean_dedup=summary_clean,
        paired=paired,
        equal_coverage_comparison=eq_summary,
        hierarchical_moe_30seed=hier_30,
    )


def run_pv_equal_coverage() -> Dict:
    """Equal-coverage / abstention comparison on canonical PlantVillage 11-class (seed=42, 9,330 queries)."""
    data = torch.load(PV_CACHE, map_location="cpu", weights_only=False)
    bio, dino = data["bio_feats"], data["dino_feats"]
    labels = data["labels"].numpy()
    paths = data["paths"]
    classes = data["novel_classes"]
    text_protos = data["bio_text_protos"]
    C = len(classes)
    healthy_idx = find_healthy_indices(classes)
    class_idx = [np.where(labels == c)[0].tolist() for c in range(C)]

    # Use raw 5-shot canonical split (ep=0) on cached embeddings
    rng = random.Random(SEED)
    si, qi = [], []
    for c in range(C):
        sh = class_idx[c].copy()
        rng.shuffle(sh)
        si.extend(sh[:K_SHOT])
        qi.extend(sh[K_SHOT:])

    sb, sd, sy = bio[si], dino[si], torch.tensor(labels[si], dtype=torch.long)
    qb, qd, qy = bio[qi], dino[qi], labels[qi]
    qj = torch.cat([qb, qd], dim=-1)

    dp = compute_class_prototypes(sd, sy, C)
    bp = F.normalize((1.0 - W_TEXT) * compute_class_prototypes(sb, sy, C) + W_TEXT * text_protos, dim=-1)
    dl = SCALE * (qd @ dp.t())
    bl = SCALE * (qb @ bp.t())
    # ---- PV Equal-Coverage (8-view canonical) with new Mahal_cal + Split-Fisher ----
    blend_prob = F.softmax(W_BASE * bl + (1.0 - W_BASE) * dl, dim=-1)
    blend_pred = blend_prob.argmax(-1).numpy()
    sb_shannon = calculate_shannon_confidence(blend_prob, C).numpy()
    sp = fit_split_mahalanobis(
        sb, sd, sy.numpy(), qb, qd, text_protos, C,
        support_weight=3, max_anchors=20, conf_threshold=0.70,
        s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT, scale=SCALE, w_lda=W_LDA,
    )
    split_tr_adj = apply_healthy_cost(sp["split_tr_prob"], healthy_idx, BETA_H)
    casc = cascade_route(sp["t1_prob_raw"], sp["split_tr_prob"], healthy_idx, C,
                         beta_h=BETA_H, tau_conf=TAU, nohf=True)
    fast_mask = casc["fast_mask"]
    cov_gate = float(fast_mask.mean())
    tr_shannon = calculate_shannon_confidence(torch.from_numpy(split_tr_adj).float(), C).numpy()

    return {
        "gate_coverage_pct": float(100.0 * cov_gate),
        "tier1_gate_acc": float(np.mean(casc["t1_adj"].argmax(-1)[fast_mask] == qy[fast_mask]) * 100.0) if fast_mask.any() else None,
        "static_blend_at_gate_cov_shannon": selective_at_coverage(sb_shannon, blend_pred, qy, healthy_idx, cov_gate),
        "split_tr_at_gate_cov_shannon": selective_at_coverage(tr_shannon, split_tr_adj.argmax(-1), qy, healthy_idx, cov_gate),
        "full_coverage": {
            "static_blend_acc": float(np.mean(blend_pred == qy) * 100.0),
            "split_tr_b070_acc": float(np.mean(split_tr_adj.argmax(-1) == qy) * 100.0),
        },
    }


def run_int8_8view_cropguided() -> Dict:
    """Verifies crop-guided & Split-Fisher on deployed INT8 ONNX binaries + Official PlantDoc."""
    t0 = time.time()
    sup, qry, classes, prompts = load_plantdoc(PD_OFFICIAL_ROOT, k_shot=K_SHOT, seed=SEED)
    C = len(classes)
    healthy_idx = [i for i, c in enumerate(classes) if c in PD_HEALTHY_NAMES]

    dino_tf, bioclip_tf, dino_cfg = R.build_transforms()
    dino_aug = R.aug_pipeline(dino_cfg["mean"], dino_cfg["std"])
    bio_aug = R.aug_pipeline(*R.norm_stats(bioclip_tf))

    s_dino, s_bio, s_y = [], [], []
    for i, (p, y) in enumerate(sup):
        img = Image.open(p).convert("RGB")
        dv = [np.asarray(dino_tf(img), dtype=np.float32)]
        bv = [np.asarray(bioclip_tf(img), dtype=np.float32)]
        torch.manual_seed(SEED + 10_000 + i)
        for _ in range(N_VIEWS - 1):
            dv.append(np.asarray(dino_aug(img), dtype=np.float32))
            bv.append(np.asarray(bio_aug(img), dtype=np.float32))
        s_dino.extend(dv)
        s_bio.extend(bv)
        s_y.extend([y] * N_VIEWS)
    s_dino, s_bio, s_y = np.stack(s_dino), np.stack(s_bio), np.array(s_y)

    q_dino = np.stack([np.asarray(dino_tf(Image.open(p).convert("RGB")), np.float32) for p, _ in qry])
    q_bio = np.stack([np.asarray(bioclip_tf(Image.open(p).convert("RGB")), np.float32) for p, _ in qry])
    q_y = np.array([y for _, y in qry])

    bioclip_model: Any
    bioclip_model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    text_protos = []
    with torch.no_grad():
        for c in classes:
            f = F.normalize(cast(Any, bioclip_model).encode_text(tokenizer(prompts[c])), dim=-1)
            text_protos.append(F.normalize(f.mean(dim=0), dim=-1))
    text_protos = torch.stack(text_protos)

    t1, t2 = R.build_sessions("int8")

    def feats(dx, bx):
        do, bo = [], []
        for i in range(0, len(dx), 64):
            _, _, f = R.run_onnx_tier1(t1, dx[i:i + 64])
            do.append(f)
            _, fb = R.run_onnx_companion(t2, bx[i:i + 64], f)
            bo.append(fb)
        return np.concatenate(do), np.concatenate(bo)

    sd, sb = feats(s_dino, s_bio)
    qd, qb = feats(q_dino, q_bio)
    sj = np.concatenate([sb, sd], axis=-1)
    qj = np.concatenate([qb, qd], axis=-1)

    # Hierarchical MoE on INT8/8-view
    cfg = EdgeConfig(seed=SEED, k_shot=K_SHOT)
    hier_res = evaluate_hierarchical_moe(sj, s_y, qj, q_y.tolist(), classes, cfg, device=torch.device("cpu"))

    # Also record standard INT8 27-way flat methods on the exact same features
    dp = compute_class_prototypes(torch.tensor(sd), torch.tensor(s_y), C)
    bp = F.normalize((1.0 - W_TEXT) * compute_class_prototypes(torch.tensor(sb), torch.tensor(s_y), C) + W_TEXT * text_protos, dim=-1)
    dl = SCALE * (torch.tensor(qd) @ dp.t())
    bl = SCALE * (torch.tensor(qb) @ bp.t())
    blend_pred = (W_BASE * bl + (1.0 - W_BASE) * dl).argmax(-1).numpy()

    sp = fit_split_mahalanobis(
        sb, sd, s_y, qb, qd, text_protos, C,
        support_weight=1, max_anchors=2, conf_threshold=None,
        s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT, scale=SCALE, w_lda=W_LDA,
    )
    ind_pred = apply_healthy_cost(sp["split_ind_prob"], healthy_idx, BETA_H).argmax(-1)
    tr_pred = apply_healthy_cost(sp["split_tr_prob"], healthy_idx, BETA_H).argmax(-1)
    casc_pred = cascade_route(sp["t1_prob_raw"], sp["split_tr_prob"], healthy_idx, C,
                              beta_h=BETA_H, tau_conf=TAU, nohf=True)["casc_prob"].argmax(-1)

    return {
        "precision": "int8_onnx",
        "n_views": N_VIEWS,
        "seed": SEED,
        "n_queries": int(len(q_y)),
        "flat_27way": {
            "static_blend_acc": float(accuracy_score(q_y, blend_pred) * 100.0),
            "split_ind_b070_acc": float(accuracy_score(q_y, ind_pred) * 100.0),
            "split_tr_b070_acc": float(accuracy_score(q_y, tr_pred) * 100.0),
            "casc_b070_t090_nohf_acc": float(accuracy_score(q_y, casc_pred) * 100.0),
        },
        "hierarchical_moe": hier_res,
        "runtime_seconds": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    print("[1/3] Running Official PlantDoc 27-way 30-seed stress test + equal-coverage...", flush=True)
    pd_30 = run_30seed_27way()
    s_all = pd_30["summary_official_all"]
    print(f"    Static Blend:    {s_all['static_blend']['acc']['mean']:.2f} +/- {s_all['static_blend']['acc']['std']:.2f} "
          f"(F1 {s_all['static_blend']['f1']['mean']:.2f}, FNR {s_all['static_blend']['fnr']['mean']:.2f}%, ECE {s_all['static_blend']['ece']['mean']:.2f}%)", flush=True)
    print(f"    Split Ind b0.70: {s_all['split_ind_b070']['acc']['mean']:.2f} +/- {s_all['split_ind_b070']['acc']['std']:.2f} "
          f"(FNR {s_all['split_ind_b070']['fnr']['mean']:.2f}%)", flush=True)
    print(f"    Split Tr b0.70:  {s_all['split_tr_b070']['acc']['mean']:.2f} +/- {s_all['split_tr_b070']['acc']['std']:.2f} "
          f"(F1 {s_all['split_tr_b070']['f1']['mean']:.2f}, FNR {s_all['split_tr_b070']['fnr']['mean']:.2f}%)", flush=True)
    print(f"    Casc b0.70 nohf: {s_all['casc_b070_t090_nohf']['acc']['mean']:.2f} +/- {s_all['casc_b070_t090_nohf']['acc']['std']:.2f} "
          f"(FNR {s_all['casc_b070_t090_nohf']['fnr']['mean']:.2f}%)", flush=True)
    print(f"    Paired SplitTr vs Blend: diff={pd_30['paired']['split_tr_vs_static_blend_acc']['mean_diff_pp']:+.2f} pp "
          f"p={pd_30['paired']['split_tr_vs_static_blend_acc']['paired_p']:.3e}", flush=True)

    print("[2/3] Running PlantVillage equal-coverage comparison...", flush=True)
    pv_eq = run_pv_equal_coverage()
    print(f"    PV gate cov={pv_eq['gate_coverage_pct']:.2f}% | T1 gate={pv_eq['tier1_gate_acc']:.2f}% | "
          f"Blend@same_cov={pv_eq['static_blend_at_gate_cov_shannon']['acc']:.2f}%", flush=True)

    print("[3/3] Verifying Hierarchical MoE / Crop-Guided on INT8 ONNX + 8-view Official PD...", flush=True)
    int8_hier = run_int8_8view_cropguided()
    print(f"    INT8 router top1={int8_hier['hierarchical_moe']['router_accuracy']['top1']:.2f}% | "
          f"crop_guided={int8_hier['hierarchical_moe']['crop_guided']['accuracy']:.2f}% | "
          f"hard_router={int8_hier['hierarchical_moe']['hard_router_top1']['accuracy']:.2f}%", flush=True)

    payload = {
        "date": "2026-12-06",
        "plantdoc_27way_30seed": pd_30,
        "plantvillage_equal_coverage": pv_eq,
        "plantdoc_int8_8view_hierarchical_moe": int8_hier,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
