# -*- coding: utf-8 -*-
"""Compute all method-consistent 8-view analyses from the saved extraction artifacts.

Loads:
  results/augmented_full_2026-12-02/query.pt
  results/augmented_full_2026-12-02/episodes/epXX.pt

Produces:
  results/augmented_full_2026-12-02/analysis_8view.json
  results/augmented_full_2026-12-02/analysis_8view.md (human-readable)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, cast

cast(Any, sys.stdout).reconfigure(encoding="utf-8")

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as sstats
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core_math import refine_transductive  # noqa: E402

BASE = Path(__file__).resolve().parent / "results" / "augmented_full_2026-12-02"
EP_DIR = BASE / "episodes"
OUT_JSON = BASE / "analysis_8view.json"
OUT_MD = BASE / "analysis_8view.md"

N_CLASSES = 11
W_LDA = 0.75
TAU = 0.35
T1_MS = 59.78
T2_MS = 164.52

PRED_KEYS = {
    "tier1": "pred1",
    "dino_only": "pred1",
    "bio_only": "pred_bio",
    "text_only": "pred_text",
    "static_blend": "pred_blend",
    "fisher896_ind": "pred_ind896",
    "fisher896_tr": "pred_tr896",
    "fisher512_ind": "pred_ind512",
    "fisher512_tr": "pred_tr512",
    "fisher384_ind": "pred_ind384",
    "fisher384_tr": "pred_tr384",
    "cascaded_ind": "pred_casc_ind",
    "cascaded_tr": "pred_casc_tr",
}


def summarize(values):
    a = np.asarray(values, dtype=float)
    s = a.std(ddof=1) if len(a) > 1 else 0.0
    return {"mean": float(a.mean()), "std": float(s),
            "ci95": [float(a.mean() - 1.96 * s / np.sqrt(len(a))),
                     float(a.mean() + 1.96 * s / np.sqrt(len(a)))],
            "min": float(a.min()), "max": float(a.max()), "n": int(len(a))}


def acc(pred, y):
    return float(accuracy_score(y, pred) * 100.0)


def f1(pred, y):
    return float(f1_score(y, pred, average="macro", zero_division=0) * 100.0)


def fnr(pred, y, healthy_idx):
    dis = ~np.isin(y, list(healthy_idx))
    if not dis.any():
        return 0.0
    return float(np.isin(pred[dis], list(healthy_idx)).mean() * 100.0)


def brier(probs, y, n_classes=N_CLASSES):
    onehot = np.eye(n_classes, dtype=np.float64)[y]
    return float(np.mean(np.sum((probs.astype(np.float64) - onehot) ** 2, axis=-1)))


def ece_mce(conf, correct, n_bins=10):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    edges = np.linspace(0, 1, n_bins + 1)
    bins, ece, mce = [], 0.0, 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        if n == 0:
            bins.append({"lower": float(lo), "upper": float(hi), "count": 0,
                         "accuracy": None, "confidence": None, "gap": None})
            continue
        a = float(correct[mask].mean())
        c = float(conf[mask].mean())
        gap = abs(a - c)
        ece += gap * n / len(conf)
        mce = max(mce, gap)
        bins.append({"lower": float(lo), "upper": float(hi), "count": n,
                     "accuracy": a, "confidence": c, "gap": gap})
    return {"ece_pct": 100 * ece, "mce_pct": 100 * mce, "bins": bins}


def risk_coverage(scores, correct):
    order = np.argsort(-np.asarray(scores))
    cs = np.asarray(correct)[order]
    k = np.arange(1, len(cs) + 1)
    risks = 1.0 - np.cumsum(cs) / k
    cov = k / len(cs)
    return {"coverage": cov.tolist(), "risk": risks.tolist(),
            "aurc_pct": float(100 * risks.mean()),
            "final_acc_pct": float(100 * cs.mean())}


def fit_temp_power(probs, y, cal_mask):
    p = torch.as_tensor(probs[cal_mask], dtype=torch.float32)
    yt = torch.as_tensor(y[cal_mask], dtype=torch.long)

    def nll(T):
        q = F.softmax(torch.log(p + 1e-12) / T, dim=-1)
        return F.nll_loss(torch.log(q + 1e-12), yt).item()

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    T = float(res.x)
    full = F.softmax(torch.log(torch.as_tensor(probs, dtype=torch.float32) + 1e-12) / T, dim=-1).numpy()
    return T, full


def mcnemar(correct_a, correct_b):
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n11 = int(np.sum(a & b)); n00 = int(np.sum((~a) & (~b)))
    n10 = int(np.sum(a & (~b))); n01 = int(np.sum((~a) & b))
    disc = n01 + n10
    chi2 = float(((n01 - n10) ** 2) / disc) if disc else 0.0
    chi2e = float(((abs(n01 - n10) - 1.0) ** 2) / disc) if disc else 0.0
    return {"n_queries": int(len(a)), "both_correct": n11, "both_wrong": n00,
            "a_right_b_wrong": n10, "a_wrong_b_right": n01, "discordant": disc,
            "chi2_uncorrected": chi2, "p_chi2_uncorrected": float(sstats.chi2.sf(chi2, 1)),
            "chi2_edwards": chi2e, "p_chi2_edwards": float(sstats.chi2.sf(chi2e, 1)),
            "p_exact_binomial": float(sstats.binomtest(min(n01, n10), disc, 0.5).pvalue) if disc else 1.0}


def paired_stats(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    t, p_t = sstats.ttest_rel(a, b)
    try:
        w, p_w = sstats.wilcoxon(a, b)
    except ValueError:
        w, p_w = float("nan"), float("nan")
    wins = int((diff > 0).sum()); losses = int((diff < 0).sum()); ties = int((diff == 0).sum())
    p_sign = float(sstats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) else 1.0
    sd = diff.std(ddof=1)
    return {"mean_diff_pp": float(diff.mean()), "paired_t": float(t), "p_t": float(p_t),
            "wilcoxon_W": float(w), "p_wilcoxon": float(p_w),
            "wins": wins, "losses": losses, "ties": ties, "p_sign": p_sign,
            "cohens_dz": float(diff.mean() / sd) if sd > 0 else float("inf"),
            "ci95_diff": [float(diff.mean() - 1.96 * sd / np.sqrt(len(diff))),
                          float(diff.mean() + 1.96 * sd / np.sqrt(len(diff)))]}


def main():
    query = torch.load(BASE / "query.pt", map_location="cpu", weights_only=False)
    classes = query["classes"]
    q_bio = torch.as_tensor(query["bio"], dtype=torch.float32)
    q_dino = torch.as_tensor(query["dino"], dtype=torch.float32)
    healthy_idx = query["healthy_idx"]

    ep_paths = sorted(EP_DIR.glob("ep*.pt"))
    eps = [torch.load(p, map_location="cpu", weights_only=False) for p in ep_paths]
    print(f"[*] loaded {len(eps)} episodes", flush=True)

    # ------------------------------------------------------------------
    # 1. Per-episode summary across components
    # ------------------------------------------------------------------
    components = ["tier1", "dino_only", "bio_only", "text_only", "static_blend",
                  "fisher896_ind", "fisher896_tr", "fisher512_ind", "fisher512_tr",
                  "fisher384_ind", "fisher384_tr", "cascaded_ind", "cascaded_tr"]
    summary: Dict[str, Any] = {}
    for comp in components:
        summary[comp] = {
            "acc": summarize([acc(e[PRED_KEYS[comp]], e["query_y"]) for e in eps]),
            "f1": summarize([f1(e[PRED_KEYS[comp]], e["query_y"]) for e in eps]),
        }
    for comp in ["fisher896_tr", "cascaded_tr"]:
        summary[comp]["fnr"] = summarize([fnr(e[PRED_KEYS[comp]], e["query_y"], healthy_idx) for e in eps])
    summary["fast_exit"] = summarize([float(e["fast_exit"]) for e in eps])

    # ------------------------------------------------------------------
    # 2. Paired significance (inductive vs transductive, 896-D)
    # ------------------------------------------------------------------
    ind_acc = [acc(e["pred_ind896"], e["query_y"]) for e in eps]
    tr_acc = [acc(e["pred_tr896"], e["query_y"]) for e in eps]
    casc_acc = [acc(e["pred_casc_tr"], e["query_y"]) for e in eps]
    significance = {
        "inductive_vs_transductive": paired_stats(tr_acc, ind_acc),
        "cascade_vs_monolithic": paired_stats(casc_acc, tr_acc),
        "mcnemar_canonical_ind_vs_tr": mcnemar(
            eps[0]["pred_ind896"] == eps[0]["query_y"],
            eps[0]["pred_tr896"] == eps[0]["query_y"]),
        "mcnemar_canonical_cascade_vs_monolithic": mcnemar(
            eps[0]["pred_casc_tr"] == eps[0]["query_y"],
            eps[0]["pred_tr896"] == eps[0]["query_y"]),
    }

    # ------------------------------------------------------------------
    # 3. Component ablation: canonical episode and 30-episode mean
    # ------------------------------------------------------------------
    e0 = eps[0]
    ablation_canonical = {}
    for comp in components:
        ablation_canonical[comp] = {
            "acc": acc(e0[PRED_KEYS[comp]], e0["query_y"]),
            "f1": f1(e0[PRED_KEYS[comp]], e0["query_y"]),
        }
    ablation_30ep: Dict[str, Any] = {comp: {"acc": summary[comp]["acc"], "f1": summary[comp]["f1"]}
                     for comp in components}
    peak_comp = max(components, key=lambda c: max(acc(e[PRED_KEYS[c]], e["query_y"]) for e in eps))
    ablation_30ep["peak_episode"] = {
        "component": peak_comp,
        "acc": max(acc(e[PRED_KEYS[peak_comp]], e["query_y"]) for e in eps),
        "f1": max(f1(e[PRED_KEYS[peak_comp]], e["query_y"]) for e in eps),
    }

    # ------------------------------------------------------------------
    # 4. Feature ablation (896 / 512 / 384)
    # ------------------------------------------------------------------
    feature_ablation = {}
    for space in ("896", "512", "384"):
        feature_ablation[space] = {
            "inductive": summary[f"fisher{space}_ind"]["acc"],
            "transductive": summary[f"fisher{space}_tr"]["acc"],
        }
    feature_contrib = {
        "dinov2_added_to_fisher_transductive": paired_stats(
            [acc(e["pred_tr896"], e["query_y"]) for e in eps],
            [acc(e["pred_tr512"], e["query_y"]) for e in eps]),
        "bioclip_added_to_fisher_transductive": paired_stats(
            [acc(e["pred_tr896"], e["query_y"]) for e in eps],
            [acc(e["pred_tr384"], e["query_y"]) for e in eps]),
        "dinov2_added_to_fisher_inductive": paired_stats(
            [acc(e["pred_ind896"], e["query_y"]) for e in eps],
            [acc(e["pred_ind512"], e["query_y"]) for e in eps]),
    }

    # ------------------------------------------------------------------
    # 5. Calibration / AURC on canonical episode (8-view)
    # ------------------------------------------------------------------
    y = e0["query_y"]
    t1_prob = e0["prob1"].numpy(); t1_pred = e0["pred1"]; t1_conf = e0["conf1"].numpy()
    ind_prob = e0["prob_ind896"].numpy(); ind_pred = e0["pred_ind896"]
    tr_prob = e0["prob_tr896"].numpy(); tr_pred = e0["pred_tr896"]
    t1_correct = t1_pred == y
    ind_correct = ind_pred == y
    tr_correct = tr_pred == y

    rng = np.random.RandomState(42)
    cal_mask = np.zeros(len(y), dtype=bool)
    for c in range(N_CLASSES):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        cal_mask[idx[: len(idx) // 2]] = True
    test_mask = ~cal_mask

    T1, t1_ts_prob = fit_temp_power(t1_prob, y, cal_mask)
    tr_T05_prob = F.softmax(torch.log(torch.as_tensor(tr_prob) + 1e-12) / 0.50, dim=-1).numpy()
    gate = t1_conf >= TAU
    calibration = {
        "tier1_raw": {"ece": ece_mce(t1_prob.max(-1), t1_correct), "brier": brier(t1_prob, y),
                      "aurc_maxprob": risk_coverage(t1_prob.max(-1), t1_correct)["aurc_pct"]},
        "tier1_temp": {"T": T1,
                       "ece_full": ece_mce(t1_ts_prob.max(-1), t1_correct),
                       "ece_heldout": ece_mce(t1_ts_prob[test_mask].max(-1), t1_correct[test_mask]),
                       "brier_full": brier(t1_ts_prob, y),
                       "brier_heldout": brier(t1_ts_prob[test_mask], y[test_mask])},
        "shannon_gate": {"aurc": risk_coverage(t1_conf, t1_correct)["aurc_pct"],
                         "coverage_pct": float(gate.mean() * 100),
                         "accepted_acc_pct": float(t1_correct[gate].mean() * 100) if gate.any() else None,
                         "selective_risk_pct": float((1 - t1_correct[gate].mean()) * 100) if gate.any() else None},
        "tier2_inductive": {"ece": ece_mce(ind_prob.max(-1), ind_correct),
                            "brier": brier(ind_prob, y)},
        "tier2_transductive": {"ece": ece_mce(tr_prob.max(-1), tr_correct),
                               "brier": brier(tr_prob, y),
                               "aurc": risk_coverage(tr_prob.max(-1), tr_correct)["aurc_pct"]},
        "tier2_transductive_T050": {
            "ece_full": ece_mce(tr_T05_prob.max(-1), tr_correct),
            "ece_heldout": ece_mce(tr_T05_prob[test_mask].max(-1), tr_correct[test_mask]),
            "brier_full": brier(tr_T05_prob, y),
            "brier_heldout": brier(tr_T05_prob[test_mask], y[test_mask])},
    }

    # ------------------------------------------------------------------
    # 6. Threshold sweep and tier routing (30 episodes)
    # ------------------------------------------------------------------
    taus = [0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    sweep_rows = {}
    for tau in taus:
        rows = []
        for e in eps:
            conf = e["conf1"].numpy(); pred1 = e["pred1"]; predtr = e["pred_tr896"]
            qy = e["query_y"]
            deep = conf < tau
            fast = ~deep
            casc = pred1.copy(); casc[deep] = predtr[deep]
            rows.append({
                "fast_exit": float(fast.mean() * 100),
                "tier1_acc": acc(pred1[fast], qy[fast]) if fast.any() else None,
                "cascade_acc": acc(casc, qy),
                "cascade_fnr": fnr(casc, qy, healthy_idx),
                "latency": float(fast.mean() * T1_MS + deep.mean() * T2_MS),
            })
        sweep_rows[f"{tau:.2f}"] = {k: summarize([r[k] for r in rows if r[k] is not None])
                                   for k in rows[0] if rows[0][k] is not None}
        # tier-1 accepted accuracy rows may have None; summarize only valid
        valid_t1 = [r["tier1_acc"] for r in rows if r["tier1_acc"] is not None]
        if valid_t1:
            sweep_rows[f"{tau:.2f}"]["tier1_acc"] = summarize(valid_t1)

    # Tier routing at tau=0.35
    rows = []
    for e in eps:
        conf = e["conf1"].numpy(); pred1 = e["pred1"]; predtr = e["pred_tr896"]
        qy = e["query_y"]
        deep = conf < TAU; fast = ~deep
        casc = pred1.copy(); casc[deep] = predtr[deep]
        rows.append({
            "fast_coverage": float(fast.mean() * 100),
            "fast_acc": acc(pred1[fast], qy[fast]) if fast.any() else None,
            "fast_fnr": fnr(pred1[fast], qy[fast], healthy_idx) if fast.any() else None,
            "deep_coverage": float(deep.mean() * 100),
            "deep_acc": acc(predtr[deep], qy[deep]) if deep.any() else None,
            "deep_fnr": fnr(predtr[deep], qy[deep], healthy_idx) if deep.any() else None,
            "full_acc": acc(casc, qy),
            "full_fnr": fnr(casc, qy, healthy_idx),
            "latency": float(fast.mean() * T1_MS + deep.mean() * T2_MS),
        })
    tier_routing = {}
    for k in rows[0]:
        vals = [r[k] for r in rows if r[k] is not None]
        if vals:
            tier_routing[k] = summarize(vals)

    # ------------------------------------------------------------------
    # 7. Hyperparameter sensitivity (8-view, from saved support/query)
    # ------------------------------------------------------------------
    ep_feat = []
    for e in eps:
        sb = e["support_bio"].numpy() if isinstance(e["support_bio"], torch.Tensor) else e["support_bio"]
        sd = e["support_dino"].numpy() if isinstance(e["support_dino"], torch.Tensor) else e["support_dino"]
        qidx = e["query_idx"]
        qj = torch.cat([q_bio[qidx], q_dino[qidx]], dim=-1)
        ep_feat.append({
            "support": np.concatenate([sb, sd], axis=-1),
            "support_y": e["support_y"],
            "query": qj,
            "initial": e["pred_ind896"],
            "conf": e["prob_ind896"].max(-1).values,
            "text_prob": e["prob_text"],
            "y": e["query_y"],
        })

    def sweep_param(param, values):
        out = {}
        for v in values:
            kwargs = dict(support_weight=3, max_anchors=20, conf_threshold=0.70)
            kwargs[param] = v
            accs = []
            for f in ep_feat:
                pred, _, _ = refine_transductive(
                    support_features=f["support"], support_labels=f["support_y"],
                    query_features=f["query"], initial_preds=f["initial"],
                    confidences=f["conf"], text_prob=f["text_prob"],
                    n_classes=N_CLASSES, device="cpu", w_lda=W_LDA, **kwargs)
                accs.append(acc(pred, f["y"]))
            out[str(v)] = summarize(accs)
        return out

    hyper = {
        "support_weight": sweep_param("support_weight", [1, 2, 3, 5, 10]),
        "anchor_threshold": sweep_param("conf_threshold", [0.50, 0.60, 0.70, 0.80, 0.90]),
        "buffer_capacity": sweep_param("max_anchors", [5, 10, 20, 40, 80]),
    }

    # ------------------------------------------------------------------
    # 8. Per-class metrics and confusion matrix (canonical 8-view)
    # ------------------------------------------------------------------
    p, r, f, s = [
        np.asarray(x)
        for x in precision_recall_fscore_support(
            y, tr_pred, labels=list(range(N_CLASSES)), zero_division=0
        )
    ]
    cm = confusion_matrix(y, tr_pred, labels=list(range(N_CLASSES)))
    species = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    cross_species = float(np.mean(species[tr_pred] != species[y]) * 100)
    per_class = {
        "classes": classes,
        "precision": [float(x) for x in p], "recall": [float(x) for x in r],
        "f1": [float(x) for x in f], "support": [int(x) for x in s],
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()), "accuracy": acc(tr_pred, y),
        "cross_species_pct": cross_species,
        "confusion_matrix": cm.tolist(),
    }

    # ------------------------------------------------------------------
    # 9. Latency summary (8-view)
    # ------------------------------------------------------------------
    fast_exit = np.array([float(e["fast_exit"]) for e in eps])
    weighted = fast_exit / 100 * T1_MS + (1 - fast_exit / 100) * T2_MS
    latency = {
        "fast_exit_pct": summarize(fast_exit),
        "weighted_latency_ms": summarize(weighted),
        "fps": summarize(1000.0 / weighted),
        "cascade_acc": summary["cascaded_tr"]["acc"],
        "cascade_fnr": summary["cascaded_tr"]["fnr"],
    }

    # ------------------------------------------------------------------
    # 10. Risk-coverage and tau sensitivity (canonical 8-view)
    # ------------------------------------------------------------------
    rc = {
        "tier1_maxprob": risk_coverage(t1_prob.max(-1), t1_correct),
        "gate_score": risk_coverage(t1_conf, t1_correct),
        "refined_conf": risk_coverage(tr_prob.max(-1), tr_correct),
    }
    tau_sens = {}
    for tau in taus:
        deep = t1_conf < tau; fast = ~deep
        casc = t1_pred.copy(); casc[deep] = tr_pred[deep]
        tau_sens[f"{tau:.2f}"] = {
            "fast_exit": float(fast.mean() * 100),
            "tier1_acc": acc(t1_pred[fast], y[fast]) if fast.any() else None,
            "cascade_acc": acc(casc, y),
        }

    out = {
        "protocol": {"episodes": len(eps), "n_views": 8, "seed": 42,
                     "w_lda": W_LDA, "tau": TAU,
                     "t1_ms": T1_MS, "t2_ms": T2_MS},
        "summary": summary,
        "significance": significance,
        "ablation_canonical": ablation_canonical,
        "ablation_30ep": ablation_30ep,
        "feature_ablation": feature_ablation,
        "feature_contributions": feature_contrib,
        "calibration": calibration,
        "threshold_sweep": sweep_rows,
        "tier_routing": tier_routing,
        "hyper_sensitivity": hyper,
        "per_class": per_class,
        "latency": latency,
        "risk_coverage": {k: {"aurc_pct": v["aurc_pct"], "final_acc_pct": v["final_acc_pct"]}
                          for k, v in rc.items()},
        "risk_coverage_curves": rc,
        "tau_sensitivity": tau_sens,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Human-readable summary
    lines = []
    lines.append("# 8-view PlantVillage analysis (30 episodes)\n")
    lines.append("## Component summary (mean ± std, %)\n")
    for comp in components:
        a = summary[comp]["acc"]; f = summary[comp]["f1"]
        lines.append(f"- {comp}: acc {a['mean']:.2f} ± {a['std']:.2f}; F1 {f['mean']:.2f} ± {f['std']:.2f}")
    lines.append(f"- fast_exit: {summary['fast_exit']['mean']:.2f} ± {summary['fast_exit']['std']:.2f}")
    lines.append("\n## Significance\n")
    for k, v in significance.items():
        if "p_t" in v:
            lines.append(f"- {k}: Δ={v['mean_diff_pp']:.2f} pp, t p={v['p_t']:.3g}, "
                         f"Wilcoxon p={v['p_wilcoxon']:.3g}, sign p={v['p_sign']:.3g}, "
                         f"W/L/T={v['wins']}/{v['losses']}/{v['ties']}, dz={v['cohens_dz']:.2f}")
        else:
            lines.append(f"- {k}: discordant={v['discordant']}, p={v['p_exact_binomial']:.3g}")
    lines.append("\n## Feature ablation\n")
    for s_, v in feature_ablation.items():
        lines.append(f"- {s_}-D: ind {v['inductive']['mean']:.2f} ± {v['inductive']['std']:.2f}; "
                     f"trans {v['transductive']['mean']:.2f} ± {v['transductive']['std']:.2f}")
    lines.append("\n## Calibration (canonical)\n")
    lines.append(f"- Tier-1 raw ECE {calibration['tier1_raw']['ece']['ece_pct']:.2f}%, "
                 f"MCE {calibration['tier1_raw']['ece']['mce_pct']:.2f}%, "
                 f"Brier {calibration['tier1_raw']['brier']:.3f}, AURC {calibration['tier1_raw']['aurc_maxprob']:.2f}%")
    lines.append(f"- Tier-1 temp T={calibration['tier1_temp']['T']:.3f}, "
                 f"ECE {calibration['tier1_temp']['ece_full']['ece_pct']:.2f}%, "
                 f"Brier {calibration['tier1_temp']['brier_full']:.3f}")
    lines.append(f"- Gate: AURC {calibration['shannon_gate']['aurc']:.2f}%, "
                 f"coverage {calibration['shannon_gate']['coverage_pct']:.2f}%, "
                 f"risk {calibration['shannon_gate']['selective_risk_pct']:.2f}%")
    lines.append(f"- Tier-2 ind ECE {calibration['tier2_inductive']['ece']['ece_pct']:.2f}%, "
                 f"Brier {calibration['tier2_inductive']['brier']:.3f}")
    lines.append(f"- Tier-2 trans ECE {calibration['tier2_transductive']['ece']['ece_pct']:.2f}%, "
                 f"Brier {calibration['tier2_transductive']['brier']:.3f}, "
                 f"AURC {calibration['tier2_transductive']['aurc']:.2f}%")
    lines.append(f"- Tier-2 T=0.5 ECE {calibration['tier2_transductive_T050']['ece_full']['ece_pct']:.2f}%, "
                 f"Brier {calibration['tier2_transductive_T050']['brier_full']:.3f}")
    lines.append("\n## Tier routing (tau=0.35)\n")
    for k, v in tier_routing.items():
        lines.append(f"- {k}: {v['mean']:.2f} ± {v['std']:.2f}")
    lines.append("\n## Latency\n")
    lines.append(f"- fast-exit {latency['fast_exit_pct']['mean']:.2f} ± {latency['fast_exit_pct']['std']:.2f}%")
    lines.append(f"- weighted {latency['weighted_latency_ms']['mean']:.2f} ± {latency['weighted_latency_ms']['std']:.2f} ms")
    lines.append(f"- FPS {latency['fps']['mean']:.2f} ± {latency['fps']['std']:.2f}")
    lines.append("\n## Per-class (canonical)\n")
    lines.append(f"- accuracy {per_class['accuracy']:.2f}%, macro F1 {per_class['macro_f1']*100:.2f}%, "
                 f"cross-species {per_class['cross_species_pct']:.3f}%")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\n[OK] {OUT_JSON}\n[OK] {OUT_MD}")


if __name__ == "__main__":
    main()
