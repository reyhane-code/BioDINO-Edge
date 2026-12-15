# -*- coding: utf-8 -*-
"""
Routing Reliability & Calibration Validation Suite (reviewer response experiments).
================================================================================
Addresses reviewer concerns on the uncertainty-based two-tier routing mechanism:
  A. Tier-separated accuracy: Tier-1 fast-exit accepted vs. Tier-2 escalated
     queries, on the canonical single run AND over the 30 benchmark episodes.
  B. Reliability audit: per-bin counts / accuracy / confidence / gap, ECE & MCE
     (equal-width and equal-mass bins) for Tier-1 gate probabilities and Tier-2
     consensus probabilities, before vs. after temperature scaling.
  C. Temperature scaling provenance: scalar T fitted by NLL on an INDEPENDENT
     stratified 50% calibration split, evaluated on the held-out 50%; compared
     against the paper's hardcoded power-scaling T=0.50 and an oracle fit.
  D. Risk-Coverage: selective-risk curves (AURC) for Tier-1 max-prob, the
     Shannon gate score C(x), and Tier-2 refined confidence; gate operating point.
  E. Routing threshold: tau sensitivity sweep + independent tuning on episodes
     0-14 with evaluation on episodes 15-29 (tests the "calibrated on a
     validation split" claim).

Protocol: single run replicates Phase-0 (8-view augmented support, N=440,
closed-form Ledoit-Wolf Fisher); episodes replicate benchmark_engine exactly
(seed 42 + ep*17, raw 5-shot support, cached embeddings).
Outputs: routing_validation_results.json + fig_reliability / fig_risk_coverage /
fig_tau_sensitivity (PDF+PNG) in this directory.
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in [str(_PROJECT_ROOT), str(_PROJECT_ROOT / "pipeline")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline.core_math import (  # noqa: E402
    S_CAL_DEFAULT, S_SPLIT_DEFAULT, apply_healthy_cost, calculate_shannon_confidence,
    cascade_route, fit_split_mahalanobis,
)
from pipeline.data_engine import build_augmentation_pipeline, extract_norm_stats, find_healthy_indices  # noqa: E402
from pipeline.biodino_edge_pipeline import load_backbones  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = _PROJECT_ROOT / "cache_artifacts" / "pv_novel_embeddings.pt"
PV_8V_CACHE = _PROJECT_ROOT / "cache_artifacts" / "pv_30ep_8view_support.pt"
PD_OFF_CACHE = _PROJECT_ROOT / "cache_artifacts" / "pd_official_8view_embeddings.pt"
N_EPISODES, SEED, K_SHOT, N_VIEWS = 30, 42, 5, 8
SCALE, W_LDA, BETA_H, TAU = 20.0, 0.75, 0.70, 0.90
T1_MS, T2_MS = 59.78, 164.52
TAU_GRID = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]
PD_HEALTHY_NAMES = {
    "Apple_leaf", "Bell_pepper_leaf", "Blueberry_leaf", "Cherry_leaf",
    "Peach_leaf", "Raspberry_leaf", "Soyabean_leaf", "Strawberry_leaf",
    "Tomato_leaf", "grape_leaf",
}


# ---------------------------------------------------------------- helpers
def bin_stats(conf, correct, n_bins=10, adaptive=False):
    """ECE / MCE with per-bin counts. adaptive=True -> equal-mass bins."""
    conf, correct = np.asarray(conf), np.asarray(correct)
    if adaptive:
        edges = np.unique(np.quantile(conf, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = 0.0, 1.0 + 1e-9
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    bins, ece, mce, mce30 = [], 0.0, 0.0, 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        if n == 0:
            bins.append(dict(lower=float(lo), upper=float(hi), count=0,
                             accuracy=None, confidence=None, gap=None))
            continue
        acc = float(correct[mask].mean())
        cf = float(conf[mask].mean())
        gap = abs(acc - cf)
        ece += gap * n / len(conf)
        mce = max(mce, gap)
        if n >= 30:
            mce30 = max(mce30, gap)
        bins.append(dict(lower=float(lo), upper=float(hi), count=n,
                         accuracy=acc, confidence=cf, gap=gap))
    return dict(ece_pct=100 * ece, mce_pct=100 * mce, mce_ge30_pct=100 * mce30, bins=bins)


def fit_temperature(logits, y, mask, power_probs=None, blend_text=None, w=W_LDA):
    """Scalar T minimizing NLL on the masked (calibration) subset.
    power_probs -> softmax(log(p)/T); blend_text -> w*softmax(logits/T)+(1-w)*blend_text.
    Returns (T, probs_at) where probs_at applies to the FULL set."""
    yt = torch.as_tensor(y, dtype=torch.long)

    def probs_at(T):
        if power_probs is not None:
            return F.softmax(torch.log(power_probs + 1e-12) / T, dim=-1)
        p = F.softmax(logits / T, dim=-1)
        if blend_text is not None:
            p = w * p + (1.0 - w) * blend_text
        return p

    def nll(T):
        p = probs_at(T)[mask]
        return F.nll_loss(torch.log(p + 1e-12), yt[mask]).item()

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x), probs_at


def ts_logits(logits, T):
    return F.softmax(logits / T, dim=-1)


def risk_coverage(scores, correct):
    """Selective risk vs coverage (rank by score, descending). AURC = mean risk."""
    order = np.argsort(-np.asarray(scores))
    cs = np.asarray(correct)[order]
    k = np.arange(1, len(cs) + 1)
    risks = 1.0 - np.cumsum(cs) / k
    cov = k / len(cs)
    return dict(coverage=cov.tolist(), risk=risks.tolist(),
                aurc_pct=float(100 * risks.mean()),
                final_acc_pct=float(100 * cs.mean()))


def multiclass_brier(probs, y, n_classes):
    p = np.asarray(probs, dtype=np.float64)
    onehot = np.eye(n_classes, dtype=np.float64)[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=-1)))


def calc_fnr(pred, y, healthy):
    diseased = ~np.isin(y, healthy)
    return float(100.0 * np.isin(pred, healthy)[diseased].sum() / diseased.sum()) if diseased.any() else 0.0


def tier_report(t1_prob_raw, t2_prob_raw, y, healthy, n_classes, tau, beta_h=BETA_H, nohf=True):
    """Tier-separated metrics at routing threshold tau under Mahal_cal + beta_h + nohf."""
    rt = cascade_route(t1_prob_raw, t2_prob_raw, healthy, n_classes,
                       beta_h=beta_h, tau_conf=tau, nohf=nohf)
    acc_mask = rt["fast_mask"]
    esc_mask = ~acc_mask
    t1_pred = rt["t1_adj"].argmax(axis=-1)
    t2_pred = rt["t2_adj"].argmax(axis=-1)
    casc_pred = rt["casc_prob"].argmax(axis=-1)
    diseased = ~np.isin(y, healthy)
    out = dict(
        tau=float(tau),
        fast_exit_pct=float(100 * acc_mask.mean()),
        conf_pass_pct=float(100 * rt["conf_pass_mask"].mean()),
        nohf_blocked_pct=float(100 * rt["nohf_blocked_mask"].mean()),
        n_accepted=int(acc_mask.sum()),
        n_escalated=int(esc_mask.sum()),
        tier1_acc_pct=float(100 * (t1_pred[acc_mask] == y[acc_mask]).mean()) if acc_mask.any() else None,
        tier2_acc_pct=float(100 * (t2_pred[esc_mask] == y[esc_mask]).mean()) if esc_mask.any() else None,
        cascaded_acc_pct=float(100 * (casc_pred == y).mean()),
        cascaded_f1_pct=float(100 * f1_score(y, casc_pred, average="macro", zero_division=0)),
        cascaded_fnr_pct=calc_fnr(casc_pred, y, healthy),
    )
    dm = acc_mask & diseased
    out["tier1_fnr_pct"] = float(100 * np.isin(t1_pred[dm], healthy).mean()) if dm.any() else 0.0
    em = esc_mask & diseased
    out["tier2_fnr_pct"] = float(100 * np.isin(t2_pred[em], healthy).mean()) if em.any() else 0.0
    f = acc_mask.mean()
    out["blended_latency_ms"] = float(f * T1_MS + (1 - f) * T2_MS)
    return out, rt


def summarize(reps, keys):
    out = {}
    for k in keys:
        vals = [r[k] for r in reps if r[k] is not None]
        out[k] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)))
    return out


def eval_pd_official_calibration():
    if not PD_OFF_CACHE.exists():
        return None
    from sklearn.metrics import accuracy_score
    pd_cache = torch.load(PD_OFF_CACHE, map_location="cpu", weights_only=False)
    classes = pd_cache["classes"]; C = len(classes)
    tr_y, tr_b8, tr_d8 = pd_cache["train_labels"].numpy(), pd_cache["train_bio_8view"], pd_cache["train_dino_8view"]
    te_y, te_b, te_d, tp = pd_cache["test_labels"].numpy(), pd_cache["test_bio"], pd_cache["test_dino"], pd_cache["text_protos"]
    tr_idx_c = [np.where(tr_y == c)[0].tolist() for c in range(C)]
    te_idx_c = [np.where(te_y == c)[0].tolist() for c in range(C)]

    rng = random.Random(SEED)
    probs_ind, probs_tr, probs_casc, ys_all = [], [], [], []
    eces = {k: [] for k in ("t1_cal", "split_ind_b070", "split_tr_b070", "casc_b070_t090_nohf")}
    briers = {k: [] for k in eces}
    for _ in range(50):
        samp = rng.sample(range(C), 5); cmap = {o: l for l, o in enumerate(samp)}
        sub_c = [classes[o] for o in samp]
        sub_h = [i for i, c in enumerate(sub_c) if c in PD_HEALTHY_NAMES]
        qi = np.concatenate([te_idx_c[o] for o in samp])
        qy = np.array([cmap[v] for v in te_y[qi]], dtype=np.int64)
        si_e, sy_e = [], []
        for o in samp:
            sh = tr_idx_c[o].copy(); rng.shuffle(sh)
            si_e.extend(sh[:K_SHOT]); sy_e.extend([cmap[o]] * K_SHOT)
        si_np = np.array(si_e)
        sb = tr_b8[si_np].reshape(-1, 512); sd = tr_d8[si_np].reshape(-1, 384)
        sy = np.repeat(np.array(sy_e, dtype=np.int64), N_VIEWS)
        sp = fit_split_mahalanobis(sb, sd, sy, te_b[qi], te_d[qi], tp[samp], 5,
                                   support_weight=1, max_anchors=2, conf_threshold=None)
        p_t1 = apply_healthy_cost(sp["t1_prob_raw"], sub_h, BETA_H)
        p_ind = apply_healthy_cost(sp["split_ind_prob"], sub_h, BETA_H)
        p_tr = apply_healthy_cost(sp["split_tr_prob"], sub_h, BETA_H)
        p_ca = cascade_route(sp["t1_prob_raw"], sp["split_tr_prob"], sub_h, 5, BETA_H, TAU, True)["casc_prob"]
        for key, pb in (("t1_cal", p_t1), ("split_ind_b070", p_ind), ("split_tr_b070", p_tr), ("casc_b070_t090_nohf", p_ca)):
            corr = (pb.argmax(-1) == qy).astype(float)
            eces[key].append(bin_stats(pb.max(-1), corr)["ece_pct"])
            briers[key].append(multiclass_brier(pb, qy, 5))
    return {
        k: dict(ece_mean=float(np.mean(eces[k])), ece_std=float(np.std(eces[k])),
                brier_mean=float(np.mean(briers[k])), brier_std=float(np.std(briers[k])))
        for k in eces
    }


def load_8view_episodes():
    """Load 30 PlantVillage 8-view episodes from pv_30ep_8view_support.pt (or build if missing)."""
    data = torch.load(CACHE, map_location="cpu", weights_only=False)
    bio, dino = data["bio_feats"], data["dino_feats"]
    labels = data["labels"].numpy()
    paths = data["paths"]
    class_names = data["novel_classes"]
    text_protos = data["bio_text_protos"]
    n_classes = len(class_names)
    healthy = find_healthy_indices(class_names)

    if PV_8V_CACHE.exists():
        ep_cache = torch.load(PV_8V_CACHE, map_location="cpu", weights_only=False)["episodes"]
        print(f"  [cache] loaded {PV_8V_CACHE.name} ({len(ep_cache)} episodes)", flush=True)
    else:
        class_indices = [np.where(labels == c)[0].tolist() for c in range(n_classes)]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = load_backbones(device)
        aug_bio = build_augmentation_pipeline(*extract_norm_stats(models.bioclip_transforms))
        aug_dino = build_augmentation_pipeline(models.dino_config["mean"], models.dino_config["std"])
        ep_cache = []
        for ep in range(N_EPISODES):
            rng = random.Random(SEED + ep * 17)
            sup_idx, qry_idx = [], []
            for c in range(n_classes):
                sh = class_indices[c].copy(); rng.shuffle(sh)
                sup_idx.extend(sh[:K_SHOT]); qry_idx.extend(sh[K_SHOT:])
            b_all, d_all = [], []
            for i, p in enumerate([paths[k] for k in sup_idx]):
                torch.manual_seed(SEED + 10_000 + i)
                img = Image.open(p).convert("RGB")
                b_all.extend([models.bioclip_transforms(img)] + [aug_bio(img) for _ in range(N_VIEWS - 1)])
                d_all.extend([models.dino_transforms(img)] + [aug_dino(img) for _ in range(N_VIEWS - 1)])
            bo, do = [], []
            with torch.no_grad():
                for i in range(0, len(b_all), 64):
                    bo.append(F.normalize(models.bioclip_model.encode_image(torch.stack(b_all[i:i + 64]).to(device)), dim=-1).cpu())
                    do.append(F.normalize(models.dino_model(torch.stack(d_all[i:i + 64]).to(device)), dim=-1).cpu())
            ep_cache.append(dict(
                sup_idx=np.array(sup_idx, dtype=np.int64),
                qry_idx=np.array(qry_idx, dtype=np.int64),
                s_bio=torch.cat(bo), s_dino=torch.cat(do),
                s_y=np.repeat(labels[sup_idx], N_VIEWS),
            ))
        PV_8V_CACHE.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"episodes": ep_cache}, PV_8V_CACHE)
    return data, ep_cache, class_names, healthy


# ---------------------------------------------------------------- main
def main():
    from PIL import Image  # noqa: F401
    t0 = time.time()
    data, ep_cache, class_names, healthy = load_8view_episodes()
    bio, dino = data["bio_feats"], data["dino_feats"]
    labels = data["labels"].numpy()
    text_protos = data["bio_text_protos"]
    n_classes = len(class_names)

    # ================= Part A: canonical single run (ep=0, 8-view) ==========
    ep0 = ep_cache[0]
    qi0 = ep0["qry_idx"]
    q_y = labels[qi0]
    sp0 = fit_split_mahalanobis(
        ep0["s_bio"], ep0["s_dino"], ep0["s_y"], bio[qi0], dino[qi0],
        text_protos, n_classes, support_weight=3, max_anchors=20, conf_threshold=0.70,
        s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT, scale=SCALE, w_lda=W_LDA,
    )
    t1_raw_logits_unscaled = sp0["ld_ind_raw"]
    t1_raw_prob_unscaled = F.softmax(torch.from_numpy(t1_raw_logits_unscaled).float(), dim=-1)
    t1_cal_prob = torch.from_numpy(sp0["t1_prob_raw"]).float()
    t1_adj_prob = torch.from_numpy(apply_healthy_cost(sp0["t1_prob_raw"], healthy, BETA_H)).float()
    ind_adj_prob = torch.from_numpy(apply_healthy_cost(sp0["split_ind_prob"], healthy, BETA_H)).float()
    tr_adj_prob = torch.from_numpy(apply_healthy_cost(sp0["split_tr_prob"], healthy, BETA_H)).float()

    rpt_ind, _ = tier_report(sp0["t1_prob_raw"], sp0["split_ind_prob"], q_y, healthy, n_classes, TAU)
    rpt_ref, rt0 = tier_report(sp0["t1_prob_raw"], sp0["split_tr_prob"], q_y, healthy, n_classes, TAU)
    casc_prob = torch.from_numpy(rt0["casc_prob"]).float()
    casc_pred = casc_prob.argmax(dim=-1).numpy()
    c_score = rt0["conf1"]
    t1_pred = t1_adj_prob.argmax(dim=-1).numpy()
    ref_pred = tr_adj_prob.argmax(dim=-1).numpy()

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt_i, yp_i in zip(q_y, casc_pred):
        cm[int(yt_i), int(yp_i)] += 1

    single = dict(
        n_queries=len(q_y),
        tier1_all_acc_pct=float(100 * (t1_pred == q_y).mean()),
        tier1_all_fnr_pct=calc_fnr(t1_pred, q_y, healthy),
        split_ind_all_acc_pct=float(100 * (ind_adj_prob.argmax(-1).numpy() == q_y).mean()),
        split_tr_all_acc_pct=float(100 * (ref_pred == q_y).mean()),
        routing_inductive=rpt_ind,
        routing_refined=rpt_ref,
        confusion_matrix_casc=cm.tolist(),
    )
    print(f"[A] ep0: T1-all {single['tier1_all_acc_pct']:.2f}% | SplitInd {single['split_ind_all_acc_pct']:.2f}% | "
          f"SplitTr {single['split_tr_all_acc_pct']:.2f}% | Casc@0.90 {rpt_ref['cascaded_acc_pct']:.2f}% "
          f"(exit {rpt_ref['fast_exit_pct']:.1f}%, nohf_blk {rpt_ref['nohf_blocked_pct']:.1f}%, FNR {rpt_ref['cascaded_fnr_pct']:.2f}%)", flush=True)

    # ================= Part B: 30-episode 8-view tier-separated routing ===
    ep_reps_ind, ep_reps_ref, ep_store = [], [], []
    for c_ep in ep_cache:
        qi = c_ep["qry_idx"]; qy = labels[qi]
        sp = fit_split_mahalanobis(
            c_ep["s_bio"], c_ep["s_dino"], c_ep["s_y"], bio[qi], dino[qi],
            text_protos, n_classes, support_weight=3, max_anchors=20, conf_threshold=0.70,
            s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT, scale=SCALE, w_lda=W_LDA,
        )
        ri, _ = tier_report(sp["t1_prob_raw"], sp["split_ind_prob"], qy, healthy, n_classes, TAU)
        rr, _ = tier_report(sp["t1_prob_raw"], sp["split_tr_prob"], qy, healthy, n_classes, TAU)
        ep_reps_ind.append(ri)
        ep_reps_ref.append(rr)
        ep_store.append(dict(t1_raw=sp["t1_prob_raw"], t2_raw=sp["split_tr_prob"], y=qy))

    keys = ["fast_exit_pct", "conf_pass_pct", "nohf_blocked_pct",
            "tier1_acc_pct", "tier2_acc_pct", "cascaded_acc_pct",
            "cascaded_f1_pct", "cascaded_fnr_pct", "tier1_fnr_pct", "tier2_fnr_pct",
            "blended_latency_ms"]
    episodes = dict(inductive=summarize(ep_reps_ind, keys),
                    refined=summarize(ep_reps_ref, keys),
                    per_episode_refined=ep_reps_ref)
    print(f"[B] 30-ep 8-view routing @tau=0.90: fast-exit {episodes['refined']['fast_exit_pct']['mean']:.2f}% "
          f"(nohf_blk {episodes['refined']['nohf_blocked_pct']['mean']:.2f}%) | "
          f"T1 acc {episodes['refined']['tier1_acc_pct']['mean']:.2f}% | "
          f"T2 acc {episodes['refined']['tier2_acc_pct']['mean']:.2f}% | "
          f"casc {episodes['refined']['cascaded_acc_pct']['mean']:.2f}% "
          f"FNR {episodes['refined']['cascaded_fnr_pct']['mean']:.2f}%", flush=True)

    # ================= Part C: calibration audit (ep=0 8-view) ============
    rng = np.random.RandomState(SEED)
    cal_mask = np.zeros(len(q_y), dtype=bool)
    for c in range(n_classes):
        idx = np.where(q_y == c)[0]; rng.shuffle(idx)
        cal_mask[idx[: len(idx) // 2]] = True
    test_mask = ~cal_mask

    def audit(prob, logits, name, power=False):
        conf = prob.max(dim=-1).values.numpy()
        pred = prob.argmax(dim=-1).numpy()
        pb_np = prob.numpy()
        correct = (pred == q_y).astype(float)
        full = bin_stats(conf, correct)
        full["brier"] = multiclass_brier(pb_np, q_y, n_classes)
        full["aurc_pct"] = risk_coverage(conf, correct)["aurc_pct"]
        full["fnr_pct"] = calc_fnr(pred, q_y, healthy)
        full_ad = bin_stats(conf, correct, adaptive=True)
        T, probs_at = fit_temperature(logits, q_y, cal_mask, power_probs=prob if power else None)
        p_ts = probs_at(T)
        conf_ts = p_ts.max(dim=-1).values.numpy()
        corr_ts = (p_ts.argmax(dim=-1).numpy() == q_y).astype(float)
        held = bin_stats(conf_ts[test_mask], corr_ts[test_mask])
        held["brier"] = multiclass_brier(p_ts.numpy()[test_mask], q_y[test_mask], n_classes)
        held_raw = bin_stats(conf[test_mask], correct[test_mask])
        held_raw["brier"] = multiclass_brier(pb_np[test_mask], q_y[test_mask], n_classes)
        T_or, _ = fit_temperature(logits, q_y, test_mask, power_probs=prob if power else None)
        print(f"[C] {name}: ECE {full['ece_pct']:.2f}% MCE {full['mce_pct']:.2f}% Brier {full['brier']:.4f} "
              f"FNR {full['fnr_pct']:.2f}% | T_fit={T:.3f} (inv={1/T:.3f}, oracle {T_or:.3f}) | "
              f"held-out ECE {held_raw['ece_pct']:.2f}->{held['ece_pct']:.2f}", flush=True)
        return dict(full_equal_width=full, full_equal_mass=full_ad,
                    T_fitted_calib=T, T_oracle_test=T_or,
                    heldout_before=held_raw, heldout_after=held,
                    ts_full_equal_width=bin_stats(conf_ts, corr_ts))

    calib = dict(
        n_calib=int(cal_mask.sum()), n_test=int(test_mask.sum()),
        tier1_raw_unscaled=audit(t1_raw_prob_unscaled, torch.from_numpy(t1_raw_logits_unscaled).float(), "Tier-1 Mahal raw (s=1.0)"),
        tier1_mahal_cal=audit(t1_cal_prob, torch.from_numpy(sp0["t1_logits"]).float(), "Tier-1 Mahal_cal (s_cal=0.0438)"),
        tier1_mahal_cal_b070=audit(t1_adj_prob, torch.log(t1_adj_prob + 1e-12), "Tier-1 Mahal_cal (b=0.70)", power=True),
        split_ind_b070=audit(ind_adj_prob, torch.log(ind_adj_prob + 1e-12), "Split-Fisher Ind (b=0.70)", power=True),
        split_tr_b070=audit(tr_adj_prob, torch.log(tr_adj_prob + 1e-12), "Split-Fisher Trans (b=0.70)", power=True),
        cascaded_b070_t090_nohf=audit(casc_prob, torch.log(casc_prob + 1e-12), "Cascaded (b=0.70, tau=0.90, nohf)", power=True),
        pd_official_5way=eval_pd_official_calibration(),
    )

    # ================= Part D: risk-coverage ================================
    rc = dict(
        tier1_maxprob=risk_coverage(t1_adj_prob.max(dim=-1).values.numpy(), (t1_pred == q_y)),
        gate_score=risk_coverage(c_score, (t1_pred == q_y)),
        refined_conf=risk_coverage(tr_adj_prob.max(dim=-1).values.numpy(), (ref_pred == q_y)),
        cascaded_conf=risk_coverage(casc_prob.max(dim=-1).values.numpy(), (casc_pred == q_y)),
    )
    gate_pt = single["routing_refined"]
    t1_acc_pct = gate_pt["tier1_acc_pct"]
    rc["gate_operating_point"] = dict(
        coverage_pct=gate_pt["fast_exit_pct"],
        risk_pct=100.0 - (float(t1_acc_pct) if t1_acc_pct is not None else 0.0),
    )

    # ================= Part E: 30-ep tau sweep + independent tuning =======
    sweep_single = [tier_report(sp0["t1_prob_raw"], sp0["split_tr_prob"], q_y, healthy, n_classes, tau)[0]
                    for tau in TAU_GRID]
    sweep_30ep, tune_rows, test_rows = [], [], []
    for tau in TAU_GRID:
        all_r = [tier_report(e["t1_raw"], e["t2_raw"], e["y"], healthy, n_classes, tau)[0] for e in ep_store]
        tr = all_r[:15]; te = all_r[15:]
        sweep_30ep.append(dict(tau=tau, **summarize(all_r, keys)))
        tune_rows.append(dict(tau=tau, **summarize(tr, ["cascaded_acc_pct", "cascaded_fnr_pct", "fast_exit_pct", "tier1_acc_pct", "blended_latency_ms"])))
        test_rows.append(dict(tau=tau, **summarize(te, ["cascaded_acc_pct", "cascaded_fnr_pct", "fast_exit_pct", "tier1_acc_pct", "blended_latency_ms"])))
        sr = sweep_30ep[-1]
        print(f"[E] tau={tau:.2f}: exit={sr['fast_exit_pct']['mean']:5.1f}% (blk={sr['nohf_blocked_pct']['mean']:4.1f}%) | "
              f"T1={sr['tier1_acc_pct']['mean']:6.2f}% | Casc={sr['cascaded_acc_pct']['mean']:6.2f}% | "
              f"FNR={sr['cascaded_fnr_pct']['mean']:4.2f}% | Lat={sr['blended_latency_ms']['mean']:5.1f}ms", flush=True)

    # Select tau satisfying FNR <= 1.0% with max fast-exit & accuracy on tune split
    feasible = [r for r in tune_rows if r["cascaded_fnr_pct"]["mean"] <= 1.0] or tune_rows
    best = max(feasible, key=lambda r: (round(r["cascaded_acc_pct"]["mean"], 2), r["fast_exit_pct"]["mean"]))
    tau_star = best["tau"]
    at_090 = next(r for r in test_rows if abs(r["tau"] - 0.90) < 1e-9)
    at_star = next(r for r in test_rows if abs(r["tau"] - tau_star) < 1e-9)
    tuning = dict(tau_grid=TAU_GRID, tune_episodes="0-14", test_episodes="15-29",
                  sweep_30ep=sweep_30ep, tune_curve=tune_rows, test_curve=test_rows,
                  tau_star=tau_star, test_at_tau_star=at_star, test_at_0p90=at_090)

    # ================= figures ==============================================
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})

    def reliability_panel(ax, stats, title, color):
        bins = [b for b in stats["bins"] if b["count"] > 0]
        centers = [(b["lower"] + b["upper"]) / 2 for b in bins]
        accs = [b["accuracy"] for b in bins]
        gaps = [b["gap"] for b in bins]
        widths = [0.8 * (b["upper"] - b["lower"]) for b in bins]
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
        ax.bar(centers, accs, width=widths, color=color, alpha=0.7, edgecolor="black", lw=0.5, label="Accuracy")
        ax.bar(centers, gaps, bottom=np.minimum(accs, [b["confidence"] for b in bins]),
               width=widths, color="#95a5a6", alpha=0.5, hatch="//", edgecolor="#7f8c8d", lw=0.4, label="Gap")
        for b, cx in zip(bins, centers):
            ax.text(cx, 0.02, f"n={b['count']}", ha="center", fontsize=6.5, rotation=90)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Empirical accuracy")
        ax.set_title(f"{title}\nECE={stats['ece_pct']:.2f}%  MCE={stats['mce_pct']:.2f}%", fontsize=9.5)
        ax.grid(True, ls=":", alpha=0.5); ax.legend(loc="upper left", fontsize=7.5)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    reliability_panel(axes[0, 0], calib["tier1_raw_unscaled"]["full_equal_width"],
                      "(a) Tier-1 Mahalanobis raw (s=1.0)", "#e74c3c")
    reliability_panel(axes[0, 1], calib["tier1_mahal_cal"]["full_equal_width"],
                      "(b) Tier-1 calibrated Mahal_cal (s_cal=0.0438)", "#2ecc71")
    reliability_panel(axes[1, 0], calib["split_tr_b070"]["full_equal_width"],
                      "(c) Tier-2 Split-Fisher Trans (b=0.70)", "#e67e22")
    reliability_panel(axes[1, 1], calib["split_tr_b070"]["ts_full_equal_width"],
                      f"(d) Tier-2 Split-Fisher TS (T={calib['split_tr_b070']['T_fitted_calib']:.2f})", "#2980b9")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(HERE / f"fig_reliability.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for k, lbl, col in [("tier1_maxprob", "Tier-1 Mahal_cal max-prob", "#e74c3c"),
                        ("gate_score", "Shannon gate score C(x)", "#2980b9"),
                        ("refined_conf", "Tier-2 Split-Fisher confidence", "#27ae60")]:
        ax.plot(np.array(rc[k]["coverage"]) * 100, np.array(rc[k]["risk"]) * 100, color=col, lw=1.6,
                label=f"{lbl} (AURC={rc[k]['aurc_pct']:.2f}%)")
    gp = rc["gate_operating_point"]
    ax.scatter([gp["coverage_pct"]], [gp["risk_pct"]], color="black", zorder=5, marker="D",
               label=f"Gate @tau=0.90 (cov={gp['coverage_pct']:.1f}%, risk={gp['risk_pct']:.2f}%)")
    ax.set_xlabel("Coverage (%)"); ax.set_ylabel("Selective risk (%)")
    ax.set_title("Risk-Coverage: calibrated Mahalanobis routing (PV 8-view)")
    ax.grid(True, ls=":", alpha=0.5); ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(HERE / f"fig_risk_coverage.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(_PROJECT_ROOT / "paper" / f"fig_risk_coverage.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(_PROJECT_ROOT / "paper" / "sections" / f"fig_risk_coverage.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(6.2, 4.4))
    taus = [r["tau"] for r in sweep_30ep]
    ax1.plot(taus, [r["fast_exit_pct"]["mean"] for r in sweep_30ep], "o-", color="#2980b9", label="Fast-exit rate")
    ax1.set_xlabel(r"Routing threshold $\tau$"); ax1.set_ylabel("Fast-exit rate (%)", color="#2980b9")
    ax2 = ax1.twinx()
    ax2.plot(taus, [r["cascaded_acc_pct"]["mean"] for r in sweep_30ep], "s-", color="#27ae60", label="Cascaded accuracy")
    ax2.plot(taus, [r["tier1_acc_pct"]["mean"] for r in sweep_30ep], "^--", color="#e74c3c", label="Tier-1 accepted accuracy")
    ax2.set_ylabel("Accuracy (%)")
    ax1.axvline(0.90, color="black", ls="--", lw=1)
    ax1.text(0.84, 5, r"$\tau=0.90$", fontsize=8, color="black")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.set_title(r"Routing threshold sensitivity (30-ep PV 8-view, b=0.70, nohf)")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(HERE / f"fig_tau_sensitivity.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(_PROJECT_ROOT / "paper" / f"fig_tau_sensitivity.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(_PROJECT_ROOT / "paper" / "sections" / f"fig_tau_sensitivity.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ================= persist ==============================================
    out = dict(
        date="2026-12-06",
        protocol=dict(seed=SEED, episodes=N_EPISODES, k_shot=K_SHOT, n_views=N_VIEWS,
                      scale=SCALE, w_lda=W_LDA, s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT,
                      beta_h=BETA_H, tau=TAU, nohf=True, cache=str(CACHE),
                      single_run_support="8-view augmented (N=440)",
                      episode_support="30-ep 8-view augmented (N=440)"),
        single_run=single,
        episodes_30=episodes,
        calibration=calib,
        risk_coverage=rc,
        tau_sensitivity=dict(single_run=sweep_single, **tuning),
        runtime_seconds=round(time.time() - t0, 1),
    )
    out_path = HERE / "uncertainty_routing_and_calibration.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[SUCCESS] saved {out_path.name} + 3 figures ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()