# -*- coding: utf-8 -*-
"""
Supplement for the selected b=0.70, tau=0.90, nohf (Tier-1 Mahal_cal + Tier-2 Split-Fisher) method:
  1. PlantVillage 1-view controlled baselines (11-class 30 ep; 5-way K in {5, 10, 15} 50 ep)
  2. PlantVillage 8-view canonical episode (ep=0) detailed metrics (ablation, McNemar, ECE/MCE/Brier/AURC, per-class)
  3. PlantDoc 5-way Fresh (50 ep) matched beta_h=0.70 control (Healthy Recall, Acc, F1, FNR vs Static Blend b=0.70)
  4. core_math Mahalanobis numerical audit

Output: experiments/paper_rerun/results/mahal_split_b070_supplement_2026-12-05.json
"""

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, cast

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats as sstats
from scipy.optimize import minimize_scalar
from sklearn.covariance import ledoit_wolf_shrinkage as sk_lw_shrinkage
from sklearn.metrics import classification_report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(HERE), str(ROOT), str(ROOT / "pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline.biodino_edge_pipeline import load_backbones  # noqa: E402
from pipeline.core_math import (  # noqa: E402
    calculate_shannon_confidence,
    compute_class_prototypes,
    compute_fisher_ensemble_probs,
    fit_fisher_lda,
    fit_mahalanobis,
    ledoit_wolf_shrinkage,
    refine_transductive,
    score_mahalanobis,
)
from pipeline.data_engine import build_augmentation_pipeline, extract_norm_stats  # noqa: E402
from run_cascade_b070_matched import S_CAL, S_SPLIT, T1_MS, T2_MS, apply_beta, eval_episode  # noqa: E402
from run_plantdoc_27way_30seed_and_cropguided import (  # noqa: E402
    K_SHOT,
    N_VIEWS,
    PD_CACHE,
    PD_HEALTHY_NAMES,
    PV_CACHE,
    SCALE,
    SEED,
    W_BASE,
    W_LDA,
    W_TEXT,
    eval_metrics,
    species_of,
)
from run_plantdoc_5way_50ep_comparison import summarize_episodes  # noqa: E402

OUT_PATH = HERE / "results" / "mahal_split_b070_supplement_2026-12-06.json"
PV_8V_CACHE = ROOT / "cache_artifacts" / "pv_30ep_8view_support.pt"


def healthy_recall(pred: np.ndarray, y: np.ndarray, h_idx: List[int]):
    m = np.isin(y, h_idx)
    return float(100.0 * np.mean(np.isin(pred[m], h_idx))) if m.any() else None


def run_split_b070_single(
    sb: torch.Tensor, sd: torch.Tensor, sy: torch.Tensor,
    qb: torch.Tensor, qd: torch.Tensor, qy: np.ndarray,
    tp: torch.Tensor, n_classes: int, h_idx: List[int], sp_arr: np.ndarray,
    w_sup: int, max_anc: int, conf_th, beta_h: float = 0.70, tau_v: float = 0.90,
) -> Dict:
    sy_np = sy.numpy()
    sb_np, sd_np = sb.numpy(), sd.numpy()
    qb_np, qd_np = qb.numpy(), qd.numpy()
    priors = np.full(n_classes, 1.0 / float(n_classes), dtype=np.float64)
    h_set = set(h_idx)

    # Static blend
    dp = compute_class_prototypes(sd, sy, n_classes)
    bp = F.normalize((1.0 - W_TEXT) * compute_class_prototypes(sb, sy, n_classes) + W_TEXT * tp, dim=-1)
    dl = SCALE * (qd @ dp.t())
    bl = SCALE * (qb @ bp.t())
    sb_p = F.softmax(W_BASE * bl + (1.0 - W_BASE) * dl, dim=-1).numpy()
    sb_b070_p = apply_beta(sb_p, h_idx, beta_h)
    txt_p_np = F.softmax(SCALE * (qb @ tp.t()), dim=-1).numpy()

    # Tier-1 Mahal_cal
    md = fit_mahalanobis(sd_np, sy_np, n_classes, covariance="full", priors=priors)
    ml_raw = score_mahalanobis(md, qd_np, logit_scale=1.0)
    t1_p = F.softmax(torch.from_numpy(ml_raw * S_CAL).float(), dim=-1).numpy()
    t1_adj = apply_beta(t1_p, h_idx, beta_h)
    t1_conf = calculate_shannon_confidence(torch.from_numpy(t1_adj).float(), n_classes).numpy()

    # Split-Fisher Ind & Trans
    mb = fit_mahalanobis(sb_np, sy_np, n_classes, covariance="full", priors=priors)
    lb_raw = score_mahalanobis(mb, qb_np, logit_scale=1.0)
    pb_ind = F.softmax(torch.from_numpy(lb_raw * S_SPLIT).float(), dim=-1).numpy()
    pd_ind = F.softmax(torch.from_numpy(ml_raw * S_SPLIT).float(), dim=-1).numpy()
    split_ind_p = W_LDA * (0.65 * pb_ind + 0.35 * pd_ind) + (1.0 - W_LDA) * txt_p_np

    init_pr = split_ind_p.argmax(-1)
    init_cf = torch.from_numpy(split_ind_p.max(-1))
    sb_l, sd_l, sy_l = [sb_np] * w_sup, [sd_np] * w_sup, [sy_np] * w_sup
    for c in range(n_classes):
        cm = (init_pr == c)
        if not np.any(cm):
            continue
        idx_c = np.where(cm)[0]
        cf_c = init_cf[idx_c]
        if conf_th is not None:
            hm = cf_c >= conf_th
            if hm.sum() == 0:
                continue
            idx_c = idx_c[hm.numpy()]
            cf_c = cf_c[hm]
        k_a = min(max_anc, len(idx_c))
        if k_a > 0:
            best = idx_c[torch.topk(cf_c, k_a).indices.numpy()]
            sb_l.append(qb_np[best])
            sd_l.append(qd_np[best])
            sy_l.append(np.full(k_a, c))
    sb_c, sd_c, sy_c = np.concatenate(sb_l), np.concatenate(sd_l), np.concatenate(sy_l)
    mb_t = fit_mahalanobis(sb_c, sy_c, n_classes, covariance="full", priors=priors)
    md_t = fit_mahalanobis(sd_c, sy_c, n_classes, covariance="full", priors=priors)
    pb_tr = F.softmax(torch.from_numpy(score_mahalanobis(mb_t, qb_np, S_SPLIT)).float(), dim=-1).numpy()
    pd_tr = F.softmax(torch.from_numpy(score_mahalanobis(md_t, qd_np, S_SPLIT)).float(), dim=-1).numpy()
    split_tr_p = W_LDA * (0.65 * pb_tr + 0.35 * pd_tr) + (1.0 - W_LDA) * txt_p_np

    split_ind_b = apply_beta(split_ind_p, h_idx, beta_h)
    split_tr_b = apply_beta(split_tr_p, h_idx, beta_h)

    fast = (t1_conf >= tau_v) & (~np.isin(t1_adj.argmax(-1), list(h_set)) if h_set else True)
    casc_p = split_tr_b.copy()
    casc_p[fast] = t1_adj[fast]

    out = {}
    for name, p in (
        ("static_blend", sb_p),
        ("static_blend_b070", sb_b070_p),
        ("tier1_mahal_cal_b070", t1_adj),
        ("split_ind_b070", split_ind_b),
        ("split_tr_b070", split_tr_b),
        ("casc_b070_t090_nohf", casc_p),
    ):
        pr = p.argmax(-1)
        m: Dict[str, Any] = eval_metrics(pr, p, qy, h_idx, sp_arr, n_classes)
        m["healthy_recall"] = healthy_recall(pr, qy, h_idx)
        m["fast_exit_pct"] = float(100.0 * fast.mean()) if name == "casc_b070_t090_nohf" else 0.0
        out[name] = m
    return {
        "metrics": out,
        "probs": {
            "t1_adj": t1_adj, "t1_conf": t1_conf, "fast": fast,
            "split_ind_b070": split_ind_b, "split_tr_b070": split_tr_b, "casc_b070_t090_nohf": casc_p,
        },
    }


def run_pv_1view_tables(pv: Dict) -> Dict:
    ab, ad, ay, cpv, tpv = pv["bio_feats"], pv["dino_feats"], pv["labels"].numpy(), pv["novel_classes"], pv["bio_text_protos"]
    C = len(cpv)
    h_idx = [i for i, c in enumerate(cpv) if "healthy" in c.lower()]
    sp_arr = np.array([c.split("___")[0].lower() for c in cpv])

    # 11-class 5-shot (30 ep)
    ep11 = []
    for ep in range(30):
        rng = random.Random(SEED + ep * 17)
        si, qi = [], []
        for c in range(C):
            ci = np.where(ay == c)[0].tolist(); rng.shuffle(ci)
            si.extend(ci[:5]); qi.extend(ci[5:])
        ep11.append(eval_episode(ab[si], ad[si], torch.tensor(ay[si], dtype=torch.long), ab[qi], ad[qi], ay[qi], tpv, C, h_idx, sp_arr, 3, 20, 0.70))

    # 5-way shot ladder K in {1, 5, 10, 15} (50 ep)
    ladder = {}
    for K in (1, 5, 10, 15):
        rng = random.Random(SEED)
        ep5 = []
        for _ in range(50):
            samp = rng.sample(range(C), 5); cmap = {o: l for l, o in enumerate(samp)}
            sub_c = [cpv[o] for o in samp]
            sub_h = [i for i, c in enumerate(sub_c) if "healthy" in c.lower()]
            sub_sp = np.array([c.split("___")[0].lower() for c in sub_c])
            si, qi, syl, qyl = [], [], [], []
            for o in samp:
                ci = np.where(ay == o)[0].tolist(); rng.shuffle(ci)
                si.extend(ci[:K]); qi.extend(ci[K:]); syl.extend([cmap[o]] * K); qyl.extend([cmap[o]] * (len(ci) - K))
            ep5.append(run_split_b070_single(
                ab[si], ad[si], torch.tensor(syl, dtype=torch.long),
                ab[qi], ad[qi], np.array(qyl, dtype=np.int64),
                tpv[samp], 5, sub_h, sub_sp, 3, 20, 0.70,
            )["metrics"])
        ladder[f"{K}shot"] = summarize_episodes(ep5)["summary"]

    return {"pv_1view_11class_30ep": summarize_episodes(ep11)["summary"], "pv_1view_5way_ladder": ladder}


def run_pv_8view_canonical_ep0(pv: Dict) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_backbones(device)
    aug_bio = build_augmentation_pipeline(*extract_norm_stats(models.bioclip_transforms))
    aug_dino = build_augmentation_pipeline(models.dino_config["mean"], models.dino_config["std"])

    cpv = pv["novel_classes"]; C = len(cpv)
    tpv = pv["bio_text_protos"]
    ab, ad, ay, paths = pv["bio_feats"], pv["dino_feats"], pv["labels"].numpy(), pv["paths"]
    h_idx = [i for i, c in enumerate(cpv) if "healthy" in c.lower()]
    sp_arr = np.array([c.split("___")[0].lower() for c in cpv])

    rng = random.Random(SEED)
    si, qi = [], []
    for c in range(C):
        ci = np.where(ay == c)[0].tolist(); rng.shuffle(ci)
        si.extend(ci[:5]); qi.extend(ci[5:])

    b_all, d_all = [], []
    for i, p in enumerate([paths[j] for j in si]):
        torch.manual_seed(SEED + 10_000 + i)
        img = Image.open(p).convert("RGB")
        b_all.extend([models.bioclip_transforms(img)] + [aug_bio(img) for _ in range(N_VIEWS - 1)])
        d_all.extend([models.dino_transforms(img)] + [aug_dino(img) for _ in range(N_VIEWS - 1)])
    with torch.no_grad():
        sb = torch.cat([F.normalize(models.bioclip_model.encode_image(torch.stack(b_all[i:i + 64]).to(device)), dim=-1).cpu() for i in range(0, len(b_all), 64)])
        sd = torch.cat([F.normalize(models.dino_model(torch.stack(d_all[i:i + 64]).to(device)), dim=-1).cpu() for i in range(0, len(d_all), 64)])
    sy = torch.tensor(np.repeat(ay[si], N_VIEWS), dtype=torch.long)
    qb, qd, qy = ab[qi], ad[qi], ay[qi]

    res = run_split_b070_single(sb, sd, sy, qb, qd, qy, tpv, C, h_idx, sp_arr, 3, 20, 0.70)
    pr_ind = res["probs"]["split_ind_b070"].argmax(-1)
    pr_tr = res["probs"]["split_tr_b070"].argmax(-1)
    pr_ca = res["probs"]["casc_b070_t090_nohf"].argmax(-1)
    fast = res["probs"]["fast"]

    # McNemar Ind vs Trans
    a, b_arr = (pr_ind == qy), (pr_tr == qy)
    n10 = int(np.sum(a & (~b_arr)))
    n01 = int(np.sum((~a) & b_arr))
    disc = n01 + n10
    chi2 = float(((n01 - n10) ** 2) / disc) if disc else 0.0
    p_mc = float(sstats.binomtest(min(n01, n10), disc, 0.5).pvalue) if disc else 1.0

    # Per-class report for split_tr_b070 & casc
    rep_tr = cast(Dict[str, Any], classification_report(qy, pr_tr, target_names=cpv, output_dict=True, zero_division=0))
    rep_ca = cast(Dict[str, Any], classification_report(qy, pr_ca, target_names=cpv, output_dict=True, zero_division=0))

    # Temperature calibration of Split-Fisher Trans (b=0.70) on 50% cal split
    rng_cal = np.random.RandomState(SEED)
    cal_mask = np.zeros(len(qy), dtype=bool)
    for c in range(C):
        ic = np.where(qy == c)[0]; rng_cal.shuffle(ic); cal_mask[ic[:len(ic) // 2]] = True
    test_mask = ~cal_mask
    p_tr_t = torch.from_numpy(res["probs"]["split_tr_b070"]).float()
    yt = torch.as_tensor(qy, dtype=torch.long)
    T_opt = float(minimize_scalar(lambda T: F.nll_loss(torch.log(F.softmax(torch.log(p_tr_t + 1e-12) / T, -1)[cal_mask] + 1e-12), yt[cal_mask]).item(), bounds=(0.05, 10.0), method="bounded").x)
    p_tr_ts = F.softmax(torch.log(p_tr_t + 1e-12) / T_opt, -1).numpy()

    return {
        "metrics": res["metrics"],
        "tier1_accepted_acc": float(100.0 * np.mean(pr_ca[fast] == qy[fast])) if fast.any() else None,
        "tier2_escalated_acc": float(100.0 * np.mean(pr_ca[~fast] == qy[~fast])) if (~fast).any() else None,
        "mcnemar_ind_vs_tr": {"n01": n01, "n10": n10, "discordant": disc, "chi2": chi2, "p_exact": p_mc},
        "temp_scaled_tr_heldout": {
            "T_opt": T_opt,
            **eval_metrics(p_tr_ts[test_mask].argmax(-1), p_tr_ts[test_mask], qy[test_mask], h_idx, sp_arr, C),
        },
        "per_class_split_tr_b070": {c: {k: rep_tr[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in cpv},
        "per_class_casc_b070_t090_nohf": {c: {k: rep_ca[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in cpv},
    }


def run_pd_matched_b070_control() -> Dict:
    from run_plantdoc_27way_30seed_and_cropguided import paired_stats
    pd_cache = torch.load(PD_CACHE, map_location="cpu", weights_only=False)
    classes = pd_cache["classes"]; C = len(classes)
    tr_y, tr_bio8, tr_dino8 = pd_cache["train_labels"].numpy(), pd_cache["train_bio_8view"], pd_cache["train_dino_8view"]
    te_y, te_bio, te_dino, tp = pd_cache["test_labels"].numpy(), pd_cache["test_bio"], pd_cache["test_dino"], pd_cache["text_protos"]
    tr_idx_c = [np.where(tr_y == c)[0].tolist() for c in range(C)]
    te_idx_c = [np.where(te_y == c)[0].tolist() for c in range(C)]

    rng_pool = random.Random(SEED)
    si_fixed = []
    for c in range(C):
        sh = tr_idx_c[c].copy(); rng_pool.shuffle(sh); si_fixed.extend(sh[:K_SHOT])
    si_fixed_np = np.array(si_fixed)

    rng_f = random.Random(SEED); rng_s = random.Random(SEED); rng_fix = random.Random(SEED)
    recs_fresh, recs_fixed = [], []
    for _ in range(50):
        samp = rng_f.sample(range(C), 5); cmap = {o: l for l, o in enumerate(samp)}
        sub_c = [classes[o] for o in samp]
        sub_h = [i for i, c in enumerate(sub_c) if c in PD_HEALTHY_NAMES]
        sub_sp = np.array([species_of(c) for c in sub_c])
        qi = np.concatenate([te_idx_c[o] for o in samp])
        qy = np.array([cmap[v] for v in te_y[qi]], dtype=np.int64)
        # Fresh support draw
        si_ep, sy_ep = [], []
        for o in samp:
            sh = tr_idx_c[o].copy(); rng_s.shuffle(sh); si_ep.extend(sh[:K_SHOT]); sy_ep.extend([cmap[o]] * K_SHOT)
        si_np = np.array(si_ep)
        sb, sd = tr_bio8[si_np].reshape(-1, 512), tr_dino8[si_np].reshape(-1, 384)
        sy = torch.repeat_interleave(torch.tensor(sy_ep, dtype=torch.long), N_VIEWS)
        recs_fresh.append(run_split_b070_single(sb, sd, sy, te_bio[qi], te_dino[qi], qy, tp[samp], 5, sub_h, sub_sp, 1, 2, None)["metrics"])
        # Fixed seed-42 pool
        _ = rng_fix.sample(range(C), 5)
        idx_f = si_fixed_np[np.isin(tr_y[si_fixed_np], samp)]
        sy_f = torch.repeat_interleave(torch.tensor([cmap[int(v)] for v in tr_y[idx_f]], dtype=torch.long), N_VIEWS)
        recs_fixed.append(run_split_b070_single(
            tr_bio8[idx_f].reshape(-1, 512), tr_dino8[idx_f].reshape(-1, 384), sy_f,
            te_bio[qi], te_dino[qi], qy, tp[samp], 5, sub_h, sub_sp, 1, 2, None,
        )["metrics"])

    def pblock(recs):
        out_p = {}
        for a, b in (("static_blend", "casc_b070_t090_nohf"), ("static_blend_b070", "casc_b070_t090_nohf"), ("split_ind_b070", "split_tr_b070")):
            out_p[f"{b}_vs_{a}"] = {
                m: paired_stats(np.array([r[a][m] for r in recs]), np.array([r[b][m] for r in recs]), f"{b} minus {a} ({m})")
                for m in ("acc", "f1", "fnr")
            }
        return out_p

    return {
        "fresh": {**summarize_episodes(recs_fresh), "paired": pblock(recs_fresh)},
        "fixed": {**summarize_episodes(recs_fixed), "paired": pblock(recs_fixed)},
    }


def main():
    t0 = time.time()
    pv = torch.load(PV_CACHE, map_location="cpu", weights_only=False)
    rng = np.random.default_rng(42)
    X = rng.standard_normal((200, 384)); y = np.repeat(np.arange(5), 40)
    means = np.stack([X[y == c].mean(0) for c in range(5)])
    rho_ours = ledoit_wolf_shrinkage(X - means[y], assume_centered=True)
    rho_sk = float(sk_lw_shrinkage(X - means[y], assume_centered=True))

    print("[1/3] Running PV 1-view baselines (incl. K=1)...", flush=True)
    pv1 = run_pv_1view_tables(pv)
    print("[2/3] Running PV 8-view canonical ep=0...", flush=True)
    ep0 = run_pv_8view_canonical_ep0(pv)
    print("[3/3] Running Official PD 5-way Fresh & Fixed matched beta_h=0.70 controls...", flush=True)
    pd5_ctrl = run_pd_matched_b070_control()

    payload = {
        "date": "2026-12-06",
        "dataset": "plantdoc-official + plantvillage",
        "config": {"beta_h": 0.70, "tau_conf": 0.90, "nohf": True, "s_cal": S_CAL, "s_split": S_SPLIT},
        "core_math_lw_parity_abs_diff": float(abs(rho_ours - rho_sk)),
        "pv_1view": pv1,
        "pv_8view_canonical_ep0": ep0,
        "pd_5way_matched_b070_control": pd5_ctrl,
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
