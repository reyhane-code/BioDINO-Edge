# -*- coding: utf-8 -*-
"""
Protocol-matched evaluation of the proposed:
  Tier-1: Calibrated Mahalanobis (384-D DINOv2, s_cal = 0.0438) with Bayesian healthy cost beta_h
  Tier-2: Split-Backbone Fisher Transductive (512-D BioCLIP + 384-D DINOv2, s_split = 0.02) + beta_h

Tests Cascade configurations across all 3 protocols:
  - casc_b070_t085       : beta_h=0.70 in BOTH Tier-1 & Tier-2, tau=0.85
  - casc_b070_t090       : beta_h=0.70 in BOTH Tier-1 & Tier-2, tau=0.90
  - casc_b070_t092       : beta_h=0.70 in BOTH Tier-1 & Tier-2, tau=0.92
  - casc_b070_t085_nohf  : beta_h=0.70 in BOTH, tau=0.85, healthy predictions NEVER fast-exit (always verified by Tier-2)
  - casc_b070_t090_nohf  : beta_h=0.70 in BOTH, tau=0.90, healthy predictions NEVER fast-exit
  - casc_b080_t090_nohf  : beta_h=0.80 in BOTH, tau=0.90, healthy predictions NEVER fast-exit

Compared side-by-side against Static Blend, Fisher 896-D Transductive, and Cascaded Cosine (tau=0.35).
Output: experiments/paper_rerun/results/eightview_cascade_matched_results.json
"""

import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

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
    refine_transductive,
    score_mahalanobis,
)
from pipeline.data_engine import build_augmentation_pipeline, compute_clean_test_mask, extract_norm_stats  # noqa: E402
from run_plantdoc_27way_30seed_and_cropguided import (  # noqa: E402
    K_SHOT,
    N_SEEDS,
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
    paired_stats,
    species_of,
)
from run_plantdoc_5way_50ep_comparison import summarize_episodes  # noqa: E402

OUT_PATH = HERE / "results" / "eightview_cascade_matched_results.json"
S_CAL = 1.0 / 22.843758816231386  # ~0.043776 fitted on PV ep0 50% cal split
S_SPLIT = 0.02
T1_MS, T2_MS = 59.78, 164.52
TAU_COS_PREV = 0.35


def apply_beta(probs: np.ndarray, h_idx: List[int], beta_h: float) -> np.ndarray:
    if len(h_idx) == 0 or beta_h == 1.0:
        return probs
    adj = probs.copy()
    adj[:, h_idx] *= beta_h
    adj /= np.maximum(adj.sum(axis=-1, keepdims=True), 1e-12)
    return adj


def eval_episode(
    s_bio: torch.Tensor,
    s_dino: torch.Tensor,
    s_y: torch.Tensor,
    q_bio: torch.Tensor,
    q_dino: torch.Tensor,
    q_y: np.ndarray,
    text_protos: torch.Tensor,
    n_classes: int,
    healthy_idx: List[int],
    species_arr: np.ndarray,
    w_sup: int,
    max_anc: int,
    conf_th: Optional[float],
) -> Dict[str, Dict]:
    sy_np = s_y.numpy()
    sb_np, sd_np = s_bio.numpy(), s_dino.numpy()
    qb_np, qd_np = q_bio.numpy(), q_dino.numpy()
    priors = np.full(n_classes, 1.0 / float(n_classes), dtype=np.float64)
    h_set = set(healthy_idx)

    # Static Blend & Tier-1 Cosine
    dp = compute_class_prototypes(s_dino, s_y, n_classes)
    bp = F.normalize((1.0 - W_TEXT) * compute_class_prototypes(s_bio, s_y, n_classes) + W_TEXT * text_protos, dim=-1)
    dl = SCALE * (q_dino @ dp.t())
    bl = SCALE * (q_bio @ bp.t())
    sb_p = F.softmax(W_BASE * bl + (1.0 - W_BASE) * dl, dim=-1).numpy()
    t1_cos_p = F.softmax(dl, dim=-1).numpy()
    t1_cos_c = calculate_shannon_confidence(torch.from_numpy(t1_cos_p), n_classes).numpy()

    # Tier-1 Mahalanobis Calibrated (384-D)
    m_dino = fit_mahalanobis(sd_np, sy_np, n_classes, covariance="full", priors=priors)
    ml_raw = score_mahalanobis(m_dino, qd_np, logit_scale=1.0)
    t1_m_p = F.softmax(torch.from_numpy(ml_raw * S_CAL).float(), dim=-1).numpy()

    # Current paper Tier-2: Fisher 896-D Transductive
    sj = np.concatenate([sb_np, sd_np], axis=-1)
    qj = torch.cat([q_bio, q_dino], dim=-1)
    W896, b896, _ = fit_fisher_lda(sj, sy_np, device="cpu")
    ind896_p, _, txt_p = compute_fisher_ensemble_probs(
        fisher_weights=W896, fisher_biases=b896, joint_features=qj,
        bioclip_features=q_bio, text_prototypes=text_protos,
        scale=SCALE, w_lda=W_LDA, device="cpu",
    )
    _, tr896_p_t, _ = refine_transductive(
        support_features=sj, support_labels=sy_np, query_features=qj,
        initial_preds=ind896_p.argmax(-1).numpy(), confidences=ind896_p.max(-1).values,
        text_prob=txt_p, n_classes=n_classes, support_weight=w_sup,
        max_anchors=max_anc, conf_threshold=conf_th, device="cpu", w_lda=W_LDA,
    )
    tr896_p = tr896_p_t.numpy()
    txt_p_np = txt_p.numpy()

    # Proposed Tier-2: Split-Backbone Fisher Transductive
    m_bio = fit_mahalanobis(sb_np, sy_np, n_classes, covariance="full", priors=priors)
    lb_raw = score_mahalanobis(m_bio, qb_np, logit_scale=1.0)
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

    def make_casc(t1_p, t2_p, beta_h, tau_v, block_healthy_fast=False):
        t1_adj = apply_beta(t1_p, healthy_idx, beta_h)
        t2_adj = apply_beta(t2_p, healthy_idx, beta_h)
        c1 = calculate_shannon_confidence(torch.from_numpy(t1_adj).float(), n_classes).numpy()
        fast = c1 >= tau_v
        if block_healthy_fast and len(h_set) > 0:
            p1 = t1_adj.argmax(axis=-1)
            is_h = np.isin(p1, list(h_set))
            fast = fast & (~is_h)
        cp = t2_adj.copy()
        cp[fast] = t1_adj[fast]
        fe = float(100.0 * fast.mean())
        lat = float((fe / 100.0) * T1_MS + (1.0 - fe / 100.0) * T2_MS)
        return cp, fe, lat

    # Baselines + proposed variants
    split_b100 = split_tr_p
    split_b080 = apply_beta(split_tr_p, healthy_idx, 0.80)
    split_b070 = apply_beta(split_tr_p, healthy_idx, 0.70)

    c_cos_fast = t1_cos_c >= TAU_COS_PREV
    c_cos_p = tr896_p.copy(); c_cos_p[c_cos_fast] = t1_cos_p[c_cos_fast]
    c_cos_fe = float(100.0 * c_cos_fast.mean())
    c_cos_lat = float((c_cos_fe / 100.0) * T1_MS + (1.0 - c_cos_fe / 100.0) * T2_MS)

    sb_b070_p = apply_beta(sb_p, healthy_idx, 0.70)
    t1_m_b070 = apply_beta(t1_m_p, healthy_idx, 0.70)
    split_ind_b070 = apply_beta(split_ind_p, healthy_idx, 0.70)

    configs = {
        "static_blend": (sb_p, 0.0, T2_MS),
        "static_blend_b070": (sb_b070_p, 0.0, T2_MS),
        "fisher896_tr": (tr896_p, 0.0, T2_MS),
        "casc_cos_to_896": (c_cos_p, c_cos_fe, c_cos_lat),
        "tier1_mahal_cal_b070": (t1_m_b070, 100.0, T1_MS),
        "split_ind_b070": (split_ind_b070, 0.0, T2_MS),
        "split_tr_b100": (split_b100, 0.0, T2_MS),
        "split_tr_b080": (split_b080, 0.0, T2_MS),
        "split_tr_b070": (split_b070, 0.0, T2_MS),
        "casc_b100_t085": make_casc(t1_m_p, split_tr_p, 1.00, 0.85, False),
        "casc_b070_t085": make_casc(t1_m_p, split_tr_p, 0.70, 0.85, False),
        "casc_b070_t090": make_casc(t1_m_p, split_tr_p, 0.70, 0.90, False),
        "casc_b070_t092": make_casc(t1_m_p, split_tr_p, 0.70, 0.92, False),
        "casc_b070_t085_nohf": make_casc(t1_m_p, split_tr_p, 0.70, 0.85, True),
        "casc_b070_t090_nohf": make_casc(t1_m_p, split_tr_p, 0.70, 0.90, True),
        "casc_b080_t090_nohf": make_casc(t1_m_p, split_tr_p, 0.80, 0.90, True),
    }

    h_mask = np.isin(q_y, healthy_idx)
    out = {}
    for name, (pb, fe, lat) in configs.items():
        pr = pb.argmax(axis=-1)
        m: Dict[str, Any] = eval_metrics(pr, pb, q_y, healthy_idx, species_arr, n_classes)
        m["healthy_recall"] = float(100.0 * np.mean(np.isin(pr[h_mask], healthy_idx))) if h_mask.any() else None
        m["fast_exit_pct"] = fe
        m["latency_ms"] = lat
        out[name] = m
    return out


def paired_block(ep_list: List[Dict]) -> Dict:
    pairs = [
        ("static_blend", "split_ind_b070"),
        ("static_blend", "split_tr_b070"),
        ("static_blend_b070", "split_ind_b070"),
        ("static_blend_b070", "split_tr_b070"),
        ("static_blend_b070", "casc_b070_t090_nohf"),
        ("static_blend", "casc_b070_t090"),
        ("static_blend", "casc_b070_t085_nohf"),
        ("static_blend", "casc_b070_t090_nohf"),
        ("static_blend", "casc_b080_t090_nohf"),
        ("casc_cos_to_896", "casc_b070_t090_nohf"),
        ("casc_cos_to_896", "casc_b080_t090_nohf"),
        ("fisher896_tr", "casc_b070_t090_nohf"),
        ("split_ind_b070", "split_tr_b070"),
    ]
    res = {}
    for a, b in pairs:
        res[f"{b}_vs_{a}"] = {
            met: paired_stats(
                np.array([e[a][met] for e in ep_list], dtype=np.float64),
                np.array([e[b][met] for e in ep_list], dtype=np.float64),
                f"{b} minus {a} ({met})",
            )
            for met in ("acc", "f1", "fnr")
        }
    return res


def run_plantdoc() -> Dict:
    pd_cache = torch.load(PD_CACHE, map_location="cpu", weights_only=False)
    classes = pd_cache["classes"]; C = len(classes)
    tr_y = pd_cache["train_labels"].numpy()
    tr_bio8, tr_dino8 = pd_cache["train_bio_8view"], pd_cache["train_dino_8view"]
    te_y = pd_cache["test_labels"].numpy()
    te_bio, te_dino, tp = pd_cache["test_bio"], pd_cache["test_dino"], pd_cache["text_protos"]
    tr_idx_c = [np.where(tr_y == c)[0].tolist() for c in range(C)]
    te_idx_c = [np.where(te_y == c)[0].tolist() for c in range(C)]

    # 5-way Fresh & Fixed (50 ep)
    rng_pool = random.Random(SEED)
    si_fixed = []
    for c in range(C):
        sh = tr_idx_c[c].copy(); rng_pool.shuffle(sh); si_fixed.extend(sh[:K_SHOT])
    si_fixed_np = np.array(si_fixed)
    rng_fix = random.Random(SEED); rng_fr = random.Random(SEED)
    rec_fix, rec_fr = [], []
    for _ in range(50):
        samp = rng_fix.sample(range(C), 5); cmap = {o: l for l, o in enumerate(samp)}
        sub_c = [classes[o] for o in samp]
        sub_h = [i for i, c in enumerate(sub_c) if c in PD_HEALTHY_NAMES]
        sub_sp = np.array([species_of(c) for c in sub_c])
        qi = np.concatenate([te_idx_c[o] for o in samp])
        qy = np.array([cmap[v] for v in te_y[qi]], dtype=np.int64)

        idx_f = si_fixed_np[np.isin(tr_y[si_fixed_np], samp)]
        sy_f = torch.repeat_interleave(torch.tensor([cmap[int(v)] for v in tr_y[idx_f]], dtype=torch.long), N_VIEWS)
        rec_fix.append(eval_episode(
            tr_bio8[idx_f].reshape(-1, 512), tr_dino8[idx_f].reshape(-1, 384), sy_f,
            te_bio[qi], te_dino[qi], qy, tp[samp], 5, sub_h, sub_sp, 1, 2, None,
        ))

        si_e, sy_e = [], []
        for o in samp:
            sh = tr_idx_c[o].copy(); rng_fr.shuffle(sh); si_e.extend(sh[:K_SHOT]); sy_e.extend([cmap[o]] * K_SHOT)
        idx_r = np.array(si_e)
        sy_r = torch.repeat_interleave(torch.tensor(sy_e, dtype=torch.long), N_VIEWS)
        rec_fr.append(eval_episode(
            tr_bio8[idx_r].reshape(-1, 512), tr_dino8[idx_r].reshape(-1, 384), sy_r,
            te_bio[qi], te_dino[qi], qy, tp[samp], 5, sub_h, sub_sp, 1, 2, None,
        ))

    # 27-way 30-seed (Official test set + MD5 deduplicated subset if duplicates exist)
    if "clean_test_mask" in pd_cache:
        clean_mask = pd_cache["clean_test_mask"].numpy().astype(bool)
    else:
        cm_list, _ = compute_clean_test_mask(pd_cache["train_paths"], pd_cache["test_paths"])
        clean_mask = np.array(cm_list, dtype=bool)
    n_official = int(len(te_y))
    n_clean = int(clean_mask.sum())
    h_27 = [i for i, c in enumerate(classes) if c in PD_HEALTHY_NAMES]
    sp_27 = np.array([species_of(c) for c in classes])

    rec_all, rec_clean = [], []
    for ep in range(N_SEEDS):
        rng = random.Random(SEED + ep * 17)
        si = []
        for c in range(C):
            sh = tr_idx_c[c].copy(); rng.shuffle(sh); si.extend(sh[:K_SHOT])
        si_np = np.array(si)
        sb, sd = tr_bio8[si_np].reshape(-1, 512), tr_dino8[si_np].reshape(-1, 384)
        sy = torch.repeat_interleave(torch.tensor(tr_y[si_np], dtype=torch.long), N_VIEWS)
        rec_all.append(eval_episode(sb, sd, sy, te_bio, te_dino, te_y, tp, C, h_27, sp_27, 1, 2, None))
        if n_clean < n_official:
            rec_clean.append(eval_episode(
                sb, sd, sy, te_bio[clean_mask], te_dino[clean_mask], te_y[clean_mask], tp, C, h_27, sp_27, 1, 2, None
            ))

    pd_out = {
        "n_test_official": n_official,
        "n_test_clean_dedup": n_clean,
        "pd_5way_fresh": {**summarize_episodes(rec_fr), "paired": paired_block(rec_fr)},
        "pd_5way_fixed": {**summarize_episodes(rec_fix), "paired": paired_block(rec_fix)},
        "pd_27way_official": {**summarize_episodes(rec_all), "paired": paired_block(rec_all)},
    }
    if rec_clean:
        pd_out["pd_27way_clean_dedup"] = {**summarize_episodes(rec_clean), "paired": paired_block(rec_clean)}
    return pd_out


def run_pv_8view() -> Dict:
    pv = torch.load(PV_CACHE, map_location="cpu", weights_only=False)
    classes = pv["novel_classes"]; C = len(classes)
    tp = pv["bio_text_protos"]
    all_bio, all_dino, all_y, paths = pv["bio_feats"], pv["dino_feats"], pv["labels"].numpy(), pv["paths"]
    h_idx = [i for i, c in enumerate(classes) if "healthy" in c.lower()]
    sp_arr = np.array([c.split("___")[0].lower() for c in classes])

    pv_8v_cache = ROOT / "cache_artifacts" / "pv_30ep_8view_support.pt"
    if pv_8v_cache.exists():
        ep_cache = torch.load(pv_8v_cache, map_location="cpu", weights_only=False)["episodes"]
        rec_pv = []
        for ep, c_ep in enumerate(ep_cache):
            qi = c_ep["qry_idx"]
            res = eval_episode(c_ep["s_bio"], c_ep["s_dino"], torch.as_tensor(c_ep["s_y"], dtype=torch.long),
                               all_bio[qi], all_dino[qi], all_y[qi], tp, C, h_idx, sp_arr, 3, 20, 0.70)
            rec_pv.append(res)
            if (ep + 1) % 10 == 0 or ep == 0:
                r1 = res["casc_b070_t090_nohf"]
                print(
                    f"  [PV ep {ep+1:02d}/30] Split_b070={res['split_tr_b070']['acc']:.2f}% (FNR {res['split_tr_b070']['fnr']:.2f}%) | "
                    f"Casc_b070_t090_nohf={r1['acc']:.2f}% (FNR {r1['fnr']:.2f}%, exit {r1['fast_exit_pct']:.1f}%, lat {r1['latency_ms']:.1f}ms)",
                    flush=True,
                )
        return {**summarize_episodes(rec_pv), "paired": paired_block(rec_pv)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_backbones(device)
    aug_bio = build_augmentation_pipeline(*extract_norm_stats(models.bioclip_transforms))
    aug_dino = build_augmentation_pipeline(models.dino_config["mean"], models.dino_config["std"])

    def extract_8v(sup_paths: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        b_all, d_all = [], []
        for i, p in enumerate(sup_paths):
            torch.manual_seed(SEED + 10_000 + i)
            img = Image.open(p).convert("RGB")
            b_all.extend([models.bioclip_transforms(img)] + [aug_bio(img) for _ in range(N_VIEWS - 1)])
            d_all.extend([models.dino_transforms(img)] + [aug_dino(img) for _ in range(N_VIEWS - 1)])
        bo, do = [], []
        with torch.no_grad():
            for i in range(0, len(b_all), 64):
                bt = torch.stack(b_all[i:i + 64]).to(device)
                dt = torch.stack(d_all[i:i + 64]).to(device)
                bo.append(F.normalize(models.bioclip_model.encode_image(bt), dim=-1).cpu())
                do.append(F.normalize(models.dino_model(dt), dim=-1).cpu())
        return torch.cat(bo), torch.cat(do)

    rec_pv = []
    for ep in range(30):
        rng = random.Random(SEED + ep * 17)
        sup_idx, qry_idx = [], []
        for c in range(C):
            ci = np.where(all_y == c)[0].tolist(); rng.shuffle(ci)
            sup_idx.extend(ci[:5]); qry_idx.extend(ci[5:])
        sb, sd = extract_8v([paths[i] for i in sup_idx])
        sy = torch.tensor(np.repeat(all_y[sup_idx], N_VIEWS), dtype=torch.long)
        res = eval_episode(sb, sd, sy, all_bio[qry_idx], all_dino[qry_idx], all_y[qry_idx], tp, C, h_idx, sp_arr, 3, 20, 0.70)
        rec_pv.append(res)
        if (ep + 1) % 10 == 0 or ep == 0:
            r1 = res["casc_b070_t090_nohf"]
            print(
                f"  [PV ep {ep+1:02d}/30] Split_b070={res['split_tr_b070']['acc']:.2f}% (FNR {res['split_tr_b070']['fnr']:.2f}%) | "
                f"Casc_b070_t090_nohf={r1['acc']:.2f}% (FNR {r1['fnr']:.2f}%, exit {r1['fast_exit_pct']:.1f}%, lat {r1['latency_ms']:.1f}ms)",
                flush=True,
            )

    return {**summarize_episodes(rec_pv), "paired": paired_block(rec_pv)}


def main():
    t0 = time.time()
    print("[1/2] Running PlantDoc (5-way Fresh/Fixed + 27-way 30-seed)...", flush=True)
    pd_res = run_plantdoc()
    print(f"  [PlantDoc done in {time.time() - t0:.1f}s]", flush=True)

    print("[2/2] Running PlantVillage 8-view (30 episodes GPU)...", flush=True)
    t_pv = time.time()
    pv_res = run_pv_8view()
    print(f"  [PlantVillage done in {time.time() - t_pv:.1f}s]", flush=True)

    payload = {"date": "2026-12-06", "dataset": "plantdoc-official + plantvillage", "plantdoc": pd_res, "plantvillage_8view": pv_res, "runtime_s": round(time.time() - t0, 1)}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_PATH} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
