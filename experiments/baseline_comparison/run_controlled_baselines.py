# -*- coding: utf-8 -*-
"""
Controlled, reproducible baseline comparison (reviewer response: fair comparison).
=================================================================================
Addresses the reviewer concern that Table I mixed literature values with
author-supplied numbers under non-identical protocols. Here EVERY baseline is
re-run by us on the IDENTICAL frozen BioCLIP+DINOv2 embeddings, the IDENTICAL
support/query splits, seeds, K-shot, and evaluation protocol as BioDINO-Edge.

Two regimes on the PlantVillage 11-class novel subset (9,385 images):
  R1. 11-class simultaneous, 30 Monte-Carlo episodes (canonical: seed 42+ep*17,
      K=5 support/class, query = all remaining class images). This is the exact
      protocol of run_routing_and_calibration_validation.py / run_transductive_validation.py.
  R2. 5-way K-shot episodic sweep (K=1,5,10,15), 50 episodes each (seed 42,
      sample 5 classes/episode, K support/class, query = all remaining images of
      the sampled classes). This matches the standard N-way K-shot regimes used
      by VSF (1/5-shot) and AgriFewNet (1/5/10/15-shot), so our numbers can be
      compared in-regime (same regime, different random splits).

All methods share the same frozen features (no backbone is retrained), so the
comparison isolates the adaptation algorithm, not the encoder.

Baselines (training-free, CPU, correctly referenced):
  - Zero-Shot CLIP (BioCLIP text prompts)      [radford2021clip, stevens2024bioclip]
  - Tip-Adapter (training-free cache adapter)  [zhang2022tip]  alpha=1.0, beta=5.5
  - Prototypical Networks (Euclidean)          [snell2017prototypical]
  - SimpleShot (L2-norm + cosine centroid)     [wang2019simpleshot]
Ours:
  - BioDINO-Edge Inductive  (Ledoit-Wolf Fisher-LDA + BioCLIP text late ensemble)
  - BioDINO-Edge Transductive (+ closed-form pseudo-anchor recalibration)

Output: controlled_baseline_results.json (mean/std/peak acc + macro F1 per method).
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.covariance import LedoitWolf
import scipy.linalg as la

ROOT = Path(__file__).resolve().parent.parent.parent
RERUN = ROOT / "experiments" / "paper_rerun"
for p in (str(ROOT), str(ROOT / "pipeline"), str(RERUN)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scipy import stats as sstats  # noqa: E402
from PIL import Image  # noqa: E402
from pipeline.biodino_edge_pipeline import load_backbones  # noqa: E402
from pipeline.data_engine import build_augmentation_pipeline, extract_norm_stats  # noqa: E402
from pipeline.core_math import (  # noqa: E402
    S_CAL_DEFAULT, S_SPLIT_DEFAULT, apply_healthy_cost, cascade_route,
    compute_fisher_ensemble_probs, fit_fisher_lda, fit_split_mahalanobis,
    refine_transductive,
)
from run_laplacianshot_faithful import laplacianshot  # noqa: E402

CACHE = ROOT / "cache_artifacts" / "pv_novel_embeddings.pt"
HERE = Path(__file__).resolve().parent
SEED, K_SHOT = 42, 5
SCALE, W_LDA = 20.0, 0.75
BETA_H, TAU_CONF, LAM = 0.70, 0.90, 2.0
N_EP_11, N_EP_5WAY = 30, 50
TIP_ALPHA, TIP_BETA = 1.0, 5.5


def l2norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ methods
def m_zero_shot(q_bio, text_protos):
    logits = SCALE * (q_bio @ text_protos.numpy().T)
    return logits.argmax(-1)


def m_tip_adapter(s_bio, s_y, q_bio, text_protos, C):
    keys = l2norm(s_bio)
    vals = np.eye(C)[s_y]
    sim = l2norm(q_bio) @ keys.T
    adapter = np.exp(-TIP_BETA * (1.0 - sim)) @ vals
    clip_logits = SCALE * (q_bio @ text_protos.numpy().T)
    logits = TIP_ALPHA * adapter + clip_logits
    return logits.argmax(-1)


def m_protonet(s_joint, s_y, q_joint, C):
    fn = l2norm(s_joint)
    protos = l2norm(np.stack([fn[s_y == c].mean(0) for c in range(C)]))
    q = l2norm(q_joint)
    dist = ((q[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
    return (-dist).argmax(-1)


def m_simpleshot(s_joint, s_y, q_joint, C):
    fn = l2norm(s_joint)
    protos = l2norm(np.stack([fn[s_y == c].mean(0) for c in range(C)]))
    q = l2norm(q_joint)
    return (SCALE * (q @ protos.T)).argmax(-1)


def fit_fisher_robust(X, y):
    """Canonical sklearn LW-Fisher when N>C; manual Ledoit-Wolf regularized
    Fisher (the paper's closed-form singularity resolution) when N<=C, e.g.
    5-way 1-shot where raw support N=5 equals C=5. Shrinkage makes Sigma PD."""
    n = X.shape[0]
    C = len(np.unique(y))
    if n > C:
        W, b, _ = fit_fisher_lda(X, y, device="cpu")
        return W, b
    classes = np.unique(y)
    means = np.stack([X[y == c].mean(0) for c in classes])
    Xc = X - means[np.searchsorted(classes, y)]
    S = LedoitWolf().fit(Xc).covariance_
    p = X.shape[1]
    # At 1-shot (one sample/class) the within-class scatter Xc is exactly zero,
    # so Ledoit-Wolf's scaled-identity target collapses to 0 (singular). Add a
    # data-driven ridge floor (mean support feature variance) to guarantee a PD
    # covariance; Fisher then reduces to regularized nearest-centroid, the
    # correct degenerate limit. When S is non-degenerate the ridge is trace(S)/p
    # (small relative to S), preserving the Ledoit-Wolf estimate.
    ridge = max(float(np.trace(S)) / p, float(np.var(X, axis=0).mean()), 1e-6)
    Sigma = S + ridge * np.eye(p)
    L = la.cholesky(Sigma, lower=True)
    SiM = np.asarray(la.cho_solve((L, True), means.T), dtype=np.float64)
    prior = np.array([(y == c).mean() for c in classes])
    b = -0.5 * np.einsum("cd,dc->c", means, SiM) + np.log(prior + 1e-12)
    return torch.tensor(SiM.T, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)


def m_biodino_ind(s_joint, s_y, q_joint, q_bio, text_protos):
    qt = torch.tensor(q_joint, dtype=torch.float32)
    qb = torch.tensor(q_bio, dtype=torch.float32)
    W, b = fit_fisher_robust(s_joint, s_y)
    prob, _, txt = compute_fisher_ensemble_probs(
        fisher_weights=W, fisher_biases=b, joint_features=qt,
        bioclip_features=qb, text_prototypes=text_protos,
        scale=SCALE, w_lda=W_LDA, device="cpu")
    return prob.argmax(-1).numpy(), prob, txt, qt


def m_biodino_trans(s_joint, s_y, q_joint, q_bio, text_protos, C):
    pred, prob, txt, qt = m_biodino_ind(s_joint, s_y, q_joint, q_bio, text_protos)
    rp, _, _ = refine_transductive(
        support_features=s_joint, support_labels=s_y, query_features=qt,
        initial_preds=pred, confidences=prob.max(dim=-1).values,
        text_prob=txt, n_classes=C, support_weight=3, max_anchors=20,
        conf_threshold=0.70, device="cpu", w_lda=W_LDA)
    return rp


METHODS = [
    "zero_shot_clip", "tip_adapter", "protonet", "simpleshot", "laplacianshot",
    "split_ind_b070", "split_tr_b070", "casc_b070_t090_nohf",
]


def calc_fnr(pred, y, h_idx):
    dis = ~np.isin(y, h_idx)
    return float(100.0 * np.isin(pred, h_idx)[dis].sum() / dis.sum()) if dis.any() else 0.0


def eval_split_methods(s_bio, s_dino, s_y, q_bio, q_dino, q_y, text_protos, C, h_idx):
    joint_s = np.concatenate([s_bio, s_dino], axis=-1)
    joint_q = np.concatenate([q_bio, q_dino], axis=-1)
    sp = fit_split_mahalanobis(
        s_bio, s_dino, s_y, q_bio, q_dino, text_protos, C,
        support_weight=3, max_anchors=20, conf_threshold=0.70,
        s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT, w_lda=W_LDA, scale=SCALE,
    )
    ind_p = apply_healthy_cost(sp["split_ind_prob"], h_idx, BETA_H).argmax(-1)
    tr_p = apply_healthy_cost(sp["split_tr_prob"], h_idx, BETA_H).argmax(-1)
    casc = cascade_route(sp["t1_prob_raw"], sp["split_tr_prob"], h_idx, C,
                         beta_h=BETA_H, tau_conf=TAU_CONF, nohf=True)
    casc_p = casc["casc_prob"].argmax(-1)
    fe = float(100.0 * casc["fast_mask"].mean())

    preds = {
        "zero_shot_clip": m_zero_shot(q_bio, text_protos),
        "tip_adapter": m_tip_adapter(s_bio, s_y, q_bio, text_protos, C),
        "protonet": m_protonet(joint_s, s_y, joint_q, C),
        "simpleshot": m_simpleshot(joint_s, s_y, joint_q, C),
        "laplacianshot": laplacianshot(joint_s, s_y, joint_q, C, lam=LAM),
        "split_ind_b070": ind_p,
        "split_tr_b070": tr_p,
        "casc_b070_t090_nohf": casc_p,
    }
    out = {}
    for m, p in preds.items():
        out[m] = dict(
            acc=float(100 * accuracy_score(q_y, p)),
            f1=float(100 * f1_score(q_y, p, average="macro", zero_division=0)),
            fnr=calc_fnr(p, q_y, h_idx),
            fast_exit_pct=fe if m == "casc_b070_t090_nohf" else 0.0,
        )
    return out


def run_episode(si, qi, s_y, q_y, C, bio, dino, joint, text_protos, h_idx):
    return eval_split_methods(bio[si], dino[si], s_y, bio[qi], dino[qi], q_y, text_protos, C, h_idx)


def summarize(ep_list):
    res = {}
    for m in METHODS:
        accs = [e[m]["acc"] for e in ep_list]
        f1s = [e[m]["f1"] for e in ep_list]
        fnrs = [e[m]["fnr"] for e in ep_list]
        fes = [e[m]["fast_exit_pct"] for e in ep_list]
        res[m] = dict(acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
                      acc_peak=float(np.max(accs)), f1_mean=float(np.mean(f1s)),
                      f1_std=float(np.std(f1s)), fnr_mean=float(np.mean(fnrs)),
                      fnr_std=float(np.std(fnrs)), fast_exit_mean=float(np.mean(fes)),
                      ci95_low=float(np.mean(accs) - 1.96 * np.std(accs) / np.sqrt(len(accs))),
                      ci95_high=float(np.mean(accs) + 1.96 * np.std(accs) / np.sqrt(len(accs))))
    return res


def run_5way(K, n_ep, bio, dino, joint, text_protos, class_idx, C, h_set):
    eps = []
    rng = random.Random(SEED)
    for ep in range(n_ep):
        sampled = rng.sample(range(C), 5)
        cmap = {orig: loc for loc, orig in enumerate(sampled)}
        sub_h = [i for i, orig in enumerate(sampled) if orig in h_set]
        si, qi, sy, qy = [], [], [], []
        for orig in sampled:
            sh = class_idx[orig].copy()
            rng.shuffle(sh)
            si.extend(sh[:K])
            qi.extend(sh[K:])
            sy.extend([cmap[orig]] * K)
            qy.extend([cmap[orig]] * (len(sh) - K))
        si, qi = np.array(si), np.array(qi)
        sy, qy = np.array(sy), np.array(qy)
        eps.append(run_episode(si, qi, sy, qy, 5, bio, dino, joint, text_protos[sampled], sub_h))
    return summarize(eps), eps


def run_5way_1shot_8view(paths, bio, dino, labels, text_protos, class_idx, C, h_set):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_backbones(device)
    aug_bio = build_augmentation_pipeline(*extract_norm_stats(models.bioclip_transforms))
    aug_dino = build_augmentation_pipeline(models.dino_config["mean"], models.dino_config["std"])
    eps = []
    rng = random.Random(SEED)
    for ep in range(N_EP_5WAY):
        sampled = rng.sample(range(C), 5)
        cmap = {orig: loc for loc, orig in enumerate(sampled)}
        sub_h = [i for i, orig in enumerate(sampled) if orig in h_set]
        si, qi, sy, qy = [], [], [], []
        for orig in sampled:
            sh = class_idx[orig].copy()
            rng.shuffle(sh)
            si.extend(sh[:1]); qi.extend(sh[1:])
            sy.append(cmap[orig]); qy.extend([cmap[orig]] * (len(sh) - 1))
        b_v, d_v = [], []
        for idx_i, p_i in enumerate(si):
            torch.manual_seed(SEED + 10_000 + ep * 10 + idx_i)
            img = Image.open(paths[p_i]).convert("RGB")
            b_v.extend([models.bioclip_transforms(img)] + [aug_bio(img) for _ in range(7)])
            d_v.extend([models.dino_transforms(img)] + [aug_dino(img) for _ in range(7)])
        with torch.no_grad():
            sb = F.normalize(models.bioclip_model.encode_image(torch.stack(b_v).to(device)), dim=-1).cpu().numpy()
            sd = F.normalize(models.dino_model(torch.stack(d_v).to(device)), dim=-1).cpu().numpy()
        sy_8 = np.repeat(np.array(sy, dtype=np.int64), 8)
        eps.append(eval_split_methods(sb, sd, sy_8, bio[qi], dino[qi], np.array(qy), text_protos[sampled], 5, sub_h))
    return summarize(eps), eps


def paired_1shot(ep_list):
    out = {}
    for ours in ("split_tr_b070", "casc_b070_t090_nohf"):
        for base in ("zero_shot_clip", "tip_adapter", "protonet", "laplacianshot"):
            a = np.array([e[base]["acc"] for e in ep_list], dtype=np.float64)
            b = np.array([e[ours]["acc"] for e in ep_list], dtype=np.float64)
            d = b - a
            t, pt = sstats.ttest_rel(b, a)
            try:
                w, pw = sstats.wilcoxon(b, a)
            except ValueError:
                w, pw = float("nan"), float("nan")
            out[f"{ours}_vs_{base}"] = {
                "delta_acc_pp": float(d.mean()), "paired_p": float(pt),
                "wilcoxon_p": float(pw),
                "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
                "delta_fnr_pp": float(np.mean([e[ours]["fnr"] - e[base]["fnr"] for e in ep_list])),
            }
    return out


def main():
    t0 = time.time()
    data = torch.load(CACHE, map_location="cpu", weights_only=False)
    bio, dino = data["bio_feats"].numpy(), data["dino_feats"].numpy()
    labels = data["labels"].numpy()
    text_protos = data["bio_text_protos"]
    classes = data["novel_classes"]
    paths = data["paths"]
    C = len(classes)
    h_idx = [i for i, c in enumerate(classes) if "healthy" in c.lower()]
    h_set = set(h_idx)
    joint = np.concatenate([bio, dino], axis=-1)
    class_idx = [np.where(labels == c)[0].tolist() for c in range(C)]
    print(f"[*] Loaded {len(labels)} images, {C} classes, joint dim {joint.shape[1]}", flush=True)

    # ---- R1: 11-class simultaneous, canonical 30 episodes ----
    ep11 = []
    for ep in range(N_EP_11):
        rng = random.Random(SEED + ep * 17)
        si, qi = [], []
        for c in range(C):
            sh = class_idx[c].copy()
            rng.shuffle(sh)
            si.extend(sh[:K_SHOT])
            qi.extend(sh[K_SHOT:])
        si, qi = np.array(si), np.array(qi)
        ep11.append(run_episode(si, qi, labels[si], labels[qi], C,
                                bio, dino, joint, text_protos, h_idx))
    r11 = summarize(ep11)
    print(f"[R1] 11-class 30-ep done in {time.time()-t0:.1f}s", flush=True)
    for m in METHODS:
        print(f"     {m:22s} acc {r11[m]['acc_mean']:.2f} +/- {r11[m]['acc_std']:.2f} "
              f"| F1 {r11[m]['f1_mean']:.2f} | FNR {r11[m]['fnr_mean']:.2f}%", flush=True)

    # ---- R2: 5-way K-shot episodic sweep (matches VSF / AgriFewNet regimes) ----
    K_GRID = [1, 5, 10, 15]
    r5_all, ep5_all = {}, {}
    for K in K_GRID:
        r5, ep5 = run_5way(K, N_EP_5WAY, bio, dino, joint, text_protos, class_idx, C, h_set)
        r5_all[K] = r5
        ep5_all[K] = ep5
        print(f"[R2] 5-way {K}-shot {N_EP_5WAY}-ep done in {time.time()-t0:.1f}s", flush=True)
        for m in METHODS:
            print(f"     {m:22s} acc {r5[m]['acc_mean']:.2f} +/- {r5[m]['acc_std']:.2f} "
                  f"| F1 {r5[m]['f1_mean']:.2f} | FNR {r5[m]['fnr_mean']:.2f}%", flush=True)

    print("[R3] 5-way 1-shot 8-view 50-ep...", flush=True)
    r5_1_8v, ep5_1_8v = run_5way_1shot_8view(paths, bio, dino, labels, text_protos, class_idx, C, h_set)

    payload = dict(
        date="2026-12-06",
        dataset="PlantVillage 11-class novel subset",
        n_images=int(len(labels)), n_classes=C, class_names=classes,
        provenance="All baselines & Split-Fisher/Cascaded (b=0.70, tau=0.90, nohf) re-run on identical frozen embeddings, splits, and seeds (with N==C ridge-floor fallback).",
        backbones=dict(dinov2="timm vit_small_patch14_dinov2 (ViT-S/14, 384-D)",
                       bioclip="open_clip hf-hub:imageomics/bioclip (ViT-B/16, 512-D)"),
        protocol=dict(seed=SEED, k_shot=K_SHOT, scale=SCALE, w_lda=W_LDA,
                      beta_h=BETA_H, tau_conf=TAU_CONF, nohf=True, lam=LAM,
                      episode_seed_11="42 + ep*17", n_ep_11=N_EP_11,
                      n_ep_5way=N_EP_5WAY, tip_alpha=TIP_ALPHA, tip_beta=TIP_BETA,
                      transductive=dict(support_weight=3, max_anchors=20, conf_threshold=0.70)),
        regime_11class=dict(n_episodes=N_EP_11, summary=r11, per_episode=ep11),
        regime_5way={f"{K}shot": dict(n_episodes=N_EP_5WAY, summary=r5_all[K], per_episode=ep5_all[K]) for K in K_GRID},
        paired_5way_1shot_1view=paired_1shot(ep5_all[1]),
        regime_5way_1shot_8view=dict(n_episodes=N_EP_5WAY, summary=r5_1_8v, paired=paired_1shot(ep5_1_8v), per_episode=ep5_1_8v),
        k_grid=K_GRID,
        runtime_seconds=round(time.time() - t0, 1),
    )
    out = HERE / "plantvillage_singleview_baselines.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OK] wrote {out} ({time.time()-t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()