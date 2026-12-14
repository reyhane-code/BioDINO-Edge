# -*- coding: utf-8 -*-
"""Accuracy of transductive methods as a function of how much of the query set
is available at decision time.

Why this matters. LaplacianShot propagates labels over a kNN graph built from the
pooled support+query set, so it needs the whole query batch before it can label
anything. A phone diagnoses one leaf at a time and discards it (or buffers only
confident anchors). If propagation degrades when it sees a small batch, that is a
deployment-relevant weakness of the stronger-in-batch method; if it does not,
the accuracy gap is simply real and must be reported as such.

Protocol. Same 30 canonical 11-class episodes and the same cached features as
run_fair_baselines.py. For each batch size B we draw REPS random query subsets of
size B and label each using ONLY the support set plus that subset. B = "all"
reproduces the full-batch result. Both methods see exactly the same subsets, so
the comparison is paired. This measures how each method's accuracy depends on how
much of the query set is visible at decision time.

Output: experiments/paper_rerun/results/streaming_chunk_size_sensitivity.json
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "pipeline")):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core_math import (  # noqa: E402
    S_CAL_DEFAULT, S_SPLIT_DEFAULT, apply_healthy_cost, cascade_route,
    fit_mahalanobis, fit_split_mahalanobis, score_mahalanobis,
)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_laplacianshot_faithful import laplacianshot  # noqa: E402

CACHE = ROOT / "cache_artifacts" / "pv_novel_embeddings.pt"
OUT = Path(__file__).resolve().parent / "results"
DATE = "2026-12-06"
SEED, K_SHOT, N_EP = 42, 5, 30
SCALE, W_LDA, ALPHA, KNN, ITERS = 20.0, 0.75, 0.99, 10, 200
LAM = 2.0
BATCHES = [1, 25, 100, 200, None]
REPS = 3
REPS_SEQ1 = 30
BETA_H, TAU_CONF = 0.70, 0.90


def l2norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def knn_affinity(x, k=KNN):
    n = x.shape[0]
    k = min(k, n - 1)
    rows, cols, vals = [], [], []
    for start in range(0, n, 512):
        blk = x[start:start + 512] @ x.T
        for i in range(blk.shape[0]):
            blk[i, start + i] = -np.inf
        idx = np.argpartition(-blk, k, axis=1)[:, :k]
        for i, row_idx in enumerate(idx):
            r = start + i
            rows.extend([r] * len(row_idx))
            cols.extend(row_idx.tolist())
            vals.extend(np.clip(blk[i, row_idx], 0.0, None).tolist())
    A = csr_matrix((vals, (rows, cols)), shape=(n, n))
    return A.maximum(A.T)


def propagate(s, sy, q, C):
    allx = np.concatenate([s, q], axis=0)
    A = knn_affinity(l2norm(allx))
    dg = np.asarray(A.sum(1)).ravel()
    dg[dg == 0] = 1.0
    dinv = 1.0 / np.sqrt(dg)
    S = A.multiply(dinv[:, None]).multiply(dinv[None, :]).tocsr()
    Y = csr_matrix((np.ones(len(sy)), (np.arange(len(sy)), sy)),
                   shape=(allx.shape[0], C))
    F = Y.copy()
    for _ in range(ITERS):
        F = ALPHA * (S @ F) + (1 - ALPHA) * Y
    return np.asarray(F[len(sy):].todense()).argmax(-1)


def eval_split_and_casc(sb, sd, sy, qb, qd, text_protos, h_idx, C):
    res = fit_split_mahalanobis(
        sb, sd, sy, qb, qd, text_protos, C,
        support_weight=3, max_anchors=20, conf_threshold=0.70,
        scale=SCALE, w_lda=W_LDA,
    )
    split_tr_adj = apply_healthy_cost(res["split_tr_prob"], h_idx, BETA_H)
    casc = cascade_route(res["t1_prob_raw"], res["split_tr_prob"], h_idx, C,
                         beta_h=BETA_H, tau_conf=TAU_CONF, nohf=True)
    return split_tr_adj.argmax(-1), casc["casc_prob"].argmax(-1), float(100.0 * casc["fast_mask"].mean())


def calc_fnr(pred, y, h_idx):
    dis = ~np.isin(y, h_idx)
    return float(100.0 * np.isin(pred, h_idx)[dis].sum() / dis.sum()) if dis.any() else 0.0


def main():
    t0 = time.time()
    data = torch.load(CACHE, map_location="cpu", weights_only=False)
    bio, dino = data["bio_feats"].numpy(), data["dino_feats"].numpy()
    labels = data["labels"].numpy()
    text_protos = data["bio_text_protos"]
    classes = data["novel_classes"]
    C = len(classes)
    h_idx = [i for i, c in enumerate(classes) if "healthy" in c.lower()]
    joint = np.concatenate([bio, dino], axis=-1)
    class_idx = [np.where(labels == c)[0].tolist() for c in range(C)]
    print(f"[*] {len(labels)} images, C={C}, N_EP={N_EP}", flush=True)
    print(f"[*] batches={BATCHES} reps={REPS} (seq1 reps={REPS_SEQ1})", flush=True)

    res = {str(b): {"lap": [], "lap_faithful": [], "split_tr": [], "casc": [],
                   "lap_fnr": [], "lap_faithful_fnr": [], "split_tr_fnr": [], "casc_fnr": [], "fast_exit": []}
           for b in BATCHES}
    priors = np.full(C, 1.0 / float(C), dtype=np.float64)
    for ep in range(N_EP):
        rng = random.Random(SEED + ep * 17)
        si, qi = [], []
        for c in range(C):
            sh = class_idx[c].copy()
            rng.shuffle(sh)
            si.extend(sh[:K_SHOT])
            qi.extend(sh[K_SHOT:])
        si, qi = np.array(si), np.array(qi)
        s_j, sb, sd, sy = joint[si], bio[si], dino[si], labels[si]
        q_j, qb, qd, qy = joint[qi], bio[qi], dino[qi], labels[qi]
        md_ind = fit_mahalanobis(sd, sy, C, covariance="full", priors=priors)
        mb_ind = fit_mahalanobis(sb, sy, C, covariance="full", priors=priors)

        for B in BATCHES:
            key = str(B)
            n_rep = 1 if B is None else (REPS_SEQ1 if B == 1 else REPS)
            if B == 1:
                r_idx = random.Random(SEED + ep * 17 + 777).sample(range(len(qy)), REPS_SEQ1)
                pl_all, plf_all, ps_all, pc_all, fes = [], [], [], [], []
                for idx1 in r_idx:
                    sl = slice(idx1, idx1 + 1)
                    pl_all.append(int(propagate(s_j, sy, q_j[sl], C)[0]))
                    plf_all.append(int(laplacianshot(s_j, sy, q_j[sl], C, lam=LAM)[0]))
                    qb1, qd1 = qb[sl], qd[sl]
                    ld1 = score_mahalanobis(md_ind, qd1, logit_scale=1.0)
                    lb1 = score_mahalanobis(mb_ind, qb1, logit_scale=1.0)
                    t1_raw1 = torch.softmax(torch.from_numpy(ld1 * S_CAL_DEFAULT).float(), dim=-1).numpy()
                    txt1 = torch.softmax(SCALE * (torch.from_numpy(qb1).float() @ text_protos.t()), dim=-1).numpy()
                    pd1 = torch.softmax(torch.from_numpy(ld1 * S_SPLIT_DEFAULT).float(), dim=-1).numpy()
                    pb1 = torch.softmax(torch.from_numpy(lb1 * S_SPLIT_DEFAULT).float(), dim=-1).numpy()
                    sind1 = W_LDA * (0.65 * pb1 + 0.35 * pd1) + (1.0 - W_LDA) * txt1
                    if sind1.max() >= 0.70:
                        c1 = int(sind1.argmax())
                        sb_c = np.concatenate([sb] * 3 + [qb1], axis=0)
                        sd_c = np.concatenate([sd] * 3 + [qd1], axis=0)
                        sy_c = np.concatenate([sy] * 3 + [np.array([c1])], axis=0)
                        pd_t = torch.softmax(torch.from_numpy(score_mahalanobis(fit_mahalanobis(sd_c, sy_c, C, priors=priors), qd1, S_SPLIT_DEFAULT)).float(), dim=-1).numpy()
                        pb_t = torch.softmax(torch.from_numpy(score_mahalanobis(fit_mahalanobis(sb_c, sy_c, C, priors=priors), qb1, S_SPLIT_DEFAULT)).float(), dim=-1).numpy()
                        str1 = W_LDA * (0.65 * pb_t + 0.35 * pd_t) + (1.0 - W_LDA) * txt1
                    else:
                        str1 = sind1
                    str1_adj = apply_healthy_cost(str1, h_idx, BETA_H)
                    c1_out = cascade_route(t1_raw1, str1, h_idx, C, beta_h=BETA_H, tau_conf=TAU_CONF, nohf=True)
                    ps_all.append(int(str1_adj.argmax()))
                    pc_all.append(int(c1_out["casc_prob"].argmax()))
                    fes.append(float(100.0 * c1_out["fast_mask"].mean()))
                sub_y = qy[r_idx]
                pl, plf, ps_arr, pc_arr = np.array(pl_all), np.array(plf_all), np.array(ps_all), np.array(pc_all)
                res[key]["lap"].append(float(100 * accuracy_score(sub_y, pl)))
                res[key]["lap_faithful"].append(float(100 * accuracy_score(sub_y, plf)))
                res[key]["split_tr"].append(float(100 * accuracy_score(sub_y, ps_arr)))
                res[key]["casc"].append(float(100 * accuracy_score(sub_y, pc_arr)))
                res[key]["lap_fnr"].append(calc_fnr(pl, sub_y, h_idx))
                res[key]["lap_faithful_fnr"].append(calc_fnr(plf, sub_y, h_idx))
                res[key]["split_tr_fnr"].append(calc_fnr(ps_arr, sub_y, h_idx))
                res[key]["casc_fnr"].append(calc_fnr(pc_arr, sub_y, h_idx))
                res[key]["fast_exit"].append(float(np.mean(fes)))
                continue

            for r in range(n_rep):
                if B is None or B >= len(qy):
                    idx = np.arange(len(qy))
                else:
                    idx = np.array(random.Random(SEED + ep * 17 + r * 991).sample(range(len(qy)), B))
                sub_y = qy[idx]
                pl = propagate(s_j, sy, q_j[idx], C)
                plf = laplacianshot(s_j, sy, q_j[idx], C, lam=LAM)
                ps, pc, fe = eval_split_and_casc(sb, sd, sy, qb[idx], qd[idx], text_protos, h_idx, C)
                res[key]["lap"].append(float(100 * accuracy_score(sub_y, pl)))
                res[key]["lap_faithful"].append(float(100 * accuracy_score(sub_y, plf)))
                res[key]["split_tr"].append(float(100 * accuracy_score(sub_y, ps)))
                res[key]["casc"].append(float(100 * accuracy_score(sub_y, pc)))
                res[key]["lap_fnr"].append(calc_fnr(pl, sub_y, h_idx))
                res[key]["lap_faithful_fnr"].append(calc_fnr(plf, sub_y, h_idx))
                res[key]["split_tr_fnr"].append(calc_fnr(ps, sub_y, h_idx))
                res[key]["casc_fnr"].append(calc_fnr(pc, sub_y, h_idx))
                res[key]["fast_exit"].append(fe)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  ep {ep+1}/{N_EP} ({time.time()-t0:.0f}s)", flush=True)

    summary = {}
    for B in BATCHES:
        key = str(B)
        lap = np.array(res[key]["lap"])
        lapf = np.array(res[key]["lap_faithful"])
        spt = np.array(res[key]["split_tr"])
        csc = np.array(res[key]["casc"])
        summary[key] = {
            "batch_size": "all" if B is None else B,
            "label_prop_acc": round(float(lap.mean()), 2),
            "label_prop_std": round(float(lap.std(ddof=1)), 2),
            "label_prop_fnr": round(float(np.mean(res[key]["lap_fnr"])), 2),
            "laplacianshot_acc": round(float(lapf.mean()), 2),
            "laplacianshot_std": round(float(lapf.std(ddof=1)), 2),
            "laplacianshot_fnr": round(float(np.mean(res[key]["lap_faithful_fnr"])), 2),
            "split_tr_b070_acc": round(float(spt.mean()), 2),
            "split_tr_b070_std": round(float(spt.std(ddof=1)), 2),
            "split_tr_b070_fnr": round(float(np.mean(res[key]["split_tr_fnr"])), 2),
            "casc_b070_t090_nohf_acc": round(float(csc.mean()), 2),
            "casc_b070_t090_nohf_std": round(float(csc.std(ddof=1)), 2),
            "casc_b070_t090_nohf_fnr": round(float(np.mean(res[key]["casc_fnr"])), 2),
            "casc_fast_exit_pct": round(float(np.mean(res[key]["fast_exit"])), 2),
            "delta_split_minus_lap": round(float((spt - lapf).mean()), 2),
            "delta_casc_minus_lap": round(float((csc - lapf).mean()), 2),
        }
        print(f"  B={summary[key]['batch_size']!s:>4}  LapShot {lapf.mean():6.2f}  "
              f"Split_b070 {spt.mean():6.2f}  Casc {csc.mean():6.2f}  "
              f"dSplit {(spt-lapf).mean():+6.2f}  dCasc {(csc-lapf).mean():+6.2f}", flush=True)

    payload = {"date": DATE,
               "method": "Split-Fisher Trans (b=0.70) & Cascaded (b=0.70, tau=0.90, nohf) vs LaplacianShot",
               "protocol": {"episodes": N_EP, "k_shot": K_SHOT, "seed": SEED,
                            "alpha": ALPHA, "knn": KNN, "iters": ITERS,
                            "note": "each chunk labelled from support + that chunk only (B=1 sequential: 100 single queries/ep)"},
               "summary": summary,
               "per_episode": {k: res[k] for k in res},
               "runtime_seconds": round(time.time() - t0, 1)}
    p = OUT / "streaming_chunk_size_sensitivity.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OK] {p}")


if __name__ == "__main__":
    main()
