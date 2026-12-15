# -*- coding: utf-8 -*-
"""LaplacianShot on PlantDoc: the dataset the paper actually deploys on.

Why this file exists. The 11-class PlantVillage comparison is a controlled
laboratory benchmark. The paper's claim is about field deployment, and the field
benchmark is PlantDoc. A reviewer will ask why the strongest transductive
baseline appears only on the laboratory dataset. This closes that gap.

Two regimes, mirroring Table 5 of the paper:
  27-way  all 27 classes, 5 support leaves/class from the training split,
          252 field queries (single run, the paper's stress-test protocol)
  5-way   50 Monte Carlo episodes over the test split

Both methods see the identical support set and the identical 896-D features.

Output: experiments/paper_rerun/results/plantdoc_5way_laplacianshot_baseline.json
"""
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "pipeline")):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantization_accuracy"))
from run_laplacianshot_faithful import laplacianshot  # noqa: E402
from core_math import (  # noqa: E402
    S_CAL_DEFAULT, S_SPLIT_DEFAULT, apply_healthy_cost, cascade_route,
    fit_split_mahalanobis,
)

OUT = Path(__file__).resolve().parent / "results"
PD_CACHE = ROOT / "cache_artifacts" / "pd_official_8view_embeddings.pt"
DATE = "2026-12-06"
SCALE, W_LDA, W_TEXT = 20.0, 0.75, 0.20
BETA_H, TAU_CONF = 0.70, 0.90
LAM = 2.0
N_EP_5WAY = 50
PD_HEALTHY_NAMES = {
    "Apple_leaf", "Bell_pepper_leaf", "Blueberry_leaf", "Cherry_leaf",
    "Peach_leaf", "Raspberry_leaf", "Soyabean_leaf", "Strawberry_leaf",
    "Tomato_leaf", "grape_leaf",
}


def eval_pair(sb, sd, sy, qb, qd, qy, tp, C, h_idx, w_sup=1, max_anc=2):
    sj = np.concatenate([sb, sd], axis=-1)
    qj = np.concatenate([qb, qd], axis=-1)
    p_lap = laplacianshot(sj, sy, qj, C, lam=LAM)
    sp = fit_split_mahalanobis(
        sb, sd, sy, qb, qd, tp, C, support_weight=w_sup, max_anchors=max_anc,
        conf_threshold=None, s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT,
        scale=SCALE, w_lda=W_LDA,
    )
    p_split = apply_healthy_cost(sp["split_tr_prob"], h_idx, BETA_H).argmax(-1)
    p_casc = cascade_route(sp["t1_prob_raw"], sp["split_tr_prob"], h_idx, C,
                           beta_h=BETA_H, tau_conf=TAU_CONF, nohf=True)["casc_prob"].argmax(-1)
    dis = ~np.isin(qy, h_idx)

    def m(p):
        return {
            "acc": float(100 * accuracy_score(qy, p)),
            "f1": float(100 * f1_score(qy, p, average="macro", zero_division=0)),
            "fnr": float(100 * np.isin(p, h_idx)[dis].sum() / dis.sum()) if dis.any() else 0.0,
        }

    return {"laplacianshot": m(p_lap), "split_tr_b070": m(p_split), "casc_b070_t090_nohf": m(p_casc)}


def paired_comp(a_list, b_list, name):
    a, b = np.asarray(a_list, dtype=np.float64), np.asarray(b_list, dtype=np.float64)
    d = b - a
    t_v, p_t = stats.ttest_rel(b, a)
    try:
        _, p_w = stats.wilcoxon(b, a)
    except ValueError:
        p_w = float("nan")
    w, l, tie = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    p_s = float(stats.binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    return {
        "pair": name, "mean_a": round(float(a.mean()), 2), "std_a": round(float(a.std(ddof=0)), 2),
        "mean_b": round(float(b.mean()), 2), "std_b": round(float(b.std(ddof=0)), 2),
        "delta_pp": round(float(d.mean()), 2), "paired_t": float(t_v), "paired_p": float(p_t),
        "wilcoxon_p": float(p_w), "sign_p": p_s, "wins": w, "losses": l, "ties": tie,
    }


def main():
    t0 = time.time()
    pd_cache = torch.load(PD_CACHE, map_location="cpu", weights_only=False)
    classes = pd_cache["classes"]; C = len(classes)
    tr_y = pd_cache["train_labels"].numpy()
    tr_bio8, tr_dino8 = pd_cache["train_bio_8view"].numpy(), pd_cache["train_dino_8view"].numpy()
    te_y = pd_cache["test_labels"].numpy()
    te_bio, te_dino = pd_cache["test_bio"].numpy(), pd_cache["test_dino"].numpy()
    tp = pd_cache["text_protos"]
    h_idx = [i for i, c in enumerate(classes) if c in PD_HEALTHY_NAMES]
    tr_idx_c = [np.where(tr_y == c)[0].tolist() for c in range(C)]
    te_idx_c = [np.where(te_y == c)[0].tolist() for c in range(C)]
    print(f"[PD Official] classes={C} train={len(tr_y)} test={len(te_y)}", flush=True)

    # ---- Fixed seed-42 pool for 27-way + 5-way fixed ----
    rng_pool = random.Random(42)
    si_fixed = []
    for c in range(C):
        sh = tr_idx_c[c].copy(); rng_pool.shuffle(sh); si_fixed.extend(sh[:5])
    si_fixed = np.array(si_fixed)
    sb27 = tr_bio8[si_fixed].reshape(-1, 512)
    sd27 = tr_dino8[si_fixed].reshape(-1, 384)
    sy27 = np.repeat(tr_y[si_fixed], 8)
    r27: Dict[str, Any] = eval_pair(sb27, sd27, sy27, te_bio, te_dino, te_y, tp, C, h_idx)
    r27["n_queries"] = int(len(te_y)); r27["n_classes"] = int(C)
    print(f"[27-way] Lap {r27['laplacianshot']['acc']:.2f} | Split_b070 {r27['split_tr_b070']['acc']:.2f} | "
          f"Casc_b070 {r27['casc_b070_t090_nohf']['acc']:.2f}", flush=True)

    # ---- 5-way 5-shot 50 episodes (Fixed & Fresh paired) ----
    rng_ep = random.Random(42); rng_fr = random.Random(42)
    ep_fix, ep_fr = [], []
    for _ in range(N_EP_5WAY):
        pick = rng_ep.sample(range(C), 5); remap = {c: i for i, c in enumerate(pick)}
        sub_h = [i for i, o in enumerate(pick) if classes[o] in PD_HEALTHY_NAMES]
        qi = np.concatenate([te_idx_c[o] for o in pick])
        qy_local = np.array([remap[int(v)] for v in te_y[qi]], dtype=np.int64)

        idx_f = si_fixed[np.isin(tr_y[si_fixed], pick)]
        sy_f = np.repeat(np.array([remap[int(v)] for v in tr_y[idx_f]], dtype=np.int64), 8)
        ep_fix.append(eval_pair(tr_bio8[idx_f].reshape(-1, 512), tr_dino8[idx_f].reshape(-1, 384),
                                sy_f, te_bio[qi], te_dino[qi], qy_local, tp[pick], 5, sub_h))

        si_r, sy_r = [], []
        for o in pick:
            sh = tr_idx_c[o].copy(); rng_fr.shuffle(sh); si_r.extend(sh[:5]); sy_r.extend([remap[o]] * 5)
        idx_r = np.array(si_r)
        sy_r8 = np.repeat(np.array(sy_r, dtype=np.int64), 8)
        ep_fr.append(eval_pair(tr_bio8[idx_r].reshape(-1, 512), tr_dino8[idx_r].reshape(-1, 384),
                               sy_r8, te_bio[qi], te_dino[qi], qy_local, tp[pick], 5, sub_h))

    def summarize_5w(recs):
        out: Dict[str, Any] = {m: {k: {"mean": round(float(np.mean([r[m][k] for r in recs])), 2),
                       "std": round(float(np.std([r[m][k] for r in recs], ddof=0)), 2)}
                   for k in ("acc", "f1", "fnr")}
               for m in ("laplacianshot", "split_tr_b070", "casc_b070_t090_nohf")}
        out["paired_split_vs_lap_acc"] = paired_comp([r["laplacianshot"]["acc"] for r in recs], [r["split_tr_b070"]["acc"] for r in recs], "split_tr_b070 vs laplacianshot (acc)")
        out["paired_casc_vs_lap_acc"] = paired_comp([r["laplacianshot"]["acc"] for r in recs], [r["casc_b070_t090_nohf"]["acc"] for r in recs], "casc_b070_t090_nohf vs laplacianshot (acc)")
        out["paired_casc_vs_lap_fnr"] = paired_comp([r["laplacianshot"]["fnr"] for r in recs], [r["casc_b070_t090_nohf"]["fnr"] for r in recs], "casc_b070_t090_nohf vs laplacianshot (fnr)")
        return out

    r5_fix = summarize_5w(ep_fix)
    r5_fr = summarize_5w(ep_fr)
    print(f"[5-way Fresh] Lap {r5_fr['laplacianshot']['acc']['mean']:.2f} | Split_b070 {r5_fr['split_tr_b070']['acc']['mean']:.2f} "
          f"({r5_fr['paired_split_vs_lap_acc']['delta_pp']:+.2f} pp, sign p={r5_fr['paired_split_vs_lap_acc']['sign_p']:.2e}) | "
          f"Casc {r5_fr['casc_b070_t090_nohf']['acc']['mean']:.2f} ({r5_fr['paired_casc_vs_lap_acc']['delta_pp']:+.2f} pp)", flush=True)

    payload = {
        "date": DATE, "dataset": "plantdoc-official", "lambda": LAM, "episodes": N_EP_5WAY,
        "regime_27way": r27, "regime_5way_fresh": r5_fr, "regime_5way_fixed": r5_fix,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    pth = OUT / "plantdoc_5way_laplacianshot_baseline.json"
    pth.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] {pth}", flush=True)


if __name__ == "__main__":
    main()
