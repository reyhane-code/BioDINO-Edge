# -*- coding: utf-8 -*-
"""
Transductive Recalibration Validation Suite (reviewer response experiments).
================================================================================
Addresses four reviewer concerns on the soft-anchored transductive module:
  A. Paired statistical significance of Inductive vs. Transductive gains over
     the SAME 30 Monte Carlo episodes (paired t-test, Wilcoxon, sign test).
  B. One-factor-at-a-time sensitivity sweep: support_weight, conf_threshold,
     max_anchors (buffer capacity per class).
  C. Pseudo-label (anchor) purity vs. confidence threshold + coverage.
  D. Sequential streaming simulation with FIFO anchor buffer: online accuracy
     per chunk, buffer purity drift, and error accumulation over updates.

Protocol replicates pipeline/benchmark_engine.run_plantvillage_montecarlo
exactly (seed 42 + ep*17, stratified 5-shot splits, cached embeddings).
Outputs: transductive_validation_results.json (this directory).
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats as sstats
from sklearn.metrics import accuracy_score, f1_score

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in [str(_PROJECT_ROOT), str(_PROJECT_ROOT / "pipeline")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline.biodino_edge_pipeline import load_backbones  # noqa: E402
from pipeline.core_math import (  # noqa: E402
    S_CAL_DEFAULT, S_SPLIT_DEFAULT, apply_healthy_cost, cascade_route,
    fit_mahalanobis, fit_split_mahalanobis, score_mahalanobis,
)
from pipeline.data_engine import build_augmentation_pipeline, extract_norm_stats, find_healthy_indices  # noqa: E402

CACHE = _PROJECT_ROOT / "cache_artifacts" / "pv_novel_embeddings.pt"
PV_8V_CACHE = _PROJECT_ROOT / "cache_artifacts" / "pv_30ep_8view_support.pt"
OUT = Path(__file__).resolve().parent / "plantvillage_transductive_validation.json"
N_EPISODES = 30
SEED = 42
K_SHOT = 5
N_VIEWS = 8
SCALE = 20.0
W_LDA = 0.75
BETA_H = 0.70
TAU_CONF = 0.90
DEFAULTS = dict(support_weight=3, max_anchors=20, conf_threshold=0.70)


def build_or_load_8view_episodes():
    """Replicates run_cascade_b070_matched PV 8-view 30 episodes cleanly."""
    data = torch.load(CACHE, map_location="cpu", weights_only=False)
    bio = data["bio_feats"]
    dino = data["dino_feats"]
    labels = data["labels"].numpy()
    paths = data["paths"]
    text_protos = data["bio_text_protos"]
    class_names = data["novel_classes"]
    n_classes = len(class_names)
    healthy_idx = find_healthy_indices(class_names)
    class_indices = [np.where(labels == c)[0].tolist() for c in range(n_classes)]

    if PV_8V_CACHE.exists():
        ep_cache = torch.load(PV_8V_CACHE, map_location="cpu", weights_only=False)
        cached_eps = ep_cache["episodes"]
        print(f"  [cache] loaded {PV_8V_CACHE.name} ({len(cached_eps)} episodes)", flush=True)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = load_backbones(device)
        aug_bio = build_augmentation_pipeline(*extract_norm_stats(models.bioclip_transforms))
        aug_dino = build_augmentation_pipeline(models.dino_config["mean"], models.dino_config["std"])
        cached_eps = []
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
            cached_eps.append(dict(
                sup_idx=np.array(sup_idx, dtype=np.int64),
                qry_idx=np.array(qry_idx, dtype=np.int64),
                s_bio=torch.cat(bo), s_dino=torch.cat(do),
                s_y=np.repeat(labels[sup_idx], N_VIEWS),
            ))
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  [8v extract] ep {ep + 1}/{N_EPISODES}", flush=True)
        PV_8V_CACHE.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"episodes": cached_eps}, PV_8V_CACHE)
        print(f"  [cache] saved {PV_8V_CACHE.name}", flush=True)

    episodes = []
    for ep, c_ep in enumerate(cached_eps):
        qi = c_ep["qry_idx"]
        sb, sd, sy = c_ep["s_bio"], c_ep["s_dino"], c_ep["s_y"]
        qb, qd, qy = bio[qi], dino[qi], labels[qi]
        res = fit_split_mahalanobis(sb, sd, sy, qb, qd, text_protos, n_classes, **DEFAULTS)
        ind_adj = apply_healthy_cost(res["split_ind_prob"], healthy_idx, BETA_H)
        tr_adj = apply_healthy_cost(res["split_tr_prob"], healthy_idx, BETA_H)
        casc = cascade_route(res["t1_prob_raw"], res["split_tr_prob"], healthy_idx, n_classes,
                             beta_h=BETA_H, tau_conf=TAU_CONF, nohf=True)
        # Single-backbone ablations (with text prior weight 0.75/0.25 + beta_h=0.70 and raw visual)
        bio_ind_raw = W_LDA * res["bio_ind_prob"] + (1.0 - W_LDA) * res["text_prob"]
        bio_tr_raw = W_LDA * res["bio_tr_prob"] + (1.0 - W_LDA) * res["text_prob"]
        episodes.append(dict(
            ep=ep,
            s_bio=sb.numpy() if isinstance(sb, torch.Tensor) else np.asarray(sb),
            s_dino=sd.numpy() if isinstance(sd, torch.Tensor) else np.asarray(sd),
            s_y=sy,
            q_bio=qb.numpy(), q_dino=qd.numpy(), q_y=qy,
            text_protos=text_protos, text_prob=res["text_prob"],
            init_pred=res["split_ind_prob"].argmax(axis=-1),
            init_conf=torch.from_numpy(res["split_ind_prob"].max(axis=-1)),
            ind_prob=ind_adj, tr_prob=tr_adj, casc_prob=casc["casc_prob"],
            t1_prob_raw=res["t1_prob_raw"],
            fast_exit_pct=float(100.0 * casc["fast_mask"].mean()),
            bio_ind_prob=apply_healthy_cost(bio_ind_raw, healthy_idx, BETA_H),
            bio_tr_prob=apply_healthy_cost(bio_tr_raw, healthy_idx, BETA_H),
            dino_ind_prob=apply_healthy_cost(res["dino_ind_prob"], healthy_idx, BETA_H),
            dino_tr_prob=apply_healthy_cost(res["dino_tr_prob"], healthy_idx, BETA_H),
            n_classes=n_classes, healthy_idx=healthy_idx,
        ))
    return episodes, class_names


def select_anchors(pred, conf, n_classes, max_anchors, conf_threshold):
    """Mirrors core_math.refine_transductive anchor selection (top-k per class)."""
    sel = {}
    for c in range(n_classes):
        idx = np.where(pred == c)[0]
        if len(idx) == 0:
            continue
        cf = conf[idx]
        if conf_threshold is not None:
            keep = (cf >= conf_threshold).numpy()
            idx, cf = idx[keep], cf[keep]
        k = min(max_anchors, len(idx))
        if k > 0:
            top = torch.topk(cf, k).indices.numpy()
            sel[c] = idx[top]
    return sel


def run_transductive(ep, support_weight, max_anchors, conf_threshold):
    """Split-Fisher transductive refinement with beta_h=0.70 and s_split=0.02."""
    res = fit_split_mahalanobis(
        ep["s_bio"], ep["s_dino"], ep["s_y"], ep["q_bio"], ep["q_dino"],
        ep["text_protos"], ep["n_classes"],
        support_weight=support_weight, max_anchors=max_anchors,
        conf_threshold=conf_threshold, s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT,
        w_lda=W_LDA, scale=SCALE,
    )
    sel = select_anchors(ep["init_pred"], ep["init_conf"], ep["n_classes"],
                         max_anchors, conf_threshold)
    pred = apply_healthy_cost(res["split_tr_prob"], ep["healthy_idx"], BETA_H).argmax(-1)
    return pred, sel


def calc_fnr(pred, y, h_idx):
    dis = ~np.isin(y, h_idx)
    return float(100.0 * np.isin(pred, h_idx)[dis].sum() / dis.sum()) if dis.any() else 0.0


def paired_stats(ind, trans):
    ind, trans = np.asarray(ind, dtype=np.float64), np.asarray(trans, dtype=np.float64)
    diff = trans - ind
    n = len(diff)
    t, p_t = sstats.ttest_rel(trans, ind)
    try:
        w, p_w = sstats.wilcoxon(trans, ind)
    except ValueError:
        w, p_w = float("nan"), float("nan")
    wins, losses, ties = int((diff > 0).sum()), int((diff < 0).sum()), int((diff == 0).sum())
    p_sign = float(sstats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    sd = float(diff.std(ddof=1))
    ci = float(sstats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return dict(n_episodes=n, mean_inductive=float(ind.mean()), mean_transductive=float(trans.mean()),
                std_inductive=float(ind.std(ddof=0)), std_transductive=float(trans.std(ddof=0)),
                mean_gain_pp=float(diff.mean()), std_gain_pp=sd,
                ci95_gain_pp=[float(diff.mean() - ci), float(diff.mean() + ci)],
                paired_t=float(t), paired_p=float(p_t), wilcoxon_W=float(w), wilcoxon_p=float(p_w),
                sign_p=p_sign, wins=wins, losses=losses, ties=ties,
                cohens_dz=float(diff.mean() / sd) if sd > 0 else float("inf"))


def streaming_simulation(ep, stream_seed, conf_threshold, n_chunks=10,
                         support_weight=3, max_anchors=20):
    """FIFO anchor buffer over a sequential query stream using Split-Fisher."""
    C = ep["n_classes"]
    priors = np.full(C, 1.0 / float(C), dtype=np.float64)
    rng = np.random.RandomState(stream_seed)
    order = rng.permutation(len(ep["q_y"]))
    chunks = np.array_split(order, n_chunks)
    mb = fit_mahalanobis(ep["s_bio"], ep["s_y"], C, covariance="full", priors=priors)
    md = fit_mahalanobis(ep["s_dino"], ep["s_y"], C, covariance="full", priors=priors)
    buffers_b, buffers_d = {c: [] for c in range(C)}, {c: [] for c in range(C)}
    history, cum_wrong = [], 0

    def score_split(qb_arr, qd_arr, idx_arr=None):
        pb = torch.softmax(torch.from_numpy(score_mahalanobis(mb, qb_arr, S_SPLIT_DEFAULT)).float(), dim=-1).numpy()
        pd = torch.softmax(torch.from_numpy(score_mahalanobis(md, qd_arr, S_SPLIT_DEFAULT)).float(), dim=-1).numpy()
        txt = ep["text_prob"][idx_arr] if idx_arr is not None else ep["text_prob"]
        raw = W_LDA * (0.65 * pb + 0.35 * pd) + (1.0 - W_LDA) * txt
        adj = apply_healthy_cost(raw, ep["healthy_idx"], BETA_H)
        return raw, adj

    for t, chunk in enumerate(chunks):
        raw, adj = score_split(ep["q_bio"][chunk], ep["q_dino"][chunk], chunk)
        pred_raw = raw.argmax(axis=-1)
        conf_raw = raw.max(axis=-1)
        online_acc = float((adj.argmax(axis=-1) == ep["q_y"][chunk]).mean() * 100)
        admitted = wrong = 0
        for c in range(C):
            mask = (pred_raw == c) & (conf_raw >= conf_threshold)
            for i in chunk[mask]:
                buffers_b[c].append(int(i))
                buffers_d[c].append(int(i))
                admitted += 1
                if ep["q_y"][i] != c:
                    wrong += 1
                if len(buffers_b[c]) > max_anchors:
                    buffers_b[c].pop(0); buffers_d[c].pop(0)
        cum_wrong += wrong
        tot = sum(len(v) for v in buffers_b.values())
        bad = sum(1 for c, v in buffers_b.items() for i in v if ep["q_y"][i] != c)
        purity = 1.0 - bad / tot if tot else 1.0
        fb = [ep["s_bio"]] * support_weight + [ep["q_bio"][v] for v in buffers_b.values() if v]
        fd = [ep["s_dino"]] * support_weight + [ep["q_dino"][v] for v in buffers_d.values() if v]
        lb = [ep["s_y"]] * support_weight + [np.full(len(v), c) for c, v in buffers_b.items() if v]
        cb, cd, cy = np.concatenate(fb), np.concatenate(fd), np.concatenate(lb)
        mb = fit_mahalanobis(cb, cy, C, covariance="full", priors=priors)
        md = fit_mahalanobis(cd, cy, C, covariance="full", priors=priors)
        history.append(dict(chunk=t, online_acc_pct=online_acc, buffer_size=tot,
                            buffer_purity_pct=purity * 100, admitted=admitted,
                            admitted_wrong=wrong, cumulative_wrong=cum_wrong))
    _, final_adj = score_split(ep["q_bio"], ep["q_dino"])
    final_acc = float((final_adj.argmax(axis=-1) == ep["q_y"]).mean() * 100)
    return history, final_acc


def main():
    t0 = time.time()
    episodes, class_names = build_or_load_8view_episodes()
    print(f"[*] Loaded {len(episodes)} PV 8-view episodes ({len(episodes[0]['q_y'])} queries each) "
          f"in {time.time() - t0:.1f}s", flush=True)

    # ---- Part A: paired 30-episode comparison + Feature Ablation + McNemar ep=0 ----
    branch_names = ("split_ind", "split_tr", "casc", "bio512_ind", "bio512_tr", "dino384_ind", "dino384_tr")
    metrics = {b: {"acc": [], "f1": [], "fnr": []} for b in branch_names}
    purity, n_anch, fast_exits = [], [], []
    for ep in episodes:
        qy, hi = ep["q_y"], ep["healthy_idx"]
        probs_map = {
            "split_ind": ep["ind_prob"],
            "split_tr": ep["tr_prob"],
            "casc": ep["casc_prob"],
            "bio512_ind": ep["bio_ind_prob"],
            "bio512_tr": ep["bio_tr_prob"],
            "dino384_ind": ep["dino_ind_prob"],
            "dino384_tr": ep["dino_tr_prob"],
        }
        for b, pb in probs_map.items():
            pr = pb.argmax(-1)
            metrics[b]["acc"].append(float(accuracy_score(qy, pr) * 100))
            metrics[b]["f1"].append(float(f1_score(qy, pr, average="macro", zero_division=0) * 100))
            metrics[b]["fnr"].append(calc_fnr(pr, qy, hi))
        sel = select_anchors(ep["init_pred"], ep["init_conf"], ep["n_classes"],
                             DEFAULTS["max_anchors"], DEFAULTS["conf_threshold"])
        tot = sum(len(v) for v in sel.values())
        bad = sum(1 for c, v in sel.items() for i in v if qy[i] != c)
        purity.append(100.0 * (1 - bad / tot) if tot else 100.0)
        n_anch.append(tot / ep["n_classes"])
        fast_exits.append(ep["fast_exit_pct"])

    stats = paired_stats(metrics["split_ind"]["acc"], metrics["split_tr"]["acc"])
    stats_vs_bio = paired_stats(metrics["bio512_tr"]["acc"], metrics["split_tr"]["acc"])
    stats_vs_dino = paired_stats(metrics["dino384_tr"]["acc"], metrics["split_tr"]["acc"])
    ep0 = episodes[0]
    a0 = (ep0["ind_prob"].argmax(-1) == ep0["q_y"])
    b0 = (ep0["tr_prob"].argmax(-1) == ep0["q_y"])
    n10, n01 = int(np.sum(a0 & (~b0))), int(np.sum((~a0) & b0))
    disc = n10 + n01
    mcnemar_ep0 = dict(
        n01=n01, n10=n10, discordant=disc,
        chi2=float(((n01 - n10) ** 2) / disc) if disc else 0.0,
        p_exact=float(sstats.binomtest(min(n01, n10), disc, 0.5).pvalue) if disc else 1.0,
    )
    print("\n[A] PAIRED 30-EPISODE PV 8-VIEW SPLIT-FISHER INDUCTIVE vs TRANSDUCTIVE (b=0.70)", flush=True)
    print(f"    Ind: {stats['mean_inductive']:.2f}+/-{stats['std_inductive']:.2f}% | "
          f"Trans: {stats['mean_transductive']:.2f}+/-{stats['std_transductive']:.2f}% | "
          f"gain {stats['mean_gain_pp']:+.2f} pp (t p={stats['paired_p']:.2e}, W p={stats['wilcoxon_p']:.2e}, sign p={stats['sign_p']:.2e}, W/L/T={stats['wins']}/{stats['losses']}/{stats['ties']}, dz={stats['cohens_dz']:.2f})", flush=True)
    print(f"    ep0 McNemar Ind vs Trans: n01={n01} n10={n10} p={mcnemar_ep0['p_exact']:.2e}", flush=True)
    ablation_summary = {
        b: {
            k: dict(mean=float(np.mean(metrics[b][k])), std=float(np.std(metrics[b][k], ddof=0)))
            for k in ("acc", "f1", "fnr")
        }
        for b in branch_names
    }
    ablation_summary["casc"]["fast_exit_pct"] = dict(mean=float(np.mean(fast_exits)), std=float(np.std(fast_exits, ddof=0)))
    for b in branch_names:
        print(f"    {b:12s}: acc {ablation_summary[b]['acc']['mean']:.2f}+/-{ablation_summary[b]['acc']['std']:.2f}% | "
              f"F1 {ablation_summary[b]['f1']['mean']:.2f} | FNR {ablation_summary[b]['fnr']['mean']:.2f}%", flush=True)

    # ---- Part C: purity / coverage vs confidence threshold ----
    thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    purity_curve = {}
    for th in thresholds:
        pur, cov = [], []
        for ep in episodes:
            sel = select_anchors(ep["init_pred"], ep["init_conf"], ep["n_classes"], 20, th)
            tot = sum(len(v) for v in sel.values())
            bad = sum(1 for c, v in sel.items() for i in v if ep["q_y"][i] != c)
            pur.append(100.0 * (1 - bad / tot) if tot else 100.0)
            cov.append(100.0 * tot / len(ep["q_y"]))
        purity_curve[str(th)] = dict(purity_mean=float(np.mean(pur)), purity_std=float(np.std(pur)),
                                     coverage_mean_pct=float(np.mean(cov)))
    print("\n[C] ANCHOR PURITY / COVERAGE vs THRESHOLD", flush=True)
    for th, v in purity_curve.items():
        print(f"    tau={th}: purity {v['purity_mean']:.2f}% | coverage {v['coverage_mean_pct']:.2f}%", flush=True)

    # ---- Part B: OFAT sensitivity sweep (same 30 8-view episodes) ----
    sweep = {"support_weight": [1, 2, 3, 5, 10],
             "conf_threshold": [0.50, 0.60, 0.70, 0.80, 0.90],
             "max_anchors": [5, 10, 20, 40, 80]}
    sensitivity = {}
    for param, values in sweep.items():
        sensitivity[param] = {}
        for val in values:
            cfg = dict(DEFAULTS)
            cfg[param] = val
            accs, fnrs = [], []
            for ep in episodes:
                pred, _ = run_transductive(ep, **cfg)
                accs.append(accuracy_score(ep["q_y"], pred) * 100)
                fnrs.append(calc_fnr(pred, ep["q_y"], ep["healthy_idx"]))
            sensitivity[param][str(val)] = dict(
                mean_acc=float(np.mean(accs)), std_acc=float(np.std(accs, ddof=0)),
                mean_fnr=float(np.mean(fnrs)), std_fnr=float(np.std(fnrs, ddof=0)),
                per_episode=accs,
            )
            print(f"[B] {param}={val}: acc {np.mean(accs):.2f} +/- {np.std(accs, ddof=0):.2f} "
                  f"FNR {np.mean(fnrs):.2f}% ({time.time() - t0:.0f}s)", flush=True)

    # ---- Part D: sequential FIFO streaming ----
    streaming = {}
    for sseed in [42, 7, 2024]:
        streaming[str(sseed)] = {}
        for th in [0.70, 0.90]:
            hist, final_acc = streaming_simulation(episodes[0], sseed, th)
            streaming[str(sseed)][str(th)] = dict(chunks=hist, final_full_query_acc=final_acc)
            accs = [h["online_acc_pct"] for h in hist]
            purs = [h["buffer_purity_pct"] for h in hist]
            print(f"[D] stream seed={sseed} tau={th}: online acc {accs[0]:.2f}/{accs[-1]:.2f} | "
                  f"purity {purs[0]:.2f}/{purs[-1]:.2f} | final {final_acc:.2f} | wrong={hist[-1]['cumulative_wrong']}", flush=True)

    result = dict(
        date="2026-12-06",
        protocol=dict(seed=SEED, episodes=N_EPISODES, k_shot=K_SHOT, n_views=N_VIEWS,
                      scale=SCALE, w_lda=W_LDA, s_split=S_SPLIT_DEFAULT, beta_h=BETA_H,
                      tau_conf=TAU_CONF, nohf=True, defaults=DEFAULTS, cache=str(CACHE)),
        paired_30ep=dict(
            inductive_acc=metrics["split_ind"]["acc"], inductive_f1=metrics["split_ind"]["f1"],
            inductive_fnr=metrics["split_ind"]["fnr"],
            transductive_acc=metrics["split_tr"]["acc"], transductive_f1=metrics["split_tr"]["f1"],
            transductive_fnr=metrics["split_tr"]["fnr"],
            anchor_purity_pct=purity, anchors_per_class=n_anch,
            stats=stats, mcnemar_ep0=mcnemar_ep0,
            stats_split_tr_vs_bio512_tr=stats_vs_bio,
            stats_split_tr_vs_dino384_tr=stats_vs_dino,
        ),
        feature_ablation_30ep=ablation_summary,
        purity_vs_threshold=purity_curve,
        sensitivity=sensitivity,
        streaming=streaming,
        runtime_seconds=round(time.time() - t0, 1),
    )
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\n[SUCCESS] Results saved to {OUT} (total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()