# -*- coding: utf-8 -*-
"""
Audit Script 1: McNemar & Sign Tests (#2/#4), Brier Score (#5), and PlantDoc 246-Leaf Dedup (#8).
==================================================================================================
Produces verifiable JSON artifacts for three previously unscripted/missing claims:
  1. Instance-level McNemar test on the canonical 9,330-query PlantVillage run (inductive vs
     transductive) + exact Binomial Sign Tests for PV 30-ep and PlantDoc 50-ep.
  2. Multiclass Brier Score across all PlantVillage and PlantDoc calibration tiers matching
     Table tab:calibration_metrics (using the exact run_routing_validation.py protocol).
  3. Exact PlantDoc 27-way evaluation after removing the 6 MD5-duplicate test queries from the
     252-query test split (evaluating the exact 246 sanitized queries).

Output: experiments/paper_rerun/results/mcnemar_brier_dedup_audit_2026-11-30.json
"""

import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats as sstats
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "pipeline")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.biodino_edge_pipeline import (  # noqa: E402
    build_text_prototypes,
    extract_support_features,
    load_backbones,
)
from pipeline.core_math import (  # noqa: E402
    calculate_shannon_confidence,
    compute_class_prototypes,
    compute_fisher_ensemble_probs,
    fit_fisher_lda,
    refine_transductive,
)
from pipeline.data_engine import (  # noqa: E402
    load_plantdoc,
    load_plantvillage,
)
from pipeline.taxonomic_prompts import PLANTDOC_TAXONOMIC_PROMPTS  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "results" / "mcnemar_brier_dedup_audit_2026-11-30.json"
PV_CACHE = ROOT / "cache_artifacts" / "pv_novel_embeddings.pt"
PD_CACHE = ROOT / "cache_artifacts" / "pd_all_8view_embeddings.pt"
MANIFEST_CSV = Path(__file__).resolve().parent / "plantdoc_split_manifest.csv"
ROUTING_JSON = ROOT / "experiments" / "routing_calibration_validation" / "routing_validation_results.json"
TRANS_VAL_JSON = ROOT / "experiments" / "transductive_validation" / "transductive_validation_results.json"
PD_CONS_JSON = Path(__file__).resolve().parent / "results" / "plantdoc_consistent_2026-11-23.json"
PD_5WAY_JSON = Path(__file__).resolve().parent / "results" / "plantdoc_5way_50ep_2026-11-29.json"

SEED = 42
K_SHOT = 5
SCALE = 20.0
W_LDA = 0.75
W_TEXT = 0.20
W_BASE = 0.65
TAU = 0.35


def multiclass_brier(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    """Standard multiclass Brier score: mean_i sum_c (p_{i,c} - 1{y_i=c})^2."""
    onehot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs.astype(np.float64) - onehot) ** 2, axis=-1)))


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact and chi-square McNemar test comparing two classifiers on identical queries."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n11 = int(np.sum(a & b))
    n00 = int(np.sum((~a) & (~b)))
    n10 = int(np.sum(a & (~b)))   # A right, B wrong
    n01 = int(np.sum((~a) & b))   # A wrong, B right
    discordant = n01 + n10
    chi2_uncorr = float(((n01 - n10) ** 2) / discordant) if discordant > 0 else 0.0
    chi2_edwards = float(((abs(n01 - n10) - 1.0) ** 2) / discordant) if discordant > 0 else 0.0
    p_chi2_uncorr = float(sstats.chi2.sf(chi2_uncorr, df=1))
    p_chi2_edwards = float(sstats.chi2.sf(chi2_edwards, df=1))
    p_exact = float(sstats.binomtest(min(n01, n10), discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "n_queries": int(len(a)),
        "both_correct_n11": n11,
        "both_wrong_n00": n00,
        "a_right_b_wrong_n10": n10,
        "a_wrong_b_right_n01": n01,
        "discordant": discordant,
        "chi2_uncorrected": chi2_uncorr,
        "p_chi2_uncorrected": p_chi2_uncorr,
        "chi2_edwards": chi2_edwards,
        "p_chi2_edwards": p_chi2_edwards,
        "p_exact_binomial": p_exact,
    }


def run_pv_mcnemar_and_brier(models, device: torch.device) -> dict:
    """Reproduces canonical PV 8-view run (seed=42) for McNemar + Brier audit."""
    data = torch.load(PV_CACHE, map_location="cpu", weights_only=False)
    bio, dino = data["bio_feats"], data["dino_feats"]
    labels = data["labels"].numpy()
    paths = data["paths"]
    class_names = data["novel_classes"]
    text_protos = data["bio_text_protos"]
    n_classes = len(class_names)
    path_to_idx = {os.path.basename(p): i for i, p in enumerate(paths)}

    # Canonical single run matching compute_canonical_single_run.py / run_routing_validation.py
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    support_samples, query_samples, _, _ = load_plantvillage(ROOT / "plantvillage", k_shot=K_SHOT, seed=SEED)
    qi = [path_to_idx[os.path.basename(p)] for p, _ in query_samples]
    s_bio, s_dino, s_y_t = extract_support_features(support_samples, models, device=device)
    s_bio, s_dino, s_y_t = s_bio.cpu(), s_dino.cpu(), s_y_t.cpu()
    s_x = torch.cat([s_bio, s_dino], dim=-1).numpy()
    s_y = s_y_t.numpy()

    q_bio, q_dino = bio[qi], dino[qi]
    q_y = labels[qi]
    q_t = torch.cat([q_bio, q_dino], dim=-1)

    # Tier-1
    dino_proto = compute_class_prototypes(s_dino, s_y_t, n_classes)
    t1_logits = SCALE * (q_dino @ dino_proto.t())
    t1_prob = F.softmax(t1_logits, dim=-1)

    # Tier-2 Inductive
    W, b, _ = fit_fisher_lda(s_x, s_y, device="cpu")
    ind_prob, _, text_prob = compute_fisher_ensemble_probs(
        fisher_weights=W, fisher_biases=b, joint_features=q_t,
        bioclip_features=q_bio, text_prototypes=text_protos,
        scale=SCALE, w_lda=W_LDA, device="cpu",
    )
    ind_pred = ind_prob.argmax(dim=-1).numpy()

    # Tier-2 Transductive
    ref_pred, ref_prob, _ = refine_transductive(
        support_features=s_x, support_labels=s_y, query_features=q_t,
        initial_preds=ind_pred, confidences=ind_prob.max(dim=-1).values,
        text_prob=text_prob, n_classes=n_classes, support_weight=3,
        max_anchors=20, conf_threshold=0.70, device="cpu", w_lda=W_LDA,
    )

    # McNemar: inductive vs transductive
    mcnemar = mcnemar_test(ind_pred == q_y, ref_pred == q_y)

    # Temperature scaling split matching run_routing_validation.py (lines 291-297)
    rng_cal = np.random.RandomState(SEED)
    cal_mask = np.zeros(len(q_y), dtype=bool)
    for c in range(n_classes):
        idx = np.where(q_y == c)[0]
        rng_cal.shuffle(idx)
        cal_mask[idx[: len(idx) // 2]] = True
    test_mask = ~cal_mask

    from scipy.optimize import minimize_scalar
    yt = torch.as_tensor(q_y, dtype=torch.long)

    def fit_temp(logits):
        def nll(T):
            p = F.softmax(logits / T, dim=-1)[cal_mask]
            return F.nll_loss(torch.log(p + 1e-12), yt[cal_mask]).item()
        return float(minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x)

    T1_cal = fit_temp(t1_logits)
    t1_ts_prob = F.softmax(t1_logits / T1_cal, dim=-1)
    ref_T05_prob = F.softmax(torch.log(ref_prob + 1e-12) / 0.50, dim=-1)

    brier = {
        "tier1_raw": multiclass_brier(t1_prob.numpy(), q_y, n_classes),
        "tier1_ts_heldout": multiclass_brier(t1_ts_prob.numpy()[test_mask], q_y[test_mask], n_classes),
        "tier1_ts_full": multiclass_brier(t1_ts_prob.numpy(), q_y, n_classes),
        "tier1_T_fitted": T1_cal,
        "tier2_inductive": multiclass_brier(ind_prob.numpy(), q_y, n_classes),
        "tier2_refined_raw": multiclass_brier(ref_prob.numpy(), q_y, n_classes),
        "tier2_refined_T0.50_full": multiclass_brier(ref_T05_prob.numpy(), q_y, n_classes),
        "tier2_refined_T0.50_heldout": multiclass_brier(ref_T05_prob.numpy()[test_mask], q_y[test_mask], n_classes),
    }

    # Exact Binomial Sign tests from saved paired episodic artifacts
    tv = json.loads(TRANS_VAL_JSON.read_text(encoding="utf-8"))
    pv_diff = np.array(tv["paired_30ep"]["transductive_acc"]) - np.array(tv["paired_30ep"]["inductive_acc"])
    pv_wins = int((pv_diff > 0).sum())
    pv_losses = int((pv_diff < 0).sum())
    pv_sign_p = float(sstats.binomtest(pv_wins, pv_wins + pv_losses, 0.5).pvalue)

    pd_cons = json.loads(PD_CONS_JSON.read_text(encoding="utf-8"))
    pd_wins = int(pd_cons["5way"]["wins"])
    pd_losses = int(pd_cons["5way"]["losses"])
    pd_sign_p = float(sstats.binomtest(pd_wins, pd_wins + pd_losses, 0.5).pvalue)

    return {
        "canonical_ind_acc": float(accuracy_score(q_y, ind_pred) * 100.0),
        "canonical_trans_acc": float(accuracy_score(q_y, ref_pred) * 100.0),
        "mcnemar_ind_vs_trans": mcnemar,
        "binomial_sign_tests": {
            "pv_30ep": {"wins": pv_wins, "losses": pv_losses, "ties": int((pv_diff == 0).sum()), "p_value": pv_sign_p},
            "pd_50ep_consistent": {"wins": pd_wins, "losses": pd_losses, "ties": int(50 - pd_wins - pd_losses), "p_value": pd_sign_p},
        },
        "brier_plantvillage": brier,
    }


def run_plantdoc_5way_brier() -> dict:
    """Computes multiclass Brier Score on PlantDoc 5-way 5-shot (50 episodes) matching tab:calibration_metrics."""
    pd_cache = torch.load(PD_CACHE, map_location="cpu", weights_only=False)
    classes = pd_cache["classes"]
    C_total = len(classes)
    tr_y = pd_cache["train_labels"].numpy()
    tr_bio8 = pd_cache["train_bio_8view"]
    tr_dino8 = pd_cache["train_dino_8view"]
    te_y = pd_cache["test_labels"].numpy()
    te_bio = pd_cache["test_bio"]
    te_dino = pd_cache["test_dino"]
    text_protos = pd_cache["text_protos"]

    tr_idx_by_c = [np.where(tr_y == c)[0].tolist() for c in range(C_total)]
    te_idx_by_c = [np.where(te_y == c)[0].tolist() for c in range(C_total)]

    rng_pool = random.Random(SEED)
    si_fixed = []
    for c in range(C_total):
        sh = tr_idx_by_c[c].copy()
        rng_pool.shuffle(sh)
        si_fixed.extend(sh[:K_SHOT])
    si_fixed_np = np.array(si_fixed)

    def eval_protocol(fresh: bool) -> dict:
        rng = random.Random(SEED)
        rng_sup = random.Random(SEED)
        briers = defaultdict(list)
        for _ in range(50):
            sampled = rng.sample(range(C_total), 5)
            cmap = {orig: loc for loc, orig in enumerate(sampled)}
            qi = np.concatenate([te_idx_by_c[o] for o in sampled])
            qy = np.array([cmap[v] for v in te_y[qi]], dtype=np.int64)
            qb, qd = te_bio[qi], te_dino[qi]
            tp = text_protos[sampled]

            if fresh:
                si_ep, sy_ep = [], []
                for o in sampled:
                    sh = tr_idx_by_c[o].copy()
                    rng_sup.shuffle(sh)
                    si_ep.extend(sh[:K_SHOT])
                    sy_ep.extend([cmap[o]] * K_SHOT)
                idx_s = np.array(si_ep)
                sy = torch.repeat_interleave(torch.tensor(sy_ep, dtype=torch.long), 8)
            else:
                mask = np.isin(tr_y[si_fixed_np], sampled)
                idx_s = si_fixed_np[mask]
                sy = torch.repeat_interleave(
                    torch.tensor([cmap[int(v)] for v in tr_y[idx_s]], dtype=torch.long), 8
                )

            sb = tr_bio8[idx_s].reshape(-1, 512)
            sd = tr_dino8[idx_s].reshape(-1, 384)
            sj = torch.cat([sb, sd], dim=-1).numpy()
            sy_np = sy.numpy()
            qj = torch.cat([qb, qd], dim=-1)

            dp = compute_class_prototypes(sd, sy, 5)
            bp = F.normalize((1.0 - W_TEXT) * compute_class_prototypes(sb, sy, 5) + W_TEXT * tp, dim=-1)
            dl = SCALE * (qd @ dp.t())
            bl = SCALE * (qb @ bp.t())
            blend_prob = F.softmax(W_BASE * bl + (1.0 - W_BASE) * dl, dim=-1).numpy()
            briers["static_blend"].append(multiclass_brier(blend_prob, qy, 5))

            W, b, _ = fit_fisher_lda(sj, sy_np, device="cpu")
            ind_prob, _, text_prob = compute_fisher_ensemble_probs(
                fisher_weights=W, fisher_biases=b, joint_features=qj,
                bioclip_features=qb, text_prototypes=tp, scale=SCALE, w_lda=W_LDA, device="cpu",
            )
            ind_pred = ind_prob.argmax(dim=-1).numpy()
            briers["fisher_inductive"].append(multiclass_brier(ind_prob.numpy(), qy, 5))

            t1_prob = F.softmax(dl, dim=-1)
            fast_mask = (calculate_shannon_confidence(t1_prob, 5) >= TAU).numpy()

            for w_sup in (1, 2):
                _, tr_prob, _ = refine_transductive(
                    support_features=sj, support_labels=sy_np, query_features=qj,
                    initial_preds=ind_pred, confidences=ind_prob.max(dim=-1).values,
                    text_prob=text_prob, n_classes=5, support_weight=w_sup,
                    max_anchors=2, conf_threshold=None, device="cpu", w_lda=W_LDA,
                )
                briers[f"fisher_trans_w{w_sup}"].append(multiclass_brier(tr_prob.numpy(), qy, 5))
                if w_sup == 1:
                    casc_prob = tr_prob.clone()
                    casc_prob[fast_mask] = t1_prob[fast_mask]
                    briers["cascaded_w1"].append(multiclass_brier(casc_prob.numpy(), qy, 5))

        return {
            m: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=0))}
            for m, v in briers.items()
        }

    return {
        "fixed_seed42_pool": eval_protocol(fresh=False),
        "fresh_support_draw": eval_protocol(fresh=True),
    }


def run_plantdoc_dedup_audit(models, device: torch.device) -> dict:
    """Reproduces the exact 27-way PlantDoc single run (seed=42) and evaluates on 246 non-duplicate leaves."""
    rows = list(csv.DictReader(open(MANIFEST_CSV, encoding="utf-8")))
    train_md5s = {r["md5"]: (r["class"], r["relative_path"]) for r in rows if r["split"] == "train"}
    test_dups = {r["relative_path"]: r["md5"] for r in rows if r["split"] == "test" and r["md5"] in train_md5s}

    # Exact canonical seed=42 single run matching biodino_edge_pipeline.py
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    sup, qry, classes, prompts = load_plantdoc(ROOT / "plantdoc", k_shot=K_SHOT, seed=SEED)
    C = len(classes)

    # Verify zero overlap between 135 support leaves and 6 test duplicate MD5s
    sup_rel = [str(Path(p).relative_to(ROOT / "plantdoc")) for p, _ in sup]
    manifest_md5_by_rel = {r["relative_path"]: r["md5"] for r in rows}
    sup_md5s = {manifest_md5_by_rel[rel] for rel in sup_rel}
    dup_in_support = [rel for rel, md5 in test_dups.items() if md5 in sup_md5s]

    # Identify sanitized query mask (246 out of 252)
    qry_rel = [str(Path(p).relative_to(ROOT / "plantdoc")) for p, _ in qry]
    keep_mask = np.array([rel not in test_dups for rel in qry_rel], dtype=bool)
    assert int(keep_mask.sum()) == 246, f"Expected 246 clean queries, got {keep_mask.sum()}"

    s_bio, s_dino, s_y_t = extract_support_features(sup, models, device=device)
    s_bio, s_dino, s_y_t = s_bio.cpu(), s_dino.cpu(), s_y_t.cpu()
    text_protos = build_text_prototypes(classes, prompts, models.bioclip_model, models.tokenizer, device=device).cpu()

    q_bio_list, q_dino_list = [], []
    with torch.no_grad():
        for i in range(0, len(qry), 64):
            imgs = [Image.open(p).convert("RGB") for p, _ in qry[i:i + 64]]
            b_in = torch.stack([models.bioclip_transforms(im) for im in imgs]).to(device)
            d_in = torch.stack([models.dino_transforms(im) for im in imgs]).to(device)
            q_bio_list.append(F.normalize(models.bioclip_model.encode_image(b_in).float(), dim=-1).cpu())
            q_dino_list.append(F.normalize(models.dino_model(d_in).float(), dim=-1).cpu())
    q_bio = torch.cat(q_bio_list, dim=0)
    q_dino = torch.cat(q_dino_list, dim=0)
    q_y = np.array([y for _, y in qry], dtype=np.int64)

    def eval_subset(qb, qd, qy_sub):
        dp = compute_class_prototypes(s_dino, s_y_t, C)
        bp = F.normalize((1.0 - W_TEXT) * compute_class_prototypes(s_bio, s_y_t, C) + W_TEXT * text_protos, dim=-1)
        dl = SCALE * (qd @ dp.t())
        bl = SCALE * (qb @ bp.t())
        blend_pred = (W_BASE * bl + (1.0 - W_BASE) * dl).argmax(dim=-1).numpy()

        sj = torch.cat([s_bio, s_dino], dim=-1).numpy()
        sy_np = s_y_t.numpy()
        qj = torch.cat([qb, qd], dim=-1)
        W, b, _ = fit_fisher_lda(sj, sy_np, device="cpu")
        ind_prob, _, text_prob = compute_fisher_ensemble_probs(
            fisher_weights=W, fisher_biases=b, joint_features=qj,
            bioclip_features=qb, text_prototypes=text_protos,
            scale=SCALE, w_lda=W_LDA, device="cpu",
        )
        ind_pred = ind_prob.argmax(dim=-1).numpy()
        tr_pred, _, _ = refine_transductive(
            support_features=sj, support_labels=sy_np, query_features=qj,
            initial_preds=ind_pred, confidences=ind_prob.max(dim=-1).values,
            text_prob=text_prob, n_classes=C, support_weight=1, max_anchors=2,
            conf_threshold=None, device="cpu", w_lda=W_LDA,
        )
        return {
            "n_queries": int(len(qy_sub)),
            "static_blend_acc": float(accuracy_score(qy_sub, blend_pred) * 100.0),
            "static_blend_correct": int((blend_pred == qy_sub).sum()),
            "fisher_inductive_acc": float(accuracy_score(qy_sub, ind_pred) * 100.0),
            "fisher_inductive_correct": int((ind_pred == qy_sub).sum()),
            "fisher_transductive_acc": float(accuracy_score(qy_sub, tr_pred) * 100.0),
            "fisher_transductive_correct": int((tr_pred == qy_sub).sum()),
            "fisher_transductive_f1": float(f1_score(qy_sub, tr_pred, average="macro", zero_division=0) * 100.0),
        }

    res_252 = eval_subset(q_bio, q_dino, q_y)
    res_246 = eval_subset(q_bio[keep_mask], q_dino[keep_mask], q_y[keep_mask])

    return {
        "n_test_duplicates": len(test_dups),
        "duplicate_paths": sorted(list(test_dups.keys())),
        "duplicates_in_135_support": dup_in_support,
        "full_252": res_252,
        "sanitized_246": res_246,
        "delta_transductive_pp": float(res_246["fisher_transductive_acc"] - res_252["fisher_transductive_acc"]),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}", flush=True)
    models = load_backbones(device)

    pv_audit = run_pv_mcnemar_and_brier(models, device)
    print(f"[1] PV McNemar chi2_uncorr={pv_audit['mcnemar_ind_vs_trans']['chi2_uncorrected']:.2f} "
          f"chi2_edwards={pv_audit['mcnemar_ind_vs_trans']['chi2_edwards']:.2f} "
          f"p={pv_audit['mcnemar_ind_vs_trans']['p_exact_binomial']:.3e}", flush=True)
    print(f"[1] PV Brier: {json.dumps(pv_audit['brier_plantvillage'], indent=2)}", flush=True)

    pd_5way_brier = run_plantdoc_5way_brier()
    print(f"[2] PD 5-way Brier (fixed): {json.dumps(pd_5way_brier['fixed_seed42_pool'])}", flush=True)

    pd_dedup = run_plantdoc_dedup_audit(models, device)
    print(f"[3] PD Dedup: 252 trans={pd_dedup['full_252']['fisher_transductive_acc']:.2f}% -> "
          f"246 trans={pd_dedup['sanitized_246']['fisher_transductive_acc']:.2f}% "
          f"(delta={pd_dedup['delta_transductive_pp']:+.2f} pp)", flush=True)

    payload = {
        "date": "2026-11-30",
        "plantvillage_mcnemar_sign_brier": pv_audit,
        "plantdoc_5way_brier": pd_5way_brier,
        "plantdoc_27way_dedup_seed42": pd_dedup,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
