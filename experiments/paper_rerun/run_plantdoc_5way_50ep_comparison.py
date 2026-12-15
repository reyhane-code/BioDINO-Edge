# -*- coding: utf-8 -*-
"""
PlantDoc 5-Way & 11-Way 5-Shot (50 Monte Carlo Episodes) Evaluation.
================================================================================
Uses the cached 8-view PlantDoc embeddings (cache_artifacts/pd_all_8view_embeddings.pt)
and shared helpers from run_static_blend_and_plantdoc_50ep.py to compare:
  - Static Blend (0.65 * bio_logits + 0.35 * dino_logits)
  - Fisher + LW (Inductive)
  - Fisher + LW (Transductive, w_sup=1 and w_sup=2)
  - Cascaded Edge (Tier-1 tau=0.35 -> Tier-2 Transductive)
  - Text-only, DINOv2-only, BioCLIP-only

Evaluates both:
  1. Fixed seed-42 support pool (matching pipeline/benchmark_engine.py)
  2. Fresh support draw per episode (resampling K=5 support leaves/class/episode)

Outputs:
  - experiments/paper_rerun/results/plantdoc_5way_11way_50ep_2026-11-29.json
  - experiments/paper_rerun/results/plantdoc_5way_11way_50ep_summary_2026-11-29.md
"""

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(HERE), str(ROOT), str(ROOT / "pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline.core_math import (  # noqa: E402
    calculate_shannon_confidence,
    compute_class_prototypes,
    compute_fisher_ensemble_probs,
    fit_fisher_lda,
    refine_transductive,
)
from run_plantdoc_27way_30seed_and_cropguided import (  # noqa: E402
    K_SHOT,
    N_VIEWS,
    PD_CACHE,
    PD_HEALTHY_NAMES,
    SCALE,
    SEED,
    TAU,
    W_BASE,
    W_LDA,
    W_TEXT,
    eval_metrics,
    paired_stats,
    species_of,
)

OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fmt_ms(d: Optional[Dict]) -> str:
    if d is None:
        return "—"
    return f"{d['mean']:.2f} ± {d['std']:.2f}"


def paired_comparison(ep_records: List[Dict], method_a: str, method_b: str, metric: str = "acc") -> Dict:
    a = np.array([e[method_a][metric] for e in ep_records], dtype=np.float64)
    b = np.array([e[method_b][metric] for e in ep_records], dtype=np.float64)
    return paired_stats(a, b, f"{method_b} minus {method_a} ({metric})")


def summarize_episodes(ep_records: List[Dict[str, Dict[str, Optional[float]]]]) -> Dict:
    methods = list(ep_records[0].keys())
    metrics = list(ep_records[0][methods[0]].keys())
    summary = {}
    for m in methods:
        summary[m] = {}
        for k in metrics:
            vals = np.array([e[m][k] for e in ep_records if e[m].get(k) is not None], dtype=np.float64)
            if len(vals) == 0:
                summary[m][k] = None
                continue
            mean = float(vals.mean())
            std_pop = float(vals.std(ddof=0))
            ci95 = float(1.96 * std_pop / np.sqrt(len(vals)))
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            summary[m][k] = {
                "mean": mean, "std": std_pop, "ci95": [mean - ci95, mean + ci95],
                "min": float(vals.min()), "max": float(vals.max()),
                "median": float(med), "iqr": float(q75 - q25), "n": int(len(vals)),
            }
    return {"n_episodes": len(ep_records), "summary": summary}


def run_methods_on_split(
    s_bio, s_dino, s_y, q_bio, q_dino, q_y, text_protos, n_classes,
    healthy_idx, species_arr, support_weight=2, max_anchors=2, conf_threshold=None,
    include_extras=True,
):
    dino_proto = compute_class_prototypes(s_dino, s_y, n_classes)
    bio_vis = compute_class_prototypes(s_bio, s_y, n_classes)
    bio_proto = F.normalize((1.0 - W_TEXT) * bio_vis + W_TEXT * text_protos, dim=-1)
    dl = SCALE * (q_dino @ dino_proto.t())
    bl = SCALE * (q_bio @ bio_proto.t())
    blend_probs = F.softmax(W_BASE * bl + (1.0 - W_BASE) * dl, dim=-1).numpy()
    blend_pred = blend_probs.argmax(axis=-1)

    sj = torch.cat([s_bio, s_dino], dim=-1).numpy()
    sy_np = s_y.numpy()
    qj = torch.cat([q_bio, q_dino], dim=-1)
    W, b, _ = fit_fisher_lda(sj, sy_np, device="cpu")
    ind_prob, _, text_prob = compute_fisher_ensemble_probs(
        fisher_weights=W, fisher_biases=b, joint_features=qj,
        bioclip_features=q_bio, text_prototypes=text_protos,
        scale=SCALE, w_lda=W_LDA, device="cpu",
    )
    ind_pred = ind_prob.argmax(dim=-1).numpy()
    tr_pred, tr_prob, _ = refine_transductive(
        support_features=sj, support_labels=sy_np, query_features=qj,
        initial_preds=ind_pred, confidences=ind_prob.max(dim=-1).values,
        text_prob=text_prob, n_classes=n_classes, support_weight=support_weight,
        max_anchors=max_anchors, conf_threshold=conf_threshold, device="cpu", w_lda=W_LDA,
    )
    out = {
        "static_blend": eval_metrics(blend_pred, blend_probs, q_y, healthy_idx, species_arr, n_classes),
        "fisher_inductive": eval_metrics(ind_pred, ind_prob.numpy(), q_y, healthy_idx, species_arr, n_classes),
        "fisher_transductive": eval_metrics(tr_pred, tr_prob.numpy(), q_y, healthy_idx, species_arr, n_classes),
    }
    if include_extras:
        tl = SCALE * (q_bio @ text_protos.t())
        t1_prob = F.softmax(dl, dim=-1)
        fast_mask = (calculate_shannon_confidence(t1_prob, n_classes) >= TAU).numpy()
        casc_prob = tr_prob.clone()
        casc_prob[fast_mask] = t1_prob[fast_mask]
        out["text_only"] = eval_metrics(tl.argmax(-1).numpy(), F.softmax(tl, dim=-1).numpy(), q_y, healthy_idx, species_arr, n_classes)
        out["dino_only"] = eval_metrics(dl.argmax(-1).numpy(), t1_prob.numpy(), q_y, healthy_idx, species_arr, n_classes)
        out["bio_only"] = eval_metrics(bl.argmax(-1).numpy(), F.softmax(bl, dim=-1).numpy(), q_y, healthy_idx, species_arr, n_classes)
        out["cascaded_edge"] = eval_metrics(casc_prob.argmax(-1).numpy(), casc_prob.numpy(), q_y, healthy_idx, species_arr, n_classes)
        out["cascaded_edge"]["fast_exit_pct"] = float(100.0 * fast_mask.mean())
    return out


def eval_nway_plantdoc(pd_cache: Dict, n_way: int, n_episodes: int = 50) -> Dict:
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

    rng_fixed = random.Random(SEED)
    rng_fresh = random.Random(SEED)

    recs: Dict[str, List[Dict[str, Any]]] = {"fixed_w1": [], "fixed_w2": [], "fresh_w1": [], "fresh_w2": []}
    for _ in range(n_episodes):
        sampled = rng_fixed.sample(range(C_total), n_way)
        cmap = {orig: loc for loc, orig in enumerate(sampled)}
        sub_classes = [classes[o] for o in sampled]
        sub_healthy = [i for i, c in enumerate(sub_classes) if c in PD_HEALTHY_NAMES]
        sub_species = np.array([species_of(c) for c in sub_classes])

        qi = np.concatenate([te_idx_by_c[o] for o in sampled])
        qy = np.array([cmap[v] for v in te_y[qi]], dtype=np.int64)

        # Fixed pool
        mask_fixed = np.isin(tr_y[si_fixed_np], sampled)
        idx_fixed = si_fixed_np[mask_fixed]
        sy_fixed = torch.repeat_interleave(
            torch.tensor([cmap[int(v)] for v in tr_y[idx_fixed]], dtype=torch.long), N_VIEWS
        )
        sb_fix = tr_bio8[idx_fixed].reshape(-1, 512)
        sd_fix = tr_dino8[idx_fixed].reshape(-1, 384)

        for key, w_sup in (("fixed_w1", 1), ("fixed_w2", 2)):
            recs[key].append(run_methods_on_split(
                s_bio=sb_fix, s_dino=sd_fix, s_y=sy_fixed,
                q_bio=te_bio[qi], q_dino=te_dino[qi], q_y=qy,
                text_protos=text_protos[sampled], n_classes=n_way,
                healthy_idx=sub_healthy, species_arr=sub_species,
                support_weight=w_sup, max_anchors=2, conf_threshold=None,
                include_extras=True,
            ))

        # Fresh support draw
        si_ep, sy_ep = [], []
        for o in sampled:
            sh = tr_idx_by_c[o].copy()
            rng_fresh.shuffle(sh)
            si_ep.extend(sh[:K_SHOT])
            sy_ep.extend([cmap[o]] * K_SHOT)
        si_ep_np = np.array(si_ep)
        sb_fr = tr_bio8[si_ep_np].reshape(-1, 512)
        sd_fr = tr_dino8[si_ep_np].reshape(-1, 384)
        sy_fr = torch.repeat_interleave(torch.tensor(sy_ep, dtype=torch.long), N_VIEWS)

        for key, w_sup in (("fresh_w1", 1), ("fresh_w2", 2)):
            recs[key].append(run_methods_on_split(
                s_bio=sb_fr, s_dino=sd_fr, s_y=sy_fr,
                q_bio=te_bio[qi], q_dino=te_dino[qi], q_y=qy,
                text_protos=text_protos[sampled], n_classes=n_way,
                healthy_idx=sub_healthy, species_arr=sub_species,
                support_weight=w_sup, max_anchors=2, conf_threshold=None,
                include_extras=True,
            ))

    out: Dict[str, Any] = {}
    for k, ep_list in recs.items():
        fast_exits = np.array([e["cascaded_edge"]["fast_exit_pct"] for e in ep_list], dtype=np.float64)
        summ = summarize_episodes(ep_list)
        summ["summary"]["cascaded_edge"]["fast_exit_pct"] = {
            "mean": float(fast_exits.mean()),
            "std": float(fast_exits.std(ddof=0)),
        }
        out[k] = {
            **summ,
            "paired": {
                "blend_vs_fisher_ind": paired_comparison(ep_list, "static_blend", "fisher_inductive", "acc"),
                "blend_vs_fisher_trans": paired_comparison(ep_list, "static_blend", "fisher_transductive", "acc"),
                "fisher_ind_vs_trans": paired_comparison(ep_list, "fisher_inductive", "fisher_transductive", "acc"),
                "blend_vs_fisher_trans_f1": paired_comparison(ep_list, "static_blend", "fisher_transductive", "f1"),
                "blend_vs_fisher_trans_fnr": paired_comparison(ep_list, "static_blend", "fisher_transductive", "fnr"),
            },
        }
    return out


def build_section_md(title: str, res_w1: Dict, res_w2: Dict) -> List[str]:
    s1 = res_w1["summary"]
    s2 = res_w2["summary"]
    lines = [
        f"### {title}",
        "",
        "| Metric | Static Blend | Fisher + LW (Ind) | Fisher + LW (Trans, w=1) | Fisher + LW (Trans, w=2) | Cascaded (w=1) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, key in [
        ("Top-1 Accuracy (%)", "acc"),
        ("Macro F1-Score (%)", "f1"),
        ("Clinical FNR (%)", "fnr"),
        ("Cross-Species Confusion (%)", "cross_species"),
        ("ECE (%)", "ece"),
        ("MCE (%)", "mce"),
        ("AURC (max-prob, %)", "aurc_maxp"),
        ("AURC (Shannon C(x), %)", "aurc_shannon"),
    ]:
        lines.append(
            f"| {label} | {fmt_ms(s1['static_blend'][key])} | {fmt_ms(s1['fisher_inductive'][key])} | "
            f"{fmt_ms(s1['fisher_transductive'][key])} | {fmt_ms(s2['fisher_transductive'][key])} | "
            f"{fmt_ms(s1['cascaded_edge'][key])} |"
        )
    lines.append(
        f"| Min – Max Accuracy (%) | {s1['static_blend']['acc']['min']:.2f} – {s1['static_blend']['acc']['max']:.2f} | "
        f"{s1['fisher_inductive']['acc']['min']:.2f} – {s1['fisher_inductive']['acc']['max']:.2f} | "
        f"{s1['fisher_transductive']['acc']['min']:.2f} – {s1['fisher_transductive']['acc']['max']:.2f} | "
        f"{s2['fisher_transductive']['acc']['min']:.2f} – {s2['fisher_transductive']['acc']['max']:.2f} | "
        f"{s1['cascaded_edge']['acc']['min']:.2f} – {s1['cascaded_edge']['acc']['max']:.2f} |"
    )
    lines.append(
        f"| Fast-Exit Rate (%) | — | — | — | — | {fmt_ms(s1['cascaded_edge'].get('fast_exit_pct'))} |"
    )

    p1 = res_w1["paired"]
    p2 = res_w2["paired"]
    lines += [
        "",
        f"- **Paired (Trans w=1 vs Static Blend):** Acc Δ = {p1['blend_vs_fisher_trans']['mean_diff_pp']:+.2f} pp "
        f"(p={p1['blend_vs_fisher_trans']['paired_p']:.2e}, W/L/T={p1['blend_vs_fisher_trans']['wins_b']}/"
        f"{p1['blend_vs_fisher_trans']['losses_b']}/{p1['blend_vs_fisher_trans']['ties']}), "
        f"F1 Δ = {p1['blend_vs_fisher_trans_f1']['mean_diff_pp']:+.2f} pp (p={p1['blend_vs_fisher_trans_f1']['paired_p']:.2e})",
        f"- **Paired (Trans w=2 vs Static Blend):** Acc Δ = {p2['blend_vs_fisher_trans']['mean_diff_pp']:+.2f} pp "
        f"(p={p2['blend_vs_fisher_trans']['paired_p']:.2e}, W/L/T={p2['blend_vs_fisher_trans']['wins_b']}/"
        f"{p2['blend_vs_fisher_trans']['losses_b']}/{p2['blend_vs_fisher_trans']['ties']}), "
        f"F1 Δ = {p2['blend_vs_fisher_trans_f1']['mean_diff_pp']:+.2f} pp (p={p2['blend_vs_fisher_trans_f1']['paired_p']:.2e})",
        "",
    ]
    return lines


def main():
    t0 = time.time()
    pd_cache = torch.load(PD_CACHE, map_location="cpu", weights_only=False)

    res_5 = eval_nway_plantdoc(pd_cache, n_way=5, n_episodes=50)
    print(f"[5-way done in {time.time() - t0:.1f}s]", flush=True)

    payload = {
        "date": "2026-11-29",
        "dataset": "PlantDoc (8-view cached embeddings, 27 shared classes)",
        "n_episodes": 50,
        "plantdoc_5way": res_5,
        "runtime_seconds": round(time.time() - t0, 1),
    }

    out_json = OUT_DIR / "plantdoc_5way_50ep_2026-11-29.json"
    out_md = OUT_DIR / "plantdoc_5way_50ep_summary_2026-11-29.md"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# PlantDoc 5-Way 5-Shot Evaluation (50 Episodes, All Metrics)",
        "",
        "## PlantDoc 5-Way 5-Shot (50 Episodes)",
        "",
    ]
    md_lines += build_section_md("A. Fresh Support Draw Per Episode (Resampled K=5/class)", res_5["fresh_w1"], res_5["fresh_w2"])
    md_lines += build_section_md("B. Fixed Seed-42 Support Pool (Pipeline Protocol)", res_5["fixed_w1"], res_5["fixed_w2"])

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_json}")
    print(f"[OK] Saved {out_md}")


if __name__ == "__main__":
    main()
