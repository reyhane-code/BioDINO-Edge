# -*- coding: utf-8 -*-
"""PlantDoc MD5 Duplicate Audit: Label Consistency + Paired 5-Way 5-Shot (236 vs 225 Clean Queries).

Reuses the exact protocol of run_cascade_b070_matched.py and run_laplacianshot_plantdoc.py
over 50 paired 5-way 5-shot episodes (fresh support draw per episode) with and without
the 11 MD5 train-test duplicates removed, and records label consistency of the 11 duplicates.

Output: experiments/paper_rerun/results/plantdoc_5way_dedup_audit.json
"""

import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(HERE), str(ROOT), str(ROOT / "pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_cascade_b070_matched import PD_CACHE, PD_HEALTHY_NAMES, K_SHOT, N_VIEWS, SEED, eval_episode, paired_block
from run_laplacianshot_plantdoc import LAM, eval_pair as eval_lap_pair
from run_plantdoc_27way_30seed_and_cropguided import paired_stats, species_of
from run_plantdoc_5way_50ep_comparison import summarize_episodes

OUT_PATH = HERE / "results" / "plantdoc_5way_dedup_audit.json"


def audit_md5_labels(train_paths: List[str], test_paths: List[str], classes: List[str],
                     train_labels: np.ndarray, test_labels: np.ndarray) -> Dict:
    """Check byte-identical MD5 duplicates between train and test splits and label agreement."""
    tr_by_md5 = defaultdict(list)
    for p, y in zip(train_paths, train_labels):
        h = hashlib.md5(Path(p).read_bytes()).hexdigest()
        tr_by_md5[h].append((int(y), classes[int(y)], Path(p).name))

    records = []
    clean_mask = np.ones(len(test_paths), dtype=bool)
    for i, (p, y) in enumerate(zip(test_paths, test_labels)):
        h = hashlib.md5(Path(p).read_bytes()).hexdigest()
        if h in tr_by_md5:
            clean_mask[i] = False
            tr_matches = tr_by_md5[h]
            tr_labels_set = sorted({c for _, c, _ in tr_matches})
            te_cls = classes[int(y)]
            records.append({
                "test_index": i,
                "test_file": Path(p).name,
                "test_label": te_cls,
                "train_labels": tr_labels_set,
                "same_label": bool(te_cls in tr_labels_set),
                "md5": h,
            })

    n_same = sum(1 for r in records if r["same_label"])
    return {
        "n_duplicates": len(records),
        "n_same_label": n_same,
        "n_conflicting_label": len(records) - n_same,
        "records": records,
        "clean_mask": clean_mask,
    }


def eval_5way_protocol(pd_cache: Dict, clean_mask: np.ndarray) -> Dict:
    """Run identical 50 paired 5-way 5-shot fresh-support episodes on 236 official vs 225 clean queries."""
    classes = pd_cache["classes"]
    C = len(classes)
    tr_y = pd_cache["train_labels"].numpy()
    tr_bio8, tr_dino8 = pd_cache["train_bio_8view"], pd_cache["train_dino_8view"]
    te_y = pd_cache["test_labels"].numpy()
    te_bio, te_dino, tp = pd_cache["test_bio"], pd_cache["test_dino"], pd_cache["text_protos"]

    tr_idx_c = [np.where(tr_y == c)[0].tolist() for c in range(C)]
    te_idx_all = [np.where(te_y == c)[0].tolist() for c in range(C)]
    te_idx_clean = [np.where((te_y == c) & clean_mask)[0].tolist() for c in range(C)]
    assert all(len(v) > 0 for v in te_idx_clean), "Empty class after deduplication"

    rng_ep = random.Random(SEED)
    rng_fr = random.Random(SEED)
    rec_all, rec_clean = [], []
    lap_all, lap_clean = [], []
    q_counts_all, q_counts_clean = [], []

    for _ in range(50):
        samp = rng_ep.sample(range(C), 5)
        cmap = {o: l for l, o in enumerate(samp)}
        sub_c = [classes[o] for o in samp]
        sub_h = [i for i, c in enumerate(sub_c) if c in PD_HEALTHY_NAMES]
        sub_sp = np.array([species_of(c) for c in sub_c])

        si_e, sy_e = [], []
        for o in samp:
            sh = tr_idx_c[o].copy()
            rng_fr.shuffle(sh)
            si_e.extend(sh[:K_SHOT])
            sy_e.extend([cmap[o]] * K_SHOT)
        idx_r = np.array(si_e)
        sy_r = torch.repeat_interleave(torch.tensor(sy_e, dtype=torch.long), N_VIEWS)
        sb_s, sd_s = tr_bio8[idx_r].reshape(-1, 512), tr_dino8[idx_r].reshape(-1, 384)

        for te_pool, r_list, l_list, qc_list in (
            (te_idx_all, rec_all, lap_all, q_counts_all),
            (te_idx_clean, rec_clean, lap_clean, q_counts_clean),
        ):
            qi = np.concatenate([te_pool[o] for o in samp])
            qy = np.array([cmap[v] for v in te_y[qi]], dtype=np.int64)
            qc_list.append(len(qi))
            ep_res = eval_episode(
                sb_s, sd_s, sy_r, te_bio[qi], te_dino[qi], qy,
                tp[samp], 5, sub_h, sub_sp, 1, 2, None,
            )
            lap_res = eval_lap_pair(
                sb_s.numpy(), sd_s.numpy(), sy_r.numpy(),
                te_bio[qi].numpy(), te_dino[qi].numpy(), qy, tp[samp], 5, sub_h,
            )["laplacianshot"]
            ep_res["laplacianshot"] = {**lap_res, "cross_species": None, "ece": None, "mce": None,
                                       "brier": None, "aurc_maxp": None, "aurc_shannon": None}
            r_list.append(ep_res)
            l_list.append(lap_res)

    def _paired_vs_lap(recs):
        out = {}
        for m in ("split_ind_b070", "split_tr_b070", "casc_b070_t090_nohf"):
            out[f"{m}_vs_laplacianshot"] = {
                met: paired_stats(
                    np.array([e["laplacianshot"][met] for e in recs], dtype=np.float64),
                    np.array([e[m][met] for e in recs], dtype=np.float64),
                    f"{m} minus laplacianshot ({met})",
                )
                for met in ("acc", "f1", "fnr")
            }
        return out

    def _paired_clean_vs_all():
        out = {}
        for m in ("laplacianshot", "static_blend", "split_ind_b070", "split_tr_b070", "casc_b070_t090_nohf"):
            out[m] = {
                met: paired_stats(
                    np.array([e[m][met] for e in rec_all], dtype=np.float64),
                    np.array([e[m][met] for e in rec_clean], dtype=np.float64),
                    f"clean_{m} minus official_{m} ({met})",
                )
                for met in ("acc", "f1", "fnr")
            }
        return out

    return {
        "n_episodes": 50,
        "mean_queries_official": float(np.mean(q_counts_all)),
        "mean_queries_clean": float(np.mean(q_counts_clean)),
        "official_236": {
            **summarize_episodes(rec_all),
            "paired": paired_block(rec_all),
            "paired_vs_laplacianshot": _paired_vs_lap(rec_all),
        },
        "clean_225": {
            **summarize_episodes(rec_clean),
            "paired": paired_block(rec_clean),
            "paired_vs_laplacianshot": _paired_vs_lap(rec_clean),
        },
        "paired_clean_minus_official": _paired_clean_vs_all(),
    }


def main():
    t0 = time.time()
    pd_cache = torch.load(PD_CACHE, map_location="cpu", weights_only=False)
    md5_info = audit_md5_labels(
        pd_cache["train_paths"], pd_cache["test_paths"], pd_cache["classes"],
        pd_cache["train_labels"].numpy(), pd_cache["test_labels"].numpy(),
    )
    clean_mask = md5_info.pop("clean_mask")
    if "clean_test_mask" in pd_cache:
        assert np.array_equal(clean_mask, pd_cache["clean_test_mask"].numpy().astype(bool))

    res_5way = eval_5way_protocol(pd_cache, clean_mask)
    payload = {
        "date": time.strftime("%Y-%m-%d"),
        "dataset": "plantdoc-official",
        "n_test_official": int(len(pd_cache["test_labels"])),
        "n_test_clean_dedup": int(clean_mask.sum()),
        "md5_duplicate_audit": md5_info,
        "fiveway_5shot_fresh": res_5way,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_PATH} in {payload['runtime_seconds']}s")
    print(f"Duplicates: {md5_info['n_duplicates']} total | {md5_info['n_same_label']} same-label | {md5_info['n_conflicting_label']} conflicting")
    for split_name in ("official_236", "clean_225"):
        s = res_5way[split_name]["summary"]
        print(f"--- {split_name} ---")
        for m in ("laplacianshot", "static_blend", "split_ind_b070", "split_tr_b070", "casc_b070_t090_nohf"):
            print(f"  {m:22s}: acc={s[m]['acc']['mean']:.2f}±{s[m]['acc']['std']:.2f}  f1={s[m]['f1']['mean']:.2f}±{s[m]['f1']['std']:.2f}  fnr={s[m]['fnr']['mean']:.2f}±{s[m]['fnr']['std']:.2f}")


if __name__ == "__main__":
    main()
