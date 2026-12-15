"""
================================================================================
BioDINO-Edge: Core Mathematical & Algorithmic Operations (core_math.py)
================================================================================
Centralized mathematical foundations:
  1. calculate_shannon_confidence: Shannon margin-entropy routing gate metric.
  2. fit_fisher_lda: Closed-form regularized Fisher-LDA with Ledoit-Wolf shrinkage.
  3. compute_class_prototypes: L2-normalized mean class prototype synthesis.
  4. compute_fisher_ensemble_probs: Visual LDA + BioCLIP text late ensemble fusion.
  5. refine_transductive: Transductive pseudo-label recalibration in closed form.
================================================================================
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, overload
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

S_CAL_DEFAULT = 1.0 / 22.843758816231386  # ~0.043776 fitted on PV ep=0 50% cal split
S_SPLIT_DEFAULT = 0.02


@overload
def calculate_shannon_confidence(
    prob: torch.Tensor,
    n_classes: int,
    return_details: Literal[False] = False,
) -> torch.Tensor:
    ...


@overload
def calculate_shannon_confidence(
    prob: torch.Tensor,
    n_classes: int,
    return_details: Literal[True],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ...


@overload
def calculate_shannon_confidence(
    prob: torch.Tensor,
    n_classes: int,
    return_details: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    ...


def calculate_shannon_confidence(
    prob: torch.Tensor,
    n_classes: int,
    return_details: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Shannon margin-entropy heuristic confidence gating metric.
    
    Computes:
        Confidence C(x) = M(x) * (1 - H_norm(x))
    where:
        M(x) is the margin between top-1 and top-2 class probabilities,
        H_norm(x) is the Shannon entropy normalized by ln(K) into [0, 1].
    
    Args:
        prob: Class probability tensor of shape (N, n_classes) or (n_classes,).
        n_classes: Total number of active novel classes.
        return_details: If True, returns (confidence, margin, normalized_entropy).
        
    Returns:
        torch.Tensor of shape (N,) with non-negative confidence scores in [0, 1],
        or tuple of (confidence, margin, normalized_entropy) if return_details is True.
    """
    top_p, _ = torch.topk(prob, k=min(2, n_classes), dim=-1)
    margin = top_p[..., 0] - top_p[..., 1] if n_classes > 1 else top_p[..., 0]
    norm_factor = max(float(np.log(n_classes)), 1e-6)
    entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=-1) / norm_factor
    confidence = (margin * (1.0 - entropy)).clamp(min=0.0)
    if return_details:
        return confidence, margin, entropy
    return confidence


# Backwards-compatibility alias
calc_confidence = calculate_shannon_confidence


def fit_fisher_lda(
    features: np.ndarray,
    labels: np.ndarray,
    device: Union[torch.device, str] = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, LinearDiscriminantAnalysis]:
    
    dev = torch.device(device)
    classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(features, labels)
    fisher_weights = torch.tensor(classifier.coef_, dtype=torch.float32, device=dev)
    fisher_biases = torch.tensor(classifier.intercept_, dtype=torch.float32, device=dev)
    return fisher_weights, fisher_biases, classifier


def compute_class_prototypes(
    features: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
) -> torch.Tensor:
    """Computes L2-normalized class prototypes by averaging support embeddings per class."""
    return torch.stack([
        F.normalize(features[labels == c].mean(dim=0), dim=-1)
        for c in range(n_classes)
    ])


def compute_fisher_ensemble_probs(
    fisher_weights: torch.Tensor,
    fisher_biases: torch.Tensor,
    joint_features: Optional[Union[torch.Tensor, np.ndarray]] = None,
    bioclip_features: Optional[torch.Tensor] = None,
    dino_features: Optional[torch.Tensor] = None,
    text_prob: Optional[torch.Tensor] = None,
    text_prototypes: Optional[torch.Tensor] = None,
    scale: float = 20.0,
    w_lda: float = 0.75,
    device: Optional[Union[torch.device, str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centralized Fisher-LDA + BioCLIP Taxonomic Text ensemble probability predictor.

    Eliminates redundant matrix multiplication, softmax scaling, and convex combination.

    Computes:
        1. joint_features = [bioclip_features, dino_features] (if not directly supplied)
        2. lda_prob = Softmax(joint_features @ fisher_weights.T + fisher_biases)
        3. text_prob = Softmax(scale * (bioclip_features @ text_prototypes.T))
        4. ensemble_prob = w_lda * lda_prob + (1.0 - w_lda) * text_prob

    Returns:
        ensemble_prob: Ensemble class probability distribution tensor (N, n_classes).
        lda_prob: Pure visual Fisher-LDA class probability distribution tensor (N, n_classes).
        text_prob: Pure textual taxonomic class probability distribution tensor (N, n_classes).
    """
    dev = torch.device(device) if device is not None else fisher_weights.device

    # 1. Prepare joint representation on target device
    if joint_features is None:
        if bioclip_features is not None and dino_features is not None:
            joint_features_t = torch.cat([bioclip_features.to(dev).float(), dino_features.to(dev).float()], dim=-1)
        else:
            raise ValueError("Either joint_features or both (bioclip_features, dino_features) must be provided.")
    elif isinstance(joint_features, np.ndarray):
        joint_features_t = torch.tensor(joint_features, dtype=torch.float32, device=dev)
    else:
        joint_features_t = joint_features.to(dev).float()

    W_t = fisher_weights.to(dev)
    b_t = fisher_biases.to(dev)

    # 2. Visual Fisher-LDA projection
    lda_logits = joint_features_t @ W_t.t() + b_t
    lda_prob = F.softmax(lda_logits, dim=-1)

    # 3. Taxonomic BioCLIP text prototype projection
    if text_prob is not None:
        txt_prob = text_prob.to(dev)
    elif bioclip_features is not None and text_prototypes is not None:
        f_bio = bioclip_features.to(dev)
        p_txt = text_prototypes.to(dev)
        text_logits = scale * (f_bio @ p_txt.t())
        txt_prob = F.softmax(text_logits, dim=-1)
    else:
        # Fallback to pure visual Fisher LDA if no text modality is available
        return lda_prob, lda_prob, lda_prob

    # 4. Convex late ensemble fusion
    ensemble_prob = w_lda * lda_prob + (1.0 - w_lda) * txt_prob
    return ensemble_prob, lda_prob, txt_prob


def refine_transductive(
    support_features: Union[np.ndarray, torch.Tensor],
    support_labels: Union[np.ndarray, torch.Tensor],
    query_features: Union[torch.Tensor, np.ndarray],
    initial_preds: Union[np.ndarray, torch.Tensor],
    confidences: Union[torch.Tensor, np.ndarray],
    text_prob: Optional[Union[torch.Tensor, np.ndarray]],
    n_classes: int,
    support_weight: int = 3,
    max_anchors: int = 20,
    conf_threshold: Optional[float] = None,
    device: Union[torch.device, str] = "cpu",
    w_lda: float = 0.75,
) -> Tuple[np.ndarray, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Transductive closed-form pseudo-label recalibration with strict threshold gating.
    
    Selects high-confidence query predictions as pseudo-labeled anchors, repeats the
    ground-truth support set by `support_weight` to prevent manifold drift, and re-fits
    Fisher LDA in closed form (~534 ms algebra measured on-device) without backpropagation or gradient descent.
    
    Args:
        support_features: Support set concatenated feature embeddings (N_support, 896).
        support_labels: Support set ground-truth integer class labels (N_support,).
        query_features: Query set concatenated feature embeddings (N_query, 896).
        initial_preds: Initial inductive class predictions for query samples (N_query,).
        confidences: Confidence values (top-1 probabilities) for query samples (N_query,).
        text_prob: Zero-shot textual prototype probabilities from BioCLIP (N_query, n_classes).
        n_classes: Total number of novel classes.
        support_weight: Re-weighting factor for canonical ground-truth support samples.
        max_anchors: Maximum number of high-confidence query anchors per class.
        conf_threshold: Minimum confidence required for a query sample to become an anchor.
        device: Target execution device.
        w_lda: Weight for Fisher-LDA in late ensemble.
        
    Returns:
        refined_preds: Updated class predictions array of shape (N_query,).
        refined_prob: Updated ensemble probabilities tensor of shape (N_query, n_classes).
        (refined_weights, refined_biases): Refined Fisher LDA weight matrix and bias vector.
    """
    dev = torch.device(device)
    sup_np = support_features.detach().cpu().numpy() if isinstance(support_features, torch.Tensor) else np.asarray(support_features)
    lab_np = support_labels.detach().cpu().numpy() if isinstance(support_labels, torch.Tensor) else np.asarray(support_labels)
    init_np = initial_preds.detach().cpu().numpy() if isinstance(initial_preds, torch.Tensor) else np.asarray(initial_preds)
    conf_t = confidences.to(dev) if isinstance(confidences, torch.Tensor) else torch.as_tensor(confidences, dtype=torch.float32, device=dev)
    q_t = query_features.to(dev) if isinstance(query_features, torch.Tensor) else torch.as_tensor(query_features, dtype=torch.float32, device=dev)
    refinement_features: List[np.ndarray] = [sup_np] * support_weight
    refinement_labels: List[np.ndarray] = [lab_np] * support_weight

    for c in range(n_classes):
        class_mask = (init_np == c)
        if not np.any(class_mask):
            continue

        class_query_indices = np.where(class_mask)[0]
        class_confidences = conf_t[class_query_indices]

        # Strict threshold check: discard candidates if none pass threshold
        if conf_threshold is not None:
            high_mask = class_confidences >= conf_threshold
            if high_mask.sum() == 0:
                continue
            high_mask_np = high_mask.cpu().numpy() if isinstance(high_mask, torch.Tensor) else high_mask
            class_query_indices = class_query_indices[high_mask_np]
            class_confidences = class_confidences[high_mask]

        # Select top-k anchors with highest confidence for class c
        k_anchors = min(max_anchors, len(class_query_indices))
        if k_anchors > 0:
            top_indices = torch.topk(class_confidences, k_anchors).indices
            best_indices = class_query_indices[top_indices.cpu().numpy()]
            selected_query_feats = q_t[best_indices]
            refinement_features.append(
                selected_query_feats.detach().cpu().numpy()
                if isinstance(selected_query_feats, torch.Tensor)
                else np.asarray(selected_query_feats)
            )
            refinement_labels.append(np.full(k_anchors, c))

    # Concatenate all support replicates and pseudo-labeled anchors
    concat_features = np.concatenate(refinement_features, axis=0)
    concat_labels = np.concatenate(refinement_labels, axis=0)

    # Re-fit regularized Fisher LDA in closed form (~534 ms algebra on-device)
    refined_weights, refined_biases, _ = fit_fisher_lda(concat_features, concat_labels, device=dev)

    # Compute refined ensemble probabilities via centralized helper
    txt_p_t = (
        text_prob.to(dev)
        if isinstance(text_prob, torch.Tensor)
        else (torch.as_tensor(text_prob, dtype=torch.float32, device=dev) if text_prob is not None else None)
    )
    refined_prob, _, _ = compute_fisher_ensemble_probs(
        fisher_weights=refined_weights,
        fisher_biases=refined_biases,
        joint_features=q_t,
        text_prob=txt_p_t,
        w_lda=w_lda,
        device=dev,
    )
    refined_preds = refined_prob.argmax(dim=-1).cpu().numpy()
    return refined_preds, refined_prob, (refined_weights, refined_biases)


@dataclass
class MahalanobisModel:
    """Class-conditional Gaussian model with a shared regularized covariance."""

    means: np.ndarray
    precision: np.ndarray
    A: np.ndarray
    b: np.ndarray
    priors: np.ndarray
    covariance: np.ndarray
    shrinkage: float
    nu: float
    covariance_type: str
    n_samples: int
    feature_dim: int
    n_classes: int


def ledoit_wolf_shrinkage(
    residuals: np.ndarray,
    assume_centered: bool = True,
) -> float:
    """Analytical Ledoit-Wolf shrinkage intensity for centered residuals."""
    X = np.asarray(residuals, dtype=np.float64)
    n, d = X.shape
    if n < 2 or d == 0:
        return 1.0
    if not assume_centered:
        X = X - X.mean(axis=0, keepdims=True)
    S = (X.T @ X) / float(n)
    tr_S = float(np.trace(S))
    tr_S2 = float(np.sum(S * S))
    denom = float(n * n) * (tr_S2 - (tr_S * tr_S) / float(d))
    if denom <= 1e-18:
        return 1.0
    num = float(np.sum(np.sum(X * X, axis=1) ** 2) - float(n) * tr_S2)
    return float(np.clip(num / denom, 0.0, 1.0))


def fit_mahalanobis(
    features: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    covariance: str = "full",
    shrinkage: Optional[float] = None,
    priors: Optional[np.ndarray] = None,
) -> MahalanobisModel:
    """Fit a shared-covariance Mahalanobis classifier on support embeddings.

    Args:
        features: Support embeddings of shape (N, d).
        labels: Integer class labels in [0, n_classes).
        n_classes: Number of classes.
        covariance: "full" or "diag".
        shrinkage: Optional fixed Ledoit-Wolf rho; estimated analytically when None.
        priors: Optional class priors; empirical priors are used when None.

    Returns:
        MahalanobisModel with precomputed A = Sigma^{-1} M^T and b.
    """
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if X.ndim != 2:
        raise ValueError("features must be a 2D array")
    if X.shape[0] != y.shape[0]:
        raise ValueError("features and labels must have the same length")
    if covariance not in ("full", "diag"):
        raise ValueError("covariance must be 'full' or 'diag'")
    n_samples, d = X.shape
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("every class must have at least one support sample")
    if n_samples < n_classes:
        raise ValueError("need at least as many support samples as classes")

    means = np.zeros((n_classes, d), dtype=np.float64)
    for c in range(n_classes):
        means[c] = X[y == c].mean(axis=0)
    residuals = X - means[y]
    if n_samples == n_classes:
        # 1-shot single-view regime (N == C): zero within-class df; use data-driven ridge floor.
        S = np.zeros((d, d), dtype=np.float64)
        rho = 1.0
        nu = max(float(np.var(X, axis=0).mean()), 1e-6)
    else:
        df = n_samples - n_classes
        S = (residuals.T @ residuals) / float(df)
        rho = ledoit_wolf_shrinkage(residuals) if shrinkage is None else float(shrinkage)
        rho = float(np.clip(rho, 0.0, 1.0))
        nu = max(float(np.trace(S) / d), 1e-12)

    if covariance == "diag":
        var = np.diag(S).copy()
        var = np.maximum(var, 0.0)
        var_hat = (1.0 - rho) * var + rho * nu
        var_hat = np.maximum(var_hat, 1e-12)
        precision = np.diag(1.0 / var_hat)
        cov_hat = np.diag(var_hat)
    else:
        cov_hat = (1.0 - rho) * S + rho * nu * np.eye(d, dtype=np.float64)
        L = np.linalg.cholesky(cov_hat)
        L_inv = np.linalg.solve(L, np.eye(d, dtype=np.float64))
        precision = L_inv.T @ L_inv

    A = precision @ means.T
    b = -0.5 * np.sum(means * A.T, axis=1)
    if priors is None:
        pi = counts / counts.sum()
    else:
        pi = np.asarray(priors, dtype=np.float64).reshape(-1)
        if pi.shape[0] != n_classes:
            raise ValueError("priors must have length n_classes")
        pi = pi / pi.sum()
    b = b + np.log(np.maximum(pi, 1e-300))

    return MahalanobisModel(
        means=means,
        precision=precision,
        A=A,
        b=b,
        priors=pi,
        covariance=cov_hat,
        shrinkage=rho,
        nu=nu,
        covariance_type=covariance,
        n_samples=int(n_samples),
        feature_dim=int(d),
        n_classes=int(n_classes),
    )


@overload
def score_mahalanobis(
    model: MahalanobisModel,
    features: np.ndarray,
    logit_scale: float = 1.0,
    return_details: Literal[False] = False,
) -> np.ndarray:
    ...


@overload
def score_mahalanobis(
    model: MahalanobisModel,
    features: np.ndarray,
    logit_scale: float = 1.0,
    *,
    return_details: Literal[True],
) -> Tuple[np.ndarray, np.ndarray]:
    ...


@overload
def score_mahalanobis(
    model: MahalanobisModel,
    features: np.ndarray,
    logit_scale: float,
    return_details: Literal[True],
) -> Tuple[np.ndarray, np.ndarray]:
    ...


@overload
def score_mahalanobis(
    model: MahalanobisModel,
    features: np.ndarray,
    logit_scale: float = 1.0,
    return_details: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    ...


def score_mahalanobis(
    model: MahalanobisModel,
    features: np.ndarray,
    logit_scale: float = 1.0,
    return_details: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, torch.Tensor], Tuple[np.ndarray, np.ndarray]]:
    """Score queries with the precomputed Mahalanobis logits.

    The raw logits are -0.5 * d_c(z) + log pi_c. The shared z^T Sigma^{-1} z
    term is omitted because it cancels under softmax.
    """
    Z = np.asarray(features, dtype=np.float64)
    raw = Z @ model.A + model.b
    logits = raw * float(logit_scale)
    if return_details:
        distances = -2.0 * (raw - np.log(np.maximum(model.priors, 1e-300))[None, :])
        return logits, distances
    return logits


def apply_healthy_cost(
    probs: np.ndarray,
    healthy_idx: Sequence[int],
    beta_h: float = 0.70,
) -> np.ndarray:
    """Multiply healthy-class posteriors by Bayesian prior factor beta_h and renormalize."""
    p = np.asarray(probs, dtype=np.float64)
    if len(healthy_idx) == 0 or beta_h == 1.0:
        return p.copy()
    adj = p.copy()
    adj[:, list(healthy_idx)] *= float(beta_h)
    adj /= np.maximum(adj.sum(axis=-1, keepdims=True), 1e-12)
    return adj


def fit_split_mahalanobis(
    s_bio: Union[np.ndarray, torch.Tensor],
    s_dino: Union[np.ndarray, torch.Tensor],
    s_y: Union[np.ndarray, torch.Tensor],
    q_bio: Union[np.ndarray, torch.Tensor],
    q_dino: Union[np.ndarray, torch.Tensor],
    text_protos: Union[np.ndarray, torch.Tensor],
    n_classes: int,
    support_weight: int = 3,
    max_anchors: int = 20,
    conf_threshold: Optional[float] = 0.70,
    s_cal: float = S_CAL_DEFAULT,
    s_split: float = S_SPLIT_DEFAULT,
    w_bio: float = 0.65,
    w_lda: float = 0.75,
    scale: float = 20.0,
) -> Dict[str, Any]:
    """Fit Tier-1 Calibrated Mahalanobis and Tier-2 Split-Backbone Fisher (Ind & Trans)."""
    sb_np = np.asarray(s_bio.detach().cpu() if isinstance(s_bio, torch.Tensor) else s_bio, dtype=np.float64)
    sd_np = np.asarray(s_dino.detach().cpu() if isinstance(s_dino, torch.Tensor) else s_dino, dtype=np.float64)
    sy_np = np.asarray(s_y.detach().cpu() if isinstance(s_y, torch.Tensor) else s_y, dtype=np.int64).reshape(-1)
    qb_t = q_bio.detach().cpu().float() if isinstance(q_bio, torch.Tensor) else torch.as_tensor(q_bio, dtype=torch.float32)
    qd_t = q_dino.detach().cpu().float() if isinstance(q_dino, torch.Tensor) else torch.as_tensor(q_dino, dtype=torch.float32)
    tp_t = text_protos.detach().cpu().float() if isinstance(text_protos, torch.Tensor) else torch.as_tensor(text_protos, dtype=torch.float32)
    qb_np, qd_np = qb_t.numpy(), qd_t.numpy()

    priors = np.full(n_classes, 1.0 / float(n_classes), dtype=np.float64)
    txt_p = F.softmax(float(scale) * (qb_t @ tp_t.t()), dim=-1).numpy()

    # Tier-1 & Inductive Split-Backbone Mahalanobis
    md_ind = fit_mahalanobis(sd_np, sy_np, n_classes, covariance="full", priors=priors)
    mb_ind = fit_mahalanobis(sb_np, sy_np, n_classes, covariance="full", priors=priors)
    ld_raw = score_mahalanobis(md_ind, qd_np, logit_scale=1.0)
    lb_raw = score_mahalanobis(mb_ind, qb_np, logit_scale=1.0)

    t1_logits = ld_raw * float(s_cal)
    t1_prob_raw = F.softmax(torch.from_numpy(t1_logits).float(), dim=-1).numpy()
    pd_ind = F.softmax(torch.from_numpy(ld_raw * float(s_split)).float(), dim=-1).numpy()
    pb_ind = F.softmax(torch.from_numpy(lb_raw * float(s_split)).float(), dim=-1).numpy()
    split_ind_raw = float(w_lda) * (float(w_bio) * pb_ind + (1.0 - float(w_bio)) * pd_ind) + (1.0 - float(w_lda)) * txt_p

    # Transductive soft-anchored split refinement
    init_pr = split_ind_raw.argmax(axis=-1)
    init_cf = torch.from_numpy(split_ind_raw.max(axis=-1))
    sb_l, sd_l, sy_l = [sb_np] * support_weight, [sd_np] * support_weight, [sy_np] * support_weight
    for c in range(n_classes):
        idx_c = np.where(init_pr == c)[0]
        if len(idx_c) == 0:
            continue
        cf_c = init_cf[idx_c]
        if conf_threshold is not None:
            hm = cf_c >= float(conf_threshold)
            if hm.sum() == 0:
                continue
            idx_c = idx_c[hm.numpy()]
            cf_c = cf_c[hm]
        k_a = min(int(max_anchors), len(idx_c))
        if k_a > 0:
            best = idx_c[torch.topk(cf_c, k_a).indices.numpy()]
            sb_l.append(qb_np[best])
            sd_l.append(qd_np[best])
            sy_l.append(np.full(k_a, c, dtype=np.int64))

    sb_c, sd_c, sy_c = np.concatenate(sb_l), np.concatenate(sd_l), np.concatenate(sy_l)
    md_tr = fit_mahalanobis(sd_c, sy_c, n_classes, covariance="full", priors=priors)
    mb_tr = fit_mahalanobis(sb_c, sy_c, n_classes, covariance="full", priors=priors)
    ld_tr_raw = score_mahalanobis(md_tr, qd_np, logit_scale=1.0)
    lb_tr_raw = score_mahalanobis(mb_tr, qb_np, logit_scale=1.0)
    pd_tr = F.softmax(torch.from_numpy(ld_tr_raw * float(s_split)).float(), dim=-1).numpy()
    pb_tr = F.softmax(torch.from_numpy(lb_tr_raw * float(s_split)).float(), dim=-1).numpy()
    split_tr_raw = float(w_lda) * (float(w_bio) * pb_tr + (1.0 - float(w_bio)) * pd_tr) + (1.0 - float(w_lda)) * txt_p

    return {
        "t1_logits": t1_logits,
        "t1_prob_raw": t1_prob_raw,
        "text_prob": txt_p,
        "dino_ind_prob": pd_ind,
        "bio_ind_prob": pb_ind,
        "split_ind_prob": split_ind_raw,
        "dino_tr_prob": pd_tr,
        "bio_tr_prob": pb_tr,
        "split_tr_prob": split_tr_raw,
        "ld_ind_raw": ld_raw,
        "lb_ind_raw": lb_raw,
        "ld_tr_raw": ld_tr_raw,
        "lb_tr_raw": lb_tr_raw,
        "md_ind": md_ind,
        "mb_ind": mb_ind,
        "md_tr": md_tr,
        "mb_tr": mb_tr,
    }


def cascade_route(
    t1_prob_raw: np.ndarray,
    t2_prob_raw: np.ndarray,
    healthy_idx: Sequence[int],
    n_classes: int,
    beta_h: float = 0.70,
    tau_conf: float = 0.90,
    nohf: bool = True,
) -> Dict[str, Any]:
    """Apply Bayesian healthy prior and asymmetric Shannon confidence routing."""
    t1_adj = apply_healthy_cost(t1_prob_raw, healthy_idx, beta_h)
    t2_adj = apply_healthy_cost(t2_prob_raw, healthy_idx, beta_h)
    conf1 = calculate_shannon_confidence(torch.from_numpy(t1_adj).float(), n_classes).numpy()
    conf_pass = conf1 >= float(tau_conf)
    if nohf and len(healthy_idx) > 0:
        is_h = np.isin(t1_adj.argmax(axis=-1), list(healthy_idx))
        nohf_blocked = conf_pass & is_h
        fast_mask = conf_pass & (~is_h)
    else:
        nohf_blocked = np.zeros(len(t1_adj), dtype=bool)
        fast_mask = conf_pass
    casc_prob = t2_adj.copy()
    casc_prob[fast_mask] = t1_adj[fast_mask]
    return {
        "casc_prob": casc_prob,
        "fast_mask": fast_mask,
        "conf_pass_mask": conf_pass,
        "nohf_blocked_mask": nohf_blocked,
        "t1_adj": t1_adj,
        "t2_adj": t2_adj,
        "conf1": conf1,
    }
