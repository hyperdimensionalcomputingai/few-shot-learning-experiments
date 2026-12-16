"""Prototype learners and geometric diagnostics operating strictly inside a fixed HV space.

Compares two prototype update rules on identical encoded support sets:
1. fit_naive_bundle: single-pass additive bundling per class + L2 normalization.
2. fit_error_driven: OnlineHD-style margin-aware prototype refinement over the support set only,
   pulling the true prototype toward under-margined or misclassified support vectors and pushing
   the closest rival prototype away. The encoder never changes.
"""

from dataclasses import dataclass

import torch
import torchhd


@dataclass(frozen=True)
class EvaluationResult:
    """Classification accuracy, per-class accuracy, and margin diagnostics."""

    accuracy: float
    support_accuracy: float
    mean_true_cosine: float
    mean_margin: float
    num_refinement_updates: int
    per_class_accuracy: list[float]
    confusion_matrix: list[list[int]]


def normalize_rows(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize rows to unit L2 length in float32."""
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp(min=eps)
    return x / norms


def select_k_shots(
    support_hvs: torch.Tensor,
    support_labels: torch.Tensor,
    num_classes: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the first k examples of each class from a support pool."""
    indices = [torch.where(support_labels == c)[0][:k] for c in range(num_classes)]
    sel = torch.cat(indices, dim=0)
    return support_hvs[sel], support_labels[sel]


def fit_naive_bundle(
    support_hvs: torch.Tensor,
    support_labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Build one L2-normalized class prototype per class by single-pass additive bundling."""
    hv_dim = support_hvs.shape[1]
    prototypes = torch.zeros((num_classes, hv_dim), dtype=torch.float32)
    for c in range(num_classes):
        class_hvs = support_hvs[support_labels == c]
        bundled = torchhd.multiset(class_hvs).as_subclass(torch.Tensor).to(torch.float32)
        prototypes[c] = bundled
    return normalize_rows(prototypes)


def fit_error_driven(
    support_hvs: torch.Tensor,
    support_labels: torch.Tensor,
    num_classes: int,
    epochs: int,
    lr: float,
    margin: float,
    seed: int,
) -> tuple[torch.Tensor, int]:
    """Refine class prototypes inside the fixed HV space using OnlineHD-style margin updates.

    Starts from the naive additive bundle and iterates over the support set only. When a support
    hypervector is misclassified OR its cosine margin over the closest rival prototype is below
    `margin`, updates the true prototype toward h and the closest rival prototype away from h,
    weighted by (1 - cosine) as in OnlineHD.
    """
    prototypes = fit_naive_bundle(support_hvs, support_labels, num_classes).clone()
    norm_protos = normalize_rows(prototypes)
    norm_support = normalize_rows(support_hvs.to(torch.float32))
    n_support = support_hvs.shape[0]
    gen = torch.Generator().manual_seed(seed)
    total_updates = 0

    for _ in range(epochs):
        order = torch.randperm(n_support, generator=gen)
        epoch_updates = 0
        for idx in order.tolist():
            h = support_hvs[idx]
            h_norm = norm_support[idx]
            y_true = int(support_labels[idx].item())

            # Cosine scores against unit-normalized prototypes.
            sims = norm_protos @ h_norm
            s_true = float(sims[y_true].item())

            # Find highest-scoring competing class prototype.
            rival_sims = sims.clone()
            rival_sims[y_true] = -float("inf")
            y_rival = int(torch.argmax(rival_sims).item())
            s_rival = float(sims[y_rival].item())

            if (s_true - s_rival) <= margin:
                # OnlineHD-style similarity-weighted update: step size scales automatically with
                # (1 - cosine), which stays stable even when an encoder produces a narrow cone.
                w_true = max(1.0 - s_true, 1e-4)
                w_rival = max(1.0 - s_rival, 1e-4)
                prototypes[y_true] = prototypes[y_true] + (lr * w_true) * h
                prototypes[y_rival] = prototypes[y_rival] - (lr * w_rival) * h
                norm_protos[y_true] = normalize_rows(prototypes[y_true].unsqueeze(0)).squeeze(0)
                norm_protos[y_rival] = normalize_rows(prototypes[y_rival].unsqueeze(0)).squeeze(0)
                epoch_updates += 1
                total_updates += 1

        # Early stop once every support example clears the margin cleanly.
        if epoch_updates == 0:
            break

    return norm_protos, total_updates


def evaluate_prototypes(
    prototypes: torch.Tensor,
    query_hvs: torch.Tensor,
    query_labels: torch.Tensor,
    support_hvs: torch.Tensor,
    support_labels: torch.Tensor,
    num_classes: int,
    num_refinement_updates: int = 0,
) -> EvaluationResult:
    """Score query and support hypervectors against prototypes using cosine similarity."""
    query_sims = (
        torchhd.cosine_similarity(query_hvs, prototypes).as_subclass(torch.Tensor).to(torch.float32)
    )
    query_preds = torch.argmax(query_sims, dim=-1)
    accuracy = float((query_preds == query_labels).float().mean().item())

    support_sims = (
        torchhd.cosine_similarity(support_hvs, prototypes)
        .as_subclass(torch.Tensor)
        .to(torch.float32)
    )
    support_preds = torch.argmax(support_sims, dim=-1)
    support_accuracy = float((support_preds == support_labels).float().mean().item())

    # True-class similarity and margin over the closest rival prototype on queries.
    row_idx = torch.arange(query_hvs.shape[0])
    true_sims = query_sims[row_idx, query_labels]
    masked_sims = query_sims.clone()
    masked_sims[row_idx, query_labels] = -float("inf")
    best_rival_sims = masked_sims.amax(dim=-1)
    margins = true_sims - best_rival_sims

    per_class_acc: list[float] = []
    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for c in range(num_classes):
        mask = query_labels == c
        per_class_acc.append(float((query_preds[mask] == c).float().mean().item()))
    for yt, yp in zip(query_labels.tolist(), query_preds.tolist(), strict=True):
        confusion[yt][yp] += 1

    return EvaluationResult(
        accuracy=accuracy,
        support_accuracy=support_accuracy,
        mean_true_cosine=float(true_sims.mean().item()),
        mean_margin=float(margins.mean().item()),
        num_refinement_updates=num_refinement_updates,
        per_class_accuracy=per_class_acc,
        confusion_matrix=confusion,
    )


def measure_encoder_geometry(
    hvs: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> dict[str, float]:
    """Measure intrinsic class separability supplied by the encoder BEFORE any prototype learning.

    Computes:
    - within_class_cosine: average pairwise cosine similarity between distinct examples of the
      same novel class.
    - between_class_cosine: average pairwise cosine similarity between examples of different
      novel classes.
    - separation_gap: within_class_cosine - between_class_cosine (higher means the encoder prior
      already clusters novel classes cleanly before seeing a single label).
    - nearest_centroid_overlap: highest cosine similarity between any two distinct true class
      centroids (identifies how close the hardest rival class pair sits in this space).
    """
    sim_matrix = torchhd.cosine_similarity(hvs, hvs).as_subclass(torch.Tensor).to(torch.float32)
    n = hvs.shape[0]
    eye_mask = torch.eye(n, dtype=torch.bool)
    same_class = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye_mask)
    diff_class = labels.unsqueeze(0) != labels.unsqueeze(1)

    within = float(sim_matrix[same_class].mean().item())
    between = float(sim_matrix[diff_class].mean().item())

    centroids = fit_naive_bundle(hvs, labels, num_classes)
    c_sim = (
        torchhd.cosine_similarity(centroids, centroids).as_subclass(torch.Tensor).to(torch.float32)
    )
    c_eye = torch.eye(num_classes, dtype=torch.bool)
    off_diag = c_sim[~c_eye]

    return {
        "within_class_cosine": within,
        "between_class_cosine": between,
        "separation_gap": within - between,
        "mean_centroid_cosine": float(off_diag.mean().item()),
        "max_centroid_cosine": float(off_diag.max().item()),
    }
