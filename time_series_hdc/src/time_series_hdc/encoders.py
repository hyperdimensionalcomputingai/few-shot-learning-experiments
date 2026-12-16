"""Three prior-regime encoders mapping 1D time-series windows into D-dimensional hypervectors.

All three encoders produce unit-normalized torch.float32 hypervectors of the exact same width D:
1. UnstructuredRandomEncoder: orthogonal random value and position vectors (weak/unstructured prior).
2. HandcraftedHDCEncoder: correlated level vectors for amplitude, first-difference slope, local
   temporal 3-grams via permutation (rho), and coarse correlated temporal position (explicit
   domain-engineered HDC prior).
3. PretrainedNeuralHDCEncoder: compact 1D CNN pretrained strictly on disjoint base classes, frozen,
   and projected into hypervector space via one seeded, fixed Rademacher (+1/-1) matrix.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torchhd
from torch import nn

from time_series_hdc.config import ExperimentConfig
from time_series_hdc.prototypes import normalize_rows
from time_series_hdc.signals import SignalSplit


def _quantize_to_bins(
    values: torch.Tensor,
    low: float,
    high: float,
    num_bins: int,
) -> torch.Tensor:
    """Map continuous float32 values linearly into integer bin indices in [0, num_bins - 1]."""
    scaled = (values - low) / (high - low)
    clipped = torch.clamp(scaled, 0.0, 1.0)
    indices = torch.floor(clipped * (num_bins - 1) + 0.5).to(torch.int64)
    return torch.clamp(indices, 0, num_bins - 1)


class UnstructuredRandomEncoder:
    """Condition 1: Weak prior using independent random vectors for every value bin and timestep.

    Adjacent amplitude bins are quasi-orthogonal, and shifting a motif by even one timestep binds
    it to an unrelated random position vector. This tests what HDC prototype learning looks like
    when the encoder supplies almost no geometric continuity prior.
    """

    name: str = "unstructured_random"
    display_name: str = "Unstructured HDC (random lookup)"

    def __init__(self, cfg: ExperimentConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed
        gen = torch.Generator().manual_seed(seed)
        # MAP bipolar (+1 / -1) independent basis vectors in float32.
        self.value_vectors = torchhd.random(
            cfg.num_value_levels, cfg.hv_dim, vsa="MAP", dtype=torch.float32, generator=gen
        )
        self.position_vectors = torchhd.random(
            cfg.signal_length, cfg.hv_dim, vsa="MAP", dtype=torch.float32, generator=gen
        )

    def encode(self, signals: torch.Tensor) -> torch.Tensor:
        """Encode [N, T] signals into [N, D] unit-normalized float32 hypervectors."""
        bins = _quantize_to_bins(
            signals, self.cfg.signal_clamp_min, self.cfg.signal_clamp_max, self.cfg.num_value_levels
        )
        # Look up value hypervectors: [N, T, D]
        val_hvs = self.value_vectors[bins]
        # Bind each timestep with its orthogonal random position hypervector: [N, T, D]
        bound = torchhd.bind(val_hvs, self.position_vectors.unsqueeze(0))
        # Bundle across all T timesteps using TorchHD multiset.
        bundled = torchhd.multiset(bound)
        return normalize_rows(bundled.as_subclass(torch.Tensor).to(torch.float32))


class HandcraftedHDCEncoder:
    """Condition 2: Domain-engineered HDC temporal encoder (deliberately non-strawman).

    Supplies explicit continuous and temporal inductive biases without any neural pretraining:
    - Correlated level hypervectors for signal amplitude (nearby values share coordinates).
    - Correlated level hypervectors for local slope (first difference x_{t+1} - x_t).
    - Shift-invariant local temporal 3-grams using permutation (rho) at lags 0, 2, 4 timesteps
      to capture local curvature/motifs regardless of onset shift.
    - Coarse correlated temporal position (level vectors across 12 coarse time segments) bound to
      value and slope so rough before/after sequence order survives modest onset jitter.
    """

    name: str = "handcrafted_hdc"
    display_name: str = "Hand-designed HDC (levels + temporal n-grams)"

    def __init__(self, cfg: ExperimentConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed
        gen = torch.Generator().manual_seed(seed)

        # Correlated level hypervectors: adjacent bins flip only a small fraction of coordinates.
        self.value_levels = torchhd.level(
            cfg.num_value_levels, cfg.hv_dim, vsa="MAP", dtype=torch.float32, generator=gen
        )
        self.diff_levels = torchhd.level(
            cfg.num_diff_levels, cfg.hv_dim, vsa="MAP", dtype=torch.float32, generator=gen
        )
        self.coarse_pos_levels = torchhd.level(
            cfg.num_coarse_positions, cfg.hv_dim, vsa="MAP", dtype=torch.float32, generator=gen
        )

        # Orthogonal role hypervectors separate the four bundled feature channels cleanly.
        roles = torchhd.random(4, cfg.hv_dim, vsa="MAP", dtype=torch.float32, generator=gen)
        self.role_val_ngram = roles[0]
        self.role_diff_ngram = roles[1]
        self.role_coarse_val = roles[2]
        self.role_coarse_diff = roles[3]

        # Precompute mapping from each timestep 0..T-1 to its coarse temporal segment index.
        self.coarse_indices = (
            torch.linspace(0, cfg.num_coarse_positions - 1, cfg.signal_length, dtype=torch.float32)
            .round()
            .to(torch.int64)
        )

    def encode(self, signals: torch.Tensor) -> torch.Tensor:
        """Encode [N, T] signals into [N, D] unit-normalized float32 hypervectors."""
        # First-difference slope padded at t=0 with zero change.
        diffs = torch.zeros_like(signals)
        diffs[:, 1:] = signals[:, 1:] - signals[:, :-1]

        val_bins = _quantize_to_bins(
            signals, self.cfg.signal_clamp_min, self.cfg.signal_clamp_max, self.cfg.num_value_levels
        )
        diff_bins = _quantize_to_bins(
            diffs, -self.cfg.diff_clamp_abs, self.cfg.diff_clamp_abs, self.cfg.num_diff_levels
        )

        val_hvs = self.value_levels[val_bins]  # [N, T, D]
        diff_hvs = self.diff_levels[diff_bins]  # [N, T, D]

        # Channel 1: Shift-invariant local amplitude 3-grams at stride 2:
        # h_v(t) \otimes \rho(h_v(t+2)) \otimes \rho^2(h_v(t+4)).
        v0 = val_hvs[:, :-4, :]
        v1 = torchhd.permute(val_hvs[:, 2:-2, :], shifts=1)
        v2 = torchhd.permute(val_hvs[:, 4:, :], shifts=2)
        val_ngrams = normalize_rows(
            torchhd.multiset(torchhd.bind(torchhd.bind(v0, v1), v2))
            .as_subclass(torch.Tensor)
            .to(torch.float32)
        )

        # Channel 2: Shift-invariant local slope 3-grams at stride 2 capture peaks, cliffs, and
        # oscillatory reversals regardless of onset timing.
        d0 = diff_hvs[:, :-4, :]
        d1 = torchhd.permute(diff_hvs[:, 2:-2, :], shifts=1)
        d2 = torchhd.permute(diff_hvs[:, 4:, :], shifts=2)
        diff_ngrams = normalize_rows(
            torchhd.multiset(torchhd.bind(torchhd.bind(d0, d1), d2))
            .as_subclass(torch.Tensor)
            .to(torch.float32)
        )

        # Channels 3 & 4: Coarse correlated temporal profile preserves approximate early-vs-late
        # ordering (e.g., dip-then-plateau) while remaining smooth across time shifts.
        pos_hvs = self.coarse_pos_levels[self.coarse_indices].unsqueeze(0)  # [1, T, D]
        coarse_val = normalize_rows(
            torchhd.multiset(torchhd.bind(val_hvs, pos_hvs))
            .as_subclass(torch.Tensor)
            .to(torch.float32)
        )
        coarse_diff = normalize_rows(
            torchhd.multiset(torchhd.bind(diff_hvs, pos_hvs))
            .as_subclass(torch.Tensor)
            .to(torch.float32)
        )

        # Combine channels with orthogonal roles so each channel contributes equal variance.
        combined = (
            torchhd.bind(val_ngrams, self.role_val_ngram)
            + torchhd.bind(diff_ngrams, self.role_diff_ngram)
            + torchhd.bind(coarse_val, self.role_coarse_val)
            + torchhd.bind(coarse_diff, self.role_coarse_diff)
        )
        return normalize_rows(combined.as_subclass(torch.Tensor).to(torch.float32))


class SignalCNN1D(nn.Module):
    """Compact 1D convolutional backbone pretrained strictly on disjoint base signal classes."""

    def __init__(self, embedding_dim: int, num_base_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.ReLU(),
        )
        # Concatenate global average pooling and global max pooling so both sustained regimes
        # (ramps, plateaus) and localized transients (spikes, chirps) survive pooling.
        self.embed_proj = nn.Sequential(
            nn.Linear(96 * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, num_base_classes)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized [N, embedding_dim] float32 feature vectors."""
        # x: [N, T] -> [N, 1, T]
        feat = self.features(x.unsqueeze(1))
        pooled = torch.cat([feat.mean(dim=-1), feat.amax(dim=-1)], dim=-1)
        emb = self.embed_proj(pooled)
        return F.normalize(emb, p=2, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_embedding(x))


@dataclass(frozen=True)
class PretrainingReport:
    """Summary metrics from base-class pretraining of Condition 3's frozen CNN."""

    base_val_accuracy: float
    final_train_loss: float
    device: str


class PretrainedNeuralHDCEncoder:
    """Condition 3: Frozen base-pretrained 1D CNN projected via one fixed Rademacher matrix.

    The CNN learns reusable local temporal filters strictly on the 10 disjoint base classes.
    Once frozen, its 128-d L2-normalized embeddings are projected into D-dimensional hypervectors
    using one seeded Rademacher (+1 / -1) matrix scaled by 1 / sqrt(embedding_dim).
    """

    name: str = "neural_projected_hdc"
    display_name: str = "Pretrained neural prior -> HDC"

    def __init__(
        self,
        cfg: ExperimentConfig,
        num_base_classes: int,
        model_seed: int,
        projection_seed: int,
        bipolarize: bool = False,
    ) -> None:
        self.cfg = cfg
        self.model_seed = model_seed
        self.projection_seed = projection_seed
        self.bipolarize = bipolarize

        with torch.random.fork_rng():
            torch.manual_seed(model_seed)
            self.model = SignalCNN1D(cfg.cnn_embedding_dim, num_base_classes)

        # One seeded, fixed Rademacher projection matrix R in {-1, +1}^{D x d}.
        proj_gen = torch.Generator().manual_seed(projection_seed)
        rademacher_bits = torch.randint(
            0, 2, (cfg.hv_dim, cfg.cnn_embedding_dim), generator=proj_gen, dtype=torch.int64
        )
        self.rademacher_matrix = (2.0 * rademacher_bits.to(torch.float32) - 1.0) / math.sqrt(
            cfg.cnn_embedding_dim
        )
        self.pretraining_report: PretrainingReport | None = None

    def fit_base_classes(
        self,
        train_split: SignalSplit,
        val_split: SignalSplit,
    ) -> PretrainingReport:
        """Train the 1D CNN strictly on base classes, then freeze every parameter."""
        # CPU training for this small 1D CNN over ~2,400 length-96 windows takes <2 seconds and
        # stays 100% deterministic across runs without MPS nondeterminism.
        device = torch.device("cpu")
        self.model.to(device)
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.cnn_learning_rate)
        loader_gen = torch.Generator().manual_seed(self.model_seed + 17)

        x_train = train_split.signals.to(device)
        y_train = train_split.labels.to(device)
        n_train = x_train.shape[0]
        final_loss = 0.0

        for _ in range(self.cfg.cnn_epochs):
            perm = torch.randperm(n_train, generator=loader_gen)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_train, self.cfg.cnn_batch_size):
                idx = perm[start : start + self.cfg.cnn_batch_size]
                optimizer.zero_grad()
                logits = self.model(x_train[idx])
                loss = F.cross_entropy(logits, y_train[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            final_loss = epoch_loss / max(n_batches, 1)

        # Freeze backbone completely before touching any novel-class example.
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        with torch.no_grad():
            val_logits = self.model(val_split.signals.to(device))
            val_preds = val_logits.argmax(dim=-1)
            val_acc = float((val_preds == val_split.labels.to(device)).float().mean().item())

        report = PretrainingReport(
            base_val_accuracy=val_acc,
            final_train_loss=final_loss,
            device=str(device),
        )
        self.pretraining_report = report
        return report

    def encode(self, signals: torch.Tensor, bipolarize: bool | None = None) -> torch.Tensor:
        """Project frozen CNN embeddings into [N, D] unit-normalized float32 hypervectors."""
        use_bipolar = self.bipolarize if bipolarize is None else bipolarize
        self.model.eval()
        with torch.no_grad():
            emb = self.model.extract_embedding(signals.to(torch.float32))
            projected = emb @ self.rademacher_matrix.T
            if use_bipolar:
                # Optional sign quantization diagnostic (0 mapped to +1).
                projected = torch.where(
                    projected >= 0.0,
                    torch.ones_like(projected),
                    -torch.ones_like(projected),
                )
            return normalize_rows(projected.to(torch.float32))
