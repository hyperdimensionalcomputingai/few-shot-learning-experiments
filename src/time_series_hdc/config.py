"""Central configuration for the synthetic time-series HDC prior-structure study.

All parameters below are documented design choices for this controlled experiment rather than
universal optima. They are kept in one place so reruns, sensitivity checks, and reports share
exact provenance.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    """Parameters controlling signal generation, encoding, storage, and evaluation."""

    # Signal window geometry (1D simulated sensor telemetry over normalized time t in [0, 1)).
    # Every generated window is z-scored (zero mean, unit std) before clamping to [-2.5, 2.5],
    # mirroring standard time-series preprocessing so no encoder can cheat using static DC offsets.
    signal_length: int = 96
    signal_clamp_min: float = -2.5
    signal_clamp_max: float = 2.5

    # Nuisance variation applied to every generated window to mirror real sensor telemetry:
    # events arrive at shifted times, vary in amplitude/width, and carry sensor noise.
    max_time_shift: float = 0.20
    amplitude_min: float = 0.80
    amplitude_max: float = 1.20
    baseline_max_abs: float = 0.15
    width_scale_min: float = 0.82
    width_scale_max: float = 1.18
    noise_std: float = 0.20

    # Hypervector dimensionality shared identically across all three prior regimes.
    # 4,096 is wide enough for clean quasi-orthogonality and bundling headroom while keeping
    # multi-seed LanceDB round-trips fast on a laptop CPU/MPS.
    hv_dim: int = 4096

    # Quantization bins for amplitude and first-difference (slope) mappings in Conditions 1 and 2.
    num_value_levels: int = 32
    num_diff_levels: int = 24
    diff_clamp_abs: float = 0.90
    num_coarse_positions: int = 12

    # Base-class pretraining budget for Condition 3's 1D CNN (strictly disjoint from novel classes).
    base_train_per_class: int = 240
    base_val_per_class: int = 60
    cnn_embedding_dim: int = 128
    cnn_epochs: int = 25
    cnn_batch_size: int = 64
    cnn_learning_rate: float = 2e-3

    # Novel-class few-shot evaluation pool (disjoint from base classes).
    # Each seed draws support sets of size k from novel_support_pool_per_class and evaluates on a
    # fixed held-out query set of novel_query_per_class examples per novel class.
    novel_support_pool_per_class: int = 60
    novel_query_per_class: int = 150
    shot_counts: tuple[int, ...] = (1, 2, 5, 10, 20, 50)
    num_seeds: int = 10
    base_seed: int = 20261215

    # Error-driven prototype refinement hyperparameters (OnlineHD-style mistake-driven updates
    # inside the fixed hypervector space; applied strictly to the k-shot support set).
    # margin = 0.0 triggers updates strictly on misclassifications so the rule adapts automatically
    # to both wide-cone and narrow-cone encoder geometries without an arbitrary margin constant.
    refinement_epochs: int = 30
    refinement_lr: float = 0.50
    refinement_margin: float = 0.0

    # Output directories relative to repository root.
    repo_root: Path = Path(__file__).resolve().parents[2]

    @property
    def lancedb_dir(self) -> Path:
        return self.repo_root / "data" / "lancedb"

    @property
    def results_dir(self) -> Path:
        return self.repo_root / "results"

    @property
    def figures_dir(self) -> Path:
        return self.repo_root / "results" / "figures"


DEFAULT_CONFIG = ExperimentConfig()
