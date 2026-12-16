"""Synthetic 1D sensor telemetry generator with disjoint base and novel classes.

Base classes (10 families) are used exclusively to pretrain Condition 3's 1D CNN encoder.
Novel classes (6 families) are strictly held out from pretraining and used to evaluate few-shot
learning across all three prior regimes under identical nuisance variation (time shift, gain,
baseline drift, width warp, and Gaussian noise).
"""

import math
from dataclasses import dataclass

import torch

from time_series_hdc.config import ExperimentConfig

BASE_CLASS_NAMES: tuple[str, ...] = (
    "base_sine_low",
    "base_sine_high",
    "base_ramp_up",
    "base_ramp_down",
    "base_step_up",
    "base_single_pulse_pos",
    "base_single_pulse_neg",
    "base_exp_decay",
    "base_triangle_wave",
    "base_square_burst",
)

NOVEL_CLASS_NAMES: tuple[str, ...] = (
    "novel_step_drop",
    "novel_double_peak",
    "novel_damped_ring",
    "novel_dip_recover",
    "novel_chirp_burst",
    "novel_asym_sawtooth",
)

NOVEL_CLASS_DISPLAY: dict[str, str] = {
    "novel_step_drop": "Step drop",
    "novel_double_peak": "Double peak",
    "novel_damped_ring": "Damped ring",
    "novel_dip_recover": "Dip + recovery",
    "novel_chirp_burst": "Chirp burst",
    "novel_asym_sawtooth": "Asymmetric sawtooth",
}


@dataclass(frozen=True)
class SignalSplit:
    """Container for generated 1D telemetry windows and typed metadata."""

    signals: torch.Tensor  # shape [N, T], float32
    labels: torch.Tensor  # shape [N], int64
    class_names: tuple[str, ...]
    time_shifts: torch.Tensor  # shape [N], float32


def _sample_uniform(
    n: int,
    low: float,
    high: float,
    generator: torch.Generator,
) -> torch.Tensor:
    return low + (high - low) * torch.rand((n, 1), generator=generator, dtype=torch.float32)


def _generate_waveform_batch(
    class_name: str,
    n_samples: int,
    cfg: ExperimentConfig,
    generator: torch.Generator,
    apply_nuisance: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a batch of 1D waveforms for a single named signal family."""
    t_grid = torch.linspace(0.0, 1.0, cfg.signal_length, dtype=torch.float32).unsqueeze(0)

    if apply_nuisance:
        shift = _sample_uniform(n_samples, -cfg.max_time_shift, cfg.max_time_shift, generator)
        gain = _sample_uniform(n_samples, cfg.amplitude_min, cfg.amplitude_max, generator)
        baseline = _sample_uniform(
            n_samples, -cfg.baseline_max_abs, cfg.baseline_max_abs, generator
        )
        width = _sample_uniform(n_samples, cfg.width_scale_min, cfg.width_scale_max, generator)
        phase = _sample_uniform(n_samples, 0.0, 2.0 * math.pi, generator)
    else:
        shift = torch.zeros((n_samples, 1), dtype=torch.float32)
        gain = torch.ones((n_samples, 1), dtype=torch.float32)
        baseline = torch.zeros((n_samples, 1), dtype=torch.float32)
        width = torch.ones((n_samples, 1), dtype=torch.float32)
        phase = torch.zeros((n_samples, 1), dtype=torch.float32)

    # Shifted & mildly time-warped coordinate centered around t = 0.5.
    u = (t_grid - (0.5 + shift)) / width

    # --- Base classes (used only for pretraining Condition 3's CNN) ---
    if class_name == "base_sine_low":
        raw = 0.9 * torch.sin(2.0 * math.pi * 2.5 * t_grid / width + phase)
    elif class_name == "base_sine_high":
        raw = 0.9 * torch.sin(2.0 * math.pi * 7.0 * t_grid / width + phase)
    elif class_name == "base_ramp_up":
        raw = torch.clamp(2.2 * u, -0.95, 0.95)
    elif class_name == "base_ramp_down":
        raw = torch.clamp(-2.2 * u, -0.95, 0.95)
    elif class_name == "base_step_up":
        raw = 0.9 * torch.tanh(22.0 * u)
    elif class_name == "base_single_pulse_pos":
        raw = 1.45 * torch.exp(-0.5 * (u / 0.085) ** 2) - 0.25
    elif class_name == "base_single_pulse_neg":
        raw = -1.45 * torch.exp(-0.5 * (u / 0.085) ** 2) + 0.25
    elif class_name == "base_exp_decay":
        onset = torch.sigmoid(35.0 * (u + 0.15))
        decay = torch.exp(-4.5 * torch.clamp(u + 0.15, min=0.0))
        raw = 1.35 * onset * decay - 0.20
    elif class_name == "base_triangle_wave":
        # Continuous periodic triangle wave (~3 cycles).
        raw = (
            0.95
            * (2.0 / math.pi)
            * torch.asin(torch.sin(2.0 * math.pi * 3.0 * t_grid / width + phase))
        )
    elif class_name == "base_square_burst":
        left = torch.sigmoid(40.0 * (u + 0.14))
        right = torch.sigmoid(40.0 * (0.14 - u))
        raw = 1.25 * (left * right) - 0.30

    # --- Novel held-out classes (unseen during pretraining) ---
    elif class_name == "novel_step_drop":
        # Sharp downward cliff with brief negative undershoot after the drop.
        drop = -0.85 * torch.tanh(24.0 * u)
        undershoot = -0.45 * torch.exp(-0.5 * ((u - 0.07) / 0.045) ** 2)
        raw = drop + undershoot
    elif class_name == "novel_double_peak":
        # Twin positive spikes separated by ~0.18 normalized time units (chatter/bounce motif).
        p1 = 1.35 * torch.exp(-0.5 * ((u + 0.09) / 0.048) ** 2)
        p2 = 1.20 * torch.exp(-0.5 * ((u - 0.09) / 0.048) ** 2)
        raw = p1 + p2 - 0.30
    elif class_name == "novel_damped_ring":
        # Impulse-triggered decaying oscillation starting near t = 0.35 + shift.
        tau = u + 0.16
        envelope = torch.sigmoid(35.0 * tau) * torch.exp(-3.8 * torch.clamp(tau, min=0.0))
        raw = 1.35 * envelope * torch.sin(2.0 * math.pi * 6.5 * torch.clamp(tau, min=0.0))
    elif class_name == "novel_dip_recover":
        # Sharp transient dip followed by an elevated post-fault recovery plateau.
        dip = -1.25 * torch.exp(-0.5 * ((u + 0.08) / 0.055) ** 2)
        plateau = 0.70 * torch.sigmoid(22.0 * (u - 0.06))
        raw = dip + plateau - 0.15
    elif class_name == "novel_chirp_burst":
        # Localized rising-frequency oscillation packet (frequency sweep inside a Gaussian window).
        env = torch.exp(-0.5 * (u / 0.22) ** 2)
        inst_phase = 2.0 * math.pi * (3.0 * u + 10.0 * (u**2))
        raw = 1.20 * env * torch.cos(inst_phase)
    elif class_name == "novel_asym_sawtooth":
        # Slow charging rise over ~0.40 time units followed by an abrupt discharge drop.
        z = u + 0.20
        rise_gate = torch.sigmoid(30.0 * z) * torch.sigmoid(35.0 * (0.40 - z))
        ramp = 3.2 * torch.clamp(z, 0.0, 0.40)
        raw = ramp * rise_gate - 0.35
    else:
        raise ValueError(f"Unknown synthetic signal class: {class_name}")

    signal = gain * raw + baseline
    if apply_nuisance:
        noise = cfg.noise_std * torch.randn(
            (n_samples, cfg.signal_length), generator=generator, dtype=torch.float32
        )
        signal = signal + noise

    # Per-window z-score normalization (standard in time-series benchmarks like UCR): removes
    # trivial static DC/scale shortcuts so encoders must capture temporal shape and transitions.
    mean = signal.mean(dim=-1, keepdim=True)
    std = signal.std(dim=-1, keepdim=True).clamp(min=1e-4)
    signal = (signal - mean) / std

    signal = torch.clamp(signal, cfg.signal_clamp_min, cfg.signal_clamp_max)
    return signal, shift.squeeze(1)


def generate_split(
    class_names: tuple[str, ...],
    samples_per_class: int,
    cfg: ExperimentConfig,
    seed: int,
    apply_nuisance: bool = True,
) -> SignalSplit:
    """Generate a balanced split across the requested signal classes."""
    generator = torch.Generator().manual_seed(seed)
    all_signals: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_shifts: list[torch.Tensor] = []

    for label_idx, class_name in enumerate(class_names):
        batch, shifts = _generate_waveform_batch(
            class_name=class_name,
            n_samples=samples_per_class,
            cfg=cfg,
            generator=generator,
            apply_nuisance=apply_nuisance,
        )
        all_signals.append(batch)
        all_labels.append(torch.full((samples_per_class,), label_idx, dtype=torch.int64))
        all_shifts.append(shifts)

    return SignalSplit(
        signals=torch.cat(all_signals, dim=0),
        labels=torch.cat(all_labels, dim=0),
        class_names=class_names,
        time_shifts=torch.cat(all_shifts, dim=0),
    )
