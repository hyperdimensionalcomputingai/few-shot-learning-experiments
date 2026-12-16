"""Generate publication-quality ggplot-inspired figures from Experiment A results.

Reads saved Polars Parquet tables and JSON diagnostics from results/ and writes four figures
to results/figures/:
1. 01_novel_waveforms.png — 2x3 gallery of the six novel held-out telemetry classes.
2. 02_sample_efficiency_curves.png — Accuracy vs. shots across all 3 priors and both learners.
3. 03_mechanism_diagnostics.png — Support-vs-query memorization gap and time-shift sensitivity.
4. 04_refinement_and_ablations.png — Error-driven refinement gain + per-class breakdown at k=50.

Run with:
    uv run python time_series_hdc/scripts/03_plot_results.py
"""

import json

import matplotlib.pyplot as plt
import polars as pl
import torch
from matplotlib.lines import Line2D

from time_series_hdc.config import DEFAULT_CONFIG, ExperimentConfig
from time_series_hdc.signals import NOVEL_CLASS_DISPLAY, NOVEL_CLASS_NAMES, generate_split

# Colorblind-safe, ggplot-inspired muted palette.
ENCODER_STYLES: dict[str, dict[str, str]] = {
    "unstructured_random": {
        "label": "Unstructured HDC (random lookup)",
        "short": "Unstructured\nHDC",
        "color": "#7F8C8D",  # muted slate gray
    },
    "handcrafted_hdc": {
        "label": "Hand-designed HDC (levels + n-grams)",
        "short": "Hand-designed\nHDC",
        "color": "#D96B27",  # warm burnt orange
    },
    "neural_projected_hdc": {
        "label": "Pretrained neural prior -> HDC",
        "short": "Pretrained\nneural -> HDC",
        "color": "#1F6F8B",  # deep teal-blue
    },
}

ENCODER_ORDER = ("unstructured_random", "handcrafted_hdc", "neural_projected_hdc")


def _apply_ggplot_theme(ax: plt.Axes) -> None:
    """Apply clean ggplot2-like styling: light warm-gray panel, crisp white grid, no outer spines."""
    ax.set_facecolor("#F2F2EE")
    ax.grid(True, which="major", color="#FFFFFF", linewidth=1.1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#BDBDB7")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(colors="#333333", labelsize=9.5, length=3, width=0.8)


def plot_novel_waveforms(cfg: ExperimentConfig) -> None:
    """Figure 1: 2x3 gallery showing clean motif templates overlaid on 6 noisy/shifted realizations."""
    clean_split = generate_split(
        NOVEL_CLASS_NAMES, samples_per_class=1, cfg=cfg, seed=cfg.base_seed, apply_nuisance=False
    )
    noisy_split = generate_split(
        NOVEL_CLASS_NAMES, samples_per_class=6, cfg=cfg, seed=cfg.base_seed + 4, apply_nuisance=True
    )
    t_axis = torch.linspace(0.0, 1.0, cfg.signal_length).tolist()

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.8), sharex=True, sharey=True)
    fig.patch.set_facecolor("#FFFFFF")

    for idx, class_name in enumerate(NOVEL_CLASS_NAMES):
        ax = axes[idx // 3][idx % 3]
        _apply_ggplot_theme(ax)

        noisy_mask = noisy_split.labels == idx
        noisy_batch = noisy_split.signals[noisy_mask]
        for row in range(noisy_batch.shape[0]):
            ax.plot(
                t_axis,
                noisy_batch[row].tolist(),
                color="#1F6F8B",
                alpha=0.30,
                linewidth=1.1,
                zorder=2,
            )

        clean_sig = clean_split.signals[idx].tolist()
        ax.plot(t_axis, clean_sig, color="#1C2833", linewidth=2.0, zorder=3)
        ax.set_title(
            NOVEL_CLASS_DISPLAY[class_name],
            fontsize=10.5,
            fontweight="bold",
            color="#222222",
            loc="left",
            pad=6,
        )
        ax.set_ylim(-2.7, 2.7)
        if idx // 3 == 1:
            ax.set_xlabel("Normalized window time", fontsize=9.5, color="#333333")
        if idx % 3 == 0:
            ax.set_ylabel("Z-scored amplitude", fontsize=9.5, color="#333333")

    fig.suptitle(
        "Six held-out novel telemetry classes (unseen during neural pretraining)",
        fontsize=12.5,
        fontweight="bold",
        color="#1A1A1A",
        x=0.04,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.04,
        0.925,
        "Dark line: centered template. Translucent lines: 6 random realizations with onset shift (up to +/-20%), gain/width variation, and sensor noise.",
        fontsize=9.2,
        color="#555555",
    )
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.90))
    fig.savefig(cfg.figures_dir / "01_novel_waveforms.png", dpi=200)
    plt.close(fig)


def plot_sample_efficiency(cfg: ExperimentConfig, summary_df: pl.DataFrame) -> None:
    """Figure 2: Hero sample-efficiency curves across 3 priors x 2 prototype learners."""
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    fig.patch.set_facecolor("#FFFFFF")
    _apply_ggplot_theme(ax)

    # Chance reference line (1 / 6 novel classes = 16.7%).
    ax.axhline(
        1.0 / len(NOVEL_CLASS_NAMES), color="#999999", linestyle=":", linewidth=1.2, zorder=1
    )
    ax.text(
        1.03,
        1.0 / len(NOVEL_CLASS_NAMES) + 0.015,
        "Random chance (16.7%)",
        fontsize=8.5,
        color="#666666",
    )

    for enc in ENCODER_ORDER:
        style = ENCODER_STYLES[enc]
        for learner, ls, marker, lw, alpha_fill in (
            ("naive_bundle", "--", "o", 1.8, 0.08),
            ("error_driven", "-", "s", 2.5, 0.14),
        ):
            sub = summary_df.filter(
                (pl.col("encoder") == enc) & (pl.col("learner") == learner)
            ).sort("shots")
            shots = sub["shots"].to_list()
            means = sub["acc_mean"].to_list()
            stds = sub["acc_std"].to_list()
            lows = [max(0.0, m - s) for m, s in zip(means, stds, strict=True)]
            highs = [min(1.0, m + s) for m, s in zip(means, stds, strict=True)]

            ax.fill_between(shots, lows, highs, color=style["color"], alpha=alpha_fill, zorder=2)
            ax.plot(
                shots,
                means,
                color=style["color"],
                linestyle=ls,
                marker=marker,
                markersize=5.8,
                linewidth=lw,
                zorder=3,
            )

    ax.set_xscale("log")
    ax.set_xticks(list(cfg.shot_counts))
    ax.set_xticklabels([str(k) for k in cfg.shot_counts])
    ax.set_xlim(0.88, 56.0)
    ax.set_ylim(0.12, 1.03)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"])
    ax.set_xlabel(
        "Labeled examples per novel class (k-shot, log scale)", fontsize=10.5, color="#222222"
    )
    ax.set_ylabel(
        "Held-out novel-class accuracy (10-seed mean +/- 1 SD)", fontsize=10.5, color="#222222"
    )

    # Clean direct end-of-curve value labels at k=50 placed cleanly in the right margin.
    end_rows = summary_df.filter(pl.col("shots") == 50)
    label_specs: list[tuple[str, str, float, str]] = [
        ("neural_projected_hdc", "error_driven", +0.012, "refined"),
        ("handcrafted_hdc", "error_driven", +0.008, "refined"),
        ("handcrafted_hdc", "naive_bundle", -0.010, "naive"),
        ("neural_projected_hdc", "naive_bundle", -0.014, "naive"),
        ("unstructured_random", "naive_bundle", +0.014, "naive"),
        ("unstructured_random", "error_driven", -0.014, "refined"),
    ]
    for enc, lrn, dy, tag in label_specs:
        val = float(
            end_rows.filter((pl.col("encoder") == enc) & (pl.col("learner") == lrn))["acc_mean"][0]
        )
        ax.text(
            58.5,
            val + dy,
            f"{val * 100:.1f}% ({tag})",
            fontsize=8.7,
            color=ENCODER_STYLES[enc]["color"],
            fontweight="bold" if lrn == "error_driven" else "normal",
            va="center",
            clip_on=False,
        )

    # Custom two-part legend: color = prior regime, line style = prototype learner.
    legend_handles = [
        Line2D([0], [0], color=ENCODER_STYLES[e]["color"], lw=2.6, label=ENCODER_STYLES[e]["label"])
        for e in ENCODER_ORDER
    ] + [
        Line2D(
            [0],
            [0],
            color="#333333",
            lw=2.4,
            ls="-",
            marker="s",
            ms=5,
            label="Error-driven refinement (OnlineHD)",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            lw=1.8,
            ls="--",
            marker="o",
            ms=5,
            label="Naive additive bundling",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DCDCD6",
        fontsize=8.6,
        ncol=1,
    )

    fig.suptitle(
        "Prior structure sets the low-shot floor; refinement helps only inside separable spaces",
        fontsize=11.8,
        fontweight="bold",
        color="#1A1A1A",
        x=0.04,
        ha="left",
        y=0.97,
    )
    fig.text(
        0.04,
        0.915,
        "6 novel telemetry classes, D = 4,096 hypervectors round-tripped through LanceDB float16 (9,000 query evaluations per point).",
        fontsize=9.0,
        color="#555555",
    )
    fig.subplots_adjust(left=0.09, right=0.81, top=0.87, bottom=0.12)
    fig.savefig(cfg.figures_dir / "02_sample_efficiency_curves.png", dpi=200)
    plt.close(fig)


def plot_mechanism_diagnostics(cfg: ExperimentConfig, summary_df: pl.DataFrame) -> None:
    """Figure 3: Two-panel diagnostic — memorization gap (left) and time-shift robustness (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0))
    fig.patch.set_facecolor("#FFFFFF")
    _apply_ggplot_theme(ax1)
    _apply_ggplot_theme(ax2)

    # Panel A: Support vs Query accuracy at k = 50 (naive bundling) — exposes trivial memorization.
    sub50 = summary_df.filter((pl.col("shots") == 50) & (pl.col("learner") == "naive_bundle"))
    x_pos = list(range(len(ENCODER_ORDER)))
    width = 0.34
    sup_vals: list[float] = []
    qry_vals: list[float] = []
    for enc in ENCODER_ORDER:
        row = sub50.filter(pl.col("encoder") == enc)
        sup_vals.append(float(row["support_acc_mean"][0]))
        qry_vals.append(float(row["acc_mean"][0]))

    bars_sup = ax1.bar(
        [x - width / 2 for x in x_pos],
        sup_vals,
        width=width,
        color="#BDC3C7",
        edgecolor="#7F8C8D",
        linewidth=0.8,
        label="Support set accuracy (training shots)",
        zorder=3,
    )
    bars_qry = ax1.bar(
        [x + width / 2 for x in x_pos],
        qry_vals,
        width=width,
        color=[ENCODER_STYLES[e]["color"] for e in ENCODER_ORDER],
        edgecolor="#2C3E50",
        linewidth=0.6,
        label="Held-out query accuracy",
        zorder=3,
    )
    for bar, val in zip(bars_sup, sup_vals, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.018,
            f"{val * 100:.1f}%",
            ha="center",
            fontsize=8.5,
            color="#444444",
        )
    for bar, val in zip(bars_qry, qry_vals, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.018,
            f"{val * 100:.1f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([ENCODER_STYLES[e]["short"] for e in ENCODER_ORDER])
    ax1.set_ylim(0.0, 1.12)
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_ylabel("Accuracy (k = 50, naive bundling)", fontsize=9.8, color="#222222")
    ax1.set_title(
        "A. Trivial support memorization starves refinement",
        fontsize=10.5,
        fontweight="bold",
        color="#1A1A1A",
        loc="left",
        pad=8,
    )
    ax1.legend(
        loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#DCDCD6", fontsize=8.4
    )

    # Panel B: Time-shift sensitivity at k = 20 (error-driven) — small shift vs large shift.
    sub20 = summary_df.filter((pl.col("shots") == 20) & (pl.col("learner") == "error_driven"))
    small_vals: list[float] = []
    large_vals: list[float] = []
    for enc in ENCODER_ORDER:
        row = sub20.filter(pl.col("encoder") == enc)
        small_vals.append(float(row["small_shift_acc_mean"][0]))
        large_vals.append(float(row["large_shift_acc_mean"][0]))

    bars_sm = ax2.bar(
        [x - width / 2 for x in x_pos],
        small_vals,
        width=width,
        color=[ENCODER_STYLES[e]["color"] for e in ENCODER_ORDER],
        alpha=0.92,
        label="Small shift (|dt| <= 0.08)",
        zorder=3,
    )
    bars_lg = ax2.bar(
        [x + width / 2 for x in x_pos],
        large_vals,
        width=width,
        color=[ENCODER_STYLES[e]["color"] for e in ENCODER_ORDER],
        alpha=0.45,
        hatch="//",
        edgecolor="#333333",
        linewidth=0.6,
        label="Large shift (|dt| > 0.12)",
        zorder=3,
    )
    for bar, val in zip(bars_sm, small_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.018,
            f"{val * 100:.1f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )
    for bar, val in zip(bars_lg, large_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.018,
            f"{val * 100:.1f}%",
            ha="center",
            fontsize=8.5,
            color="#333333",
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([ENCODER_STYLES[e]["short"] for e in ENCODER_ORDER])
    ax2.set_ylim(0.0, 1.12)
    ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_ylabel("Query accuracy (k = 20, error-driven)", fontsize=9.8, color="#222222")
    ax2.set_title(
        "B. Why unstructured lookup fails: onset-shift fragility",
        fontsize=10.5,
        fontweight="bold",
        color="#1A1A1A",
        loc="left",
        pad=8,
    )
    ax2.legend(
        loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#DCDCD6", fontsize=8.4
    )

    fig.suptitle(
        "Mechanistic diagnostics: what limits each fixed-encoder space",
        fontsize=12.2,
        fontweight="bold",
        color="#1A1A1A",
        x=0.03,
        ha="left",
        y=0.98,
    )
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.93))
    fig.savefig(cfg.figures_dir / "03_mechanism_diagnostics.png", dpi=200)
    plt.close(fig)


def plot_refinement_and_classes(
    cfg: ExperimentConfig,
    summary_df: pl.DataFrame,
    diagnostics: dict[str, object],
) -> None:
    """Figure 4: Left = refinement gain (+ centering ablation); Right = per-class accuracy at k=50."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    _apply_ggplot_theme(ax1)
    _apply_ggplot_theme(ax2)

    # Panel A: Error-driven minus Naive accuracy delta (percentage points) across k.
    ax1.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0, zorder=1)
    for enc in ENCODER_ORDER:
        naive_sub = summary_df.filter(
            (pl.col("encoder") == enc) & (pl.col("learner") == "naive_bundle")
        ).sort("shots")
        ref_sub = summary_df.filter(
            (pl.col("encoder") == enc) & (pl.col("learner") == "error_driven")
        ).sort("shots")
        shots = naive_sub["shots"].to_list()
        deltas = [
            (r - n) * 100.0
            for r, n in zip(
                ref_sub["acc_mean"].to_list(), naive_sub["acc_mean"].to_list(), strict=True
            )
        ]
        ax1.plot(
            shots,
            deltas,
            color=ENCODER_STYLES[enc]["color"],
            marker="s",
            linewidth=2.3,
            markersize=6,
            label=ENCODER_STYLES[enc]["label"],
            zorder=3,
        )

    # Overlay mean-centered Hand-designed HDC refinement gain from ablations.
    ablations = diagnostics["ablation_summary"]
    cent_rows = sorted(
        [r for r in ablations if r["ablation"] == "handcrafted_centered"],
        key=lambda r: r["shots"],
    )
    if cent_rows:
        c_shots = [r["shots"] for r in cent_rows]
        c_deltas = [(r["refined_acc_mean"] - r["naive_acc_mean"]) * 100.0 for r in cent_rows]
        ax1.plot(
            c_shots,
            c_deltas,
            color="#D96B27",
            linestyle=":",
            marker="^",
            markersize=7.2,
            linewidth=2.0,
            label="Hand-designed HDC (support-centered ablation)",
            zorder=4,
        )

    ax1.set_xscale("log")
    ax1.set_xticks(list(cfg.shot_counts))
    ax1.set_xticklabels([str(k) for k in cfg.shot_counts])
    ax1.set_xlabel("Labeled examples per novel class (k-shot)", fontsize=9.8, color="#222222")
    ax1.set_ylabel("Refinement gain: Error-driven - Naive (pp)", fontsize=9.8, color="#222222")
    ax1.set_title(
        "A. Error-driven refinement gain across encoders",
        fontsize=10.5,
        fontweight="bold",
        color="#1A1A1A",
        loc="left",
        pad=8,
    )
    ax1.legend(
        loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#DCDCD6", fontsize=8.1
    )

    # Panel B: Per-class accuracy dumbbell at k = 50 for Hand-designed vs Pretrained neural -> HDC.
    y_pos = list(range(len(NOVEL_CLASS_NAMES)))
    sub50 = summary_df.filter(pl.col("shots") == 50)

    for enc_offset, enc in ((-0.16, "handcrafted_hdc"), (+0.16, "neural_projected_hdc")):
        col_color = ENCODER_STYLES[enc]["color"]
        naive_row = sub50.filter((pl.col("encoder") == enc) & (pl.col("learner") == "naive_bundle"))
        ref_row = sub50.filter((pl.col("encoder") == enc) & (pl.col("learner") == "error_driven"))
        for idx, cname in enumerate(NOVEL_CLASS_NAMES):
            n_acc = float(naive_row[f"class_acc_{cname}_mean"][0]) * 100.0
            r_acc = float(ref_row[f"class_acc_{cname}_mean"][0]) * 100.0
            y = idx + enc_offset
            ax2.plot([n_acc, r_acc], [y, y], color=col_color, linewidth=2.2, alpha=0.85, zorder=2)
            ax2.scatter(
                [n_acc],
                [y],
                facecolors="#FFFFFF",
                edgecolors=col_color,
                linewidths=1.8,
                s=52,
                zorder=3,
            )
            ax2.scatter([r_acc], [y], color=col_color, s=56, zorder=4)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([NOVEL_CLASS_DISPLAY[c] for c in NOVEL_CLASS_NAMES])
    ax2.invert_yaxis()
    ax2.set_xlim(52, 102)
    ax2.set_xlabel("Per-class query accuracy at k = 50 (%)", fontsize=9.8, color="#222222")
    ax2.set_title(
        "B. Which waveforms refinement rescues (k = 50)",
        fontsize=10.5,
        fontweight="bold",
        color="#1A1A1A",
        loc="left",
        pad=8,
    )
    panel_b_handles = [
        Line2D([0], [0], color="#D96B27", lw=2.2, label="Hand-designed HDC"),
        Line2D([0], [0], color="#1F6F8B", lw=2.2, label="Pretrained neural -> HDC"),
        Line2D(
            [0],
            [0],
            color="#444444",
            lw=0,
            marker="o",
            mfc="#FFFFFF",
            mec="#444444",
            ms=6.5,
            label="Naive bundling",
        ),
        Line2D(
            [0],
            [0],
            color="#444444",
            lw=0,
            marker="o",
            mfc="#444444",
            ms=6.5,
            label="Error-driven refinement",
        ),
    ]
    ax2.legend(
        handles=panel_b_handles,
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DCDCD6",
        fontsize=8.1,
    )

    fig.suptitle(
        "Where prototype refinement works, where cone geometry resists it, and which classes move",
        fontsize=11.8,
        fontweight="bold",
        color="#1A1A1A",
        x=0.03,
        ha="left",
        y=0.98,
    )
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.93))
    fig.savefig(cfg.figures_dir / "04_refinement_and_ablations.png", dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = DEFAULT_CONFIG
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pl.read_parquet(cfg.results_dir / "experiment_a_summary.parquet")
    with (cfg.results_dir / "diagnostics.json").open("r", encoding="utf-8") as f:
        diagnostics = json.load(f)

    plot_novel_waveforms(cfg)
    plot_sample_efficiency(cfg, summary_df)
    plot_mechanism_diagnostics(cfg, summary_df)
    plot_refinement_and_classes(cfg, summary_df, diagnostics)
    print(f"Wrote 4 figures to {cfg.figures_dir}")


if __name__ == "__main__":
    main()
