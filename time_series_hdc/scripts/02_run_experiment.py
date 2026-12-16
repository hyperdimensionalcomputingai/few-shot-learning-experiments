"""Full multi-seed Experiment A sweep and mechanistic diagnostics.

Compares three prior-regime encoders (Unstructured HDC, Hand-designed HDC, and Pretrained neural
prior -> HDC) under two fixed-encoder prototype learners (Naive additive bundling and OnlineHD
error-driven prototype refinement) across 10 random seeds and 6 shot counts (1, 2, 5, 10, 20, 50).

All encoded hypervectors are stored in LanceDB as explicit pa.float16() fixed-size lists and cast
back to torch.float32 at read time. Raw measurements, aggregated summaries, confusion matrices,
shift-sensitivity breakdowns, quantization fidelity checks, and targeted mechanistic ablations are
saved under results/.

Run with:
    uv run python time_series_hdc/scripts/02_run_experiment.py
"""

import json
import time
from dataclasses import asdict
from pathlib import Path

import polars as pl
import torch
import torchhd

from time_series_hdc.config import DEFAULT_CONFIG, ExperimentConfig
from time_series_hdc.encoders import (
    HandcraftedHDCEncoder,
    PretrainedNeuralHDCEncoder,
    UnstructuredRandomEncoder,
)
from time_series_hdc.prototypes import (
    evaluate_prototypes,
    fit_error_driven,
    fit_naive_bundle,
    measure_encoder_geometry,
    normalize_rows,
    select_k_shots,
)
from time_series_hdc.signals import BASE_CLASS_NAMES, NOVEL_CLASS_NAMES, generate_split
from time_series_hdc.storage import (
    measure_quantization_drift,
    read_hypervectors_table,
    write_hypervectors_table,
)


def _shift_stratified_accuracy(
    prototypes: torch.Tensor,
    query_hvs: torch.Tensor,
    query_labels: torch.Tensor,
    query_shifts: torch.Tensor,
) -> tuple[float, float]:
    """Compute query accuracy separately on small shifts (|dt| <= 0.08) vs large shifts (> 0.12)."""
    sims = (
        torchhd.cosine_similarity(query_hvs, prototypes).as_subclass(torch.Tensor).to(torch.float32)
    )
    preds = torch.argmax(sims, dim=-1)
    correct = (preds == query_labels).to(torch.float32)
    abs_shift = query_shifts.abs()
    small_mask = abs_shift <= 0.08
    large_mask = abs_shift > 0.12
    small_acc = float(correct[small_mask].mean().item()) if small_mask.any() else float("nan")
    large_acc = float(correct[large_mask].mean().item()) if large_mask.any() else float("nan")
    return small_acc, large_acc


def _prediction_agreement(
    protos_a: torch.Tensor,
    queries_a: torch.Tensor,
    protos_b: torch.Tensor,
    queries_b: torch.Tensor,
) -> float:
    """Fraction of queries receiving identical predicted class labels across two representations."""
    preds_a = torch.argmax(torchhd.cosine_similarity(queries_a, protos_a), dim=-1)
    preds_b = torch.argmax(torchhd.cosine_similarity(queries_b, protos_b), dim=-1)
    return float((preds_a == preds_b).to(torch.float32).mean().item())


def run_experiment(cfg: ExperimentConfig) -> None:
    t0 = time.perf_counter()
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(cfg.lancedb_dir) / "experiment_a"
    num_novel = len(NOVEL_CLASS_NAMES)
    num_base = len(BASE_CLASS_NAMES)

    raw_rows: list[dict[str, object]] = []
    geometry_rows: list[dict[str, object]] = []
    quant_rows: list[dict[str, object]] = []
    pretrain_rows: list[dict[str, object]] = []
    ablation_rows: list[dict[str, object]] = []

    # Accumulate confusion matrices across all seeds for key shot counts (k = 1, 5, 50).
    confusion_shots = (1, 5, 50)
    encoder_names = ("unstructured_random", "handcrafted_hdc", "neural_projected_hdc")
    learners = ("naive_bundle", "error_driven")
    confusions: dict[str, dict[str, dict[int, list[list[int]]]]] = {
        enc: {
            lrn: {
                k: [[0 for _ in range(num_novel)] for _ in range(num_novel)]
                for k in confusion_shots
            }
            for lrn in learners
        }
        for enc in encoder_names
    }

    for seed_idx in range(cfg.num_seeds):
        seed = cfg.base_seed + seed_idx * 100
        seed_t0 = time.perf_counter()

        # Generate independent base and novel splits for this seed.
        base_train = generate_split(BASE_CLASS_NAMES, cfg.base_train_per_class, cfg, seed=seed + 1)
        base_val = generate_split(BASE_CLASS_NAMES, cfg.base_val_per_class, cfg, seed=seed + 2)
        novel_sup = generate_split(
            NOVEL_CLASS_NAMES, cfg.novel_support_pool_per_class, cfg, seed=seed + 3
        )
        novel_qry = generate_split(NOVEL_CLASS_NAMES, cfg.novel_query_per_class, cfg, seed=seed + 4)

        # Initialize all three prior encoders for this seed.
        enc_unstructured = UnstructuredRandomEncoder(cfg, seed=seed + 10)
        enc_handcrafted = HandcraftedHDCEncoder(cfg, seed=seed + 20)
        enc_neural = PretrainedNeuralHDCEncoder(
            cfg=cfg,
            num_base_classes=num_base,
            model_seed=seed + 30,
            projection_seed=seed + 31,
            bipolarize=False,
        )
        pt_report = enc_neural.fit_base_classes(base_train, base_val)
        pretrain_rows.append(
            {
                "seed": seed,
                "base_val_accuracy": pt_report.base_val_accuracy,
                "final_train_loss": pt_report.final_train_loss,
            }
        )

        # Shared concatenated arrays for LanceDB write.
        all_signals = torch.cat([novel_sup.signals, novel_qry.signals], dim=0)
        all_labels = torch.cat([novel_sup.labels, novel_qry.labels], dim=0)
        all_shifts = torch.cat([novel_sup.time_shifts, novel_qry.time_shifts], dim=0)
        n_sup = novel_sup.signals.shape[0]
        n_qry = novel_qry.signals.shape[0]
        splits = ["support_pool"] * n_sup + ["query"] * n_qry
        class_names = [NOVEL_CLASS_NAMES[int(y)] for y in all_labels.tolist()]

        for encoder in (enc_unstructured, enc_handcrafted, enc_neural):
            raw_hvs_f32 = encoder.encode(all_signals)
            raw_sup_f32 = raw_hvs_f32[:n_sup]
            raw_qry_f32 = raw_hvs_f32[n_sup:]

            # Store in LanceDB as pa.float16() fixed-size list and retrieve as torch.float32.
            table_name = f"seed{seed_idx}_{encoder.name}"
            write_hypervectors_table(
                db_path=db_path,
                table_name=table_name,
                seed=seed,
                encoder_name=encoder.name,
                splits=splits,
                labels=all_labels,
                class_names=class_names,
                time_shifts=all_shifts,
                hypervectors_f32=raw_hvs_f32,
            )
            sup_stored = read_hypervectors_table(db_path, table_name, split_filter="support_pool")
            qry_stored = read_hypervectors_table(db_path, table_name, split_filter="query")
            rt_all = torch.cat([sup_stored.hypervectors, qry_stored.hypervectors], dim=0)

            drift = measure_quantization_drift(raw_hvs_f32, rt_all)
            # Check exact prediction agreement between in-memory float32 and LanceDB float16 at k=10.
            s_raw_10, s_lbl_10 = select_k_shots(raw_sup_f32, novel_sup.labels, num_novel, 10)
            s_rt_10, s_rt_lbl_10 = select_k_shots(
                sup_stored.hypervectors, sup_stored.labels, num_novel, 10
            )
            p_raw_10 = fit_naive_bundle(s_raw_10, s_lbl_10, num_novel)
            p_rt_10 = fit_naive_bundle(s_rt_10, s_rt_lbl_10, num_novel)
            agree_10 = _prediction_agreement(
                p_raw_10, raw_qry_f32, p_rt_10, qry_stored.hypervectors
            )
            quant_rows.append(
                {
                    "seed": seed,
                    "encoder": encoder.name,
                    **drift,
                    "pred_agreement_k10": agree_10,
                }
            )

            # Intrinsic encoder geometry on unseen novel queries (before any prototype learning).
            geom = measure_encoder_geometry(qry_stored.hypervectors, qry_stored.labels, num_novel)
            geometry_rows.append({"seed": seed, "encoder": encoder.name, **geom})

            # Evaluate both prototype learners across every shot count k.
            for k in cfg.shot_counts:
                s_hvs, s_lbl = select_k_shots(
                    sup_stored.hypervectors, sup_stored.labels, num_novel, k
                )

                p_naive = fit_naive_bundle(s_hvs, s_lbl, num_novel)
                p_ref, n_upd = fit_error_driven(
                    s_hvs,
                    s_lbl,
                    num_novel,
                    epochs=cfg.refinement_epochs,
                    lr=cfg.refinement_lr,
                    margin=cfg.refinement_margin,
                    seed=seed + k,
                )

                for learner_name, protos, updates in (
                    ("naive_bundle", p_naive, 0),
                    ("error_driven", p_ref, n_upd),
                ):
                    res = evaluate_prototypes(
                        protos,
                        qry_stored.hypervectors,
                        qry_stored.labels,
                        s_hvs,
                        s_lbl,
                        num_novel,
                        num_refinement_updates=updates,
                    )
                    small_acc, large_acc = _shift_stratified_accuracy(
                        protos, qry_stored.hypervectors, qry_stored.labels, novel_qry.time_shifts
                    )
                    raw_rows.append(
                        {
                            "seed": seed,
                            "encoder": encoder.name,
                            "learner": learner_name,
                            "shots": k,
                            "accuracy": res.accuracy,
                            "support_accuracy": res.support_accuracy,
                            "mean_true_cosine": res.mean_true_cosine,
                            "mean_margin": res.mean_margin,
                            "num_updates": updates,
                            "small_shift_acc": small_acc,
                            "large_shift_acc": large_acc,
                            **{
                                f"class_acc_{NOVEL_CLASS_NAMES[c]}": res.per_class_accuracy[c]
                                for c in range(num_novel)
                            },
                        }
                    )
                    if k in confusion_shots:
                        for r in range(num_novel):
                            for c in range(num_novel):
                                confusions[encoder.name][learner_name][k][r][c] += (
                                    res.confusion_matrix[r][c]
                                )

            # Mechanistic Ablation 1 (Condition 2): Subtract support-set common-mode mean to
            # diagnose how much of Hand-designed HDC's margin compression comes from its narrow
            # level-hypervector cone vs. genuine feature limits.
            if encoder.name == "handcrafted_hdc":
                for k in (5, 20, 50):
                    s_hvs, s_lbl = select_k_shots(
                        sup_stored.hypervectors, sup_stored.labels, num_novel, k
                    )
                    sup_mean = s_hvs.mean(dim=0, keepdim=True)
                    s_centered = normalize_rows(s_hvs - sup_mean)
                    q_centered = normalize_rows(qry_stored.hypervectors - sup_mean)

                    p_c_naive = fit_naive_bundle(s_centered, s_lbl, num_novel)
                    r_c_naive = evaluate_prototypes(
                        p_c_naive, q_centered, qry_stored.labels, s_centered, s_lbl, num_novel
                    )
                    p_c_ref, u_c = fit_error_driven(
                        s_centered,
                        s_lbl,
                        num_novel,
                        epochs=cfg.refinement_epochs,
                        lr=cfg.refinement_lr,
                        margin=cfg.refinement_margin,
                        seed=seed + k,
                    )
                    r_c_ref = evaluate_prototypes(
                        p_c_ref, q_centered, qry_stored.labels, s_centered, s_lbl, num_novel, u_c
                    )
                    ablation_rows.append(
                        {
                            "seed": seed,
                            "ablation": "handcrafted_centered",
                            "shots": k,
                            "naive_acc": r_c_naive.accuracy,
                            "refined_acc": r_c_ref.accuracy,
                            "naive_margin": r_c_naive.mean_margin,
                            "refined_margin": r_c_ref.mean_margin,
                            "num_updates": u_c,
                        }
                    )

        # Mechanistic Ablation 2 (Condition 3): Bipolar sign-quantized Rademacher projection
        # (sign(R @ z) in {-1, +1}^D) using the exact same frozen CNN weights and R matrix.
        bip_sup = enc_neural.encode(novel_sup.signals, bipolarize=True)
        bip_qry = enc_neural.encode(novel_qry.signals, bipolarize=True)
        for k in (1, 5, 20, 50):
            s_hvs, s_lbl = select_k_shots(bip_sup, novel_sup.labels, num_novel, k)
            p_b_naive = fit_naive_bundle(s_hvs, s_lbl, num_novel)
            r_b_naive = evaluate_prototypes(
                p_b_naive, bip_qry, novel_qry.labels, s_hvs, s_lbl, num_novel
            )
            p_b_ref, u_b = fit_error_driven(
                s_hvs,
                s_lbl,
                num_novel,
                epochs=cfg.refinement_epochs,
                lr=cfg.refinement_lr,
                margin=cfg.refinement_margin,
                seed=seed + k,
            )
            r_b_ref = evaluate_prototypes(
                p_b_ref, bip_qry, novel_qry.labels, s_hvs, s_lbl, num_novel, u_b
            )
            ablation_rows.append(
                {
                    "seed": seed,
                    "ablation": "neural_bipolar_sign",
                    "shots": k,
                    "naive_acc": r_b_naive.accuracy,
                    "refined_acc": r_b_ref.accuracy,
                    "naive_margin": r_b_naive.mean_margin,
                    "refined_margin": r_b_ref.mean_margin,
                    "num_updates": u_b,
                }
            )

        elapsed_seed = time.perf_counter() - seed_t0
        print(
            f"Completed seed {seed_idx + 1}/{cfg.num_seeds} (seed={seed}, "
            f"base_cnn_val={pt_report.base_val_accuracy:.3f}) in {elapsed_seed:.1f}s"
        )

    # Save raw and aggregated results via Polars Parquet + JSON diagnostics.
    raw_df = pl.DataFrame(raw_rows)
    raw_df.write_parquet(cfg.results_dir / "experiment_a_raw.parquet")

    summary_df = (
        raw_df.group_by(["encoder", "learner", "shots"])
        .agg(
            pl.col("accuracy").mean().alias("acc_mean"),
            pl.col("accuracy").std().alias("acc_std"),
            pl.col("support_accuracy").mean().alias("support_acc_mean"),
            pl.col("mean_true_cosine").mean().alias("true_cos_mean"),
            pl.col("mean_margin").mean().alias("margin_mean"),
            pl.col("num_updates").mean().alias("updates_mean"),
            pl.col("small_shift_acc").mean().alias("small_shift_acc_mean"),
            pl.col("large_shift_acc").mean().alias("large_shift_acc_mean"),
            *[
                pl.col(f"class_acc_{c}").mean().alias(f"class_acc_{c}_mean")
                for c in NOVEL_CLASS_NAMES
            ],
        )
        .sort(["encoder", "learner", "shots"])
    )
    summary_df.write_parquet(cfg.results_dir / "experiment_a_summary.parquet")

    geom_df = pl.DataFrame(geometry_rows)
    geom_summary = (
        geom_df.group_by("encoder")
        .agg(
            pl.col("within_class_cosine").mean().alias("within_cos_mean"),
            pl.col("within_class_cosine").std().alias("within_cos_std"),
            pl.col("between_class_cosine").mean().alias("between_cos_mean"),
            pl.col("between_class_cosine").std().alias("between_cos_std"),
            pl.col("separation_gap").mean().alias("separation_gap_mean"),
            pl.col("separation_gap").std().alias("separation_gap_std"),
            pl.col("mean_centroid_cosine").mean().alias("mean_centroid_cos"),
            pl.col("max_centroid_cosine").mean().alias("max_centroid_cos"),
        )
        .sort("encoder")
    )
    geom_df.write_parquet(cfg.results_dir / "geometry_raw.parquet")

    quant_df = pl.DataFrame(quant_rows)
    quant_summary = (
        quant_df.group_by("encoder")
        .agg(
            pl.col("max_abs_error").max().alias("worst_max_abs_error"),
            pl.col("mean_abs_error").mean().alias("mean_abs_error"),
            pl.col("min_cosine_fidelity").min().alias("worst_min_cosine_fidelity"),
            pl.col("pred_agreement_k10").mean().alias("mean_pred_agreement_k10"),
            pl.col("pred_agreement_k10").min().alias("min_pred_agreement_k10"),
        )
        .sort("encoder")
    )

    ablation_df = pl.DataFrame(ablation_rows)
    ablation_df.write_parquet(cfg.results_dir / "ablations_raw.parquet")
    ablation_summary = (
        ablation_df.group_by(["ablation", "shots"])
        .agg(
            pl.col("naive_acc").mean().alias("naive_acc_mean"),
            pl.col("naive_acc").std().alias("naive_acc_std"),
            pl.col("refined_acc").mean().alias("refined_acc_mean"),
            pl.col("refined_acc").std().alias("refined_acc_std"),
            pl.col("naive_margin").mean().alias("naive_margin_mean"),
            pl.col("refined_margin").mean().alias("refined_margin_mean"),
            pl.col("num_updates").mean().alias("updates_mean"),
        )
        .sort(["ablation", "shots"])
    )

    pretrain_df = pl.DataFrame(pretrain_rows)

    diagnostics = {
        "novel_class_names": list(NOVEL_CLASS_NAMES),
        "base_class_names": list(BASE_CLASS_NAMES),
        "pretraining_summary": {
            "mean_base_val_accuracy": float(pretrain_df["base_val_accuracy"].mean()),
            "std_base_val_accuracy": float(pretrain_df["base_val_accuracy"].std()),
            "min_base_val_accuracy": float(pretrain_df["base_val_accuracy"].min()),
        },
        "geometry_summary": geom_summary.to_dicts(),
        "quantization_summary": quant_summary.to_dicts(),
        "ablation_summary": ablation_summary.to_dicts(),
        "confusions": {
            enc: {lrn: {str(k): mat for k, mat in kmap.items()} for lrn, kmap in lmap.items()}
            for enc, lmap in confusions.items()
        },
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
    }

    with (cfg.results_dir / "diagnostics.json").open("w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)

    cfg_dict = asdict(cfg)
    cfg_dict.pop("repo_root", None)
    cfg_dict["shot_counts"] = list(cfg.shot_counts)
    with (cfg.results_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2)
        f.write("\n")

    print("\n=== Experiment A Summary (mean ± std across 10 seeds) ===")
    print(
        summary_df.select(
            "encoder",
            "learner",
            "shots",
            "acc_mean",
            "acc_std",
            "support_acc_mean",
            "updates_mean",
            "small_shift_acc_mean",
            "large_shift_acc_mean",
        )
    )
    print("\n=== Mechanistic Ablations ===")
    print(ablation_summary)
    print(f"\nSaved all results to {cfg.results_dir} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    run_experiment(DEFAULT_CONFIG)
