"""Smallest meaningful end-to-end check: encode, LanceDB float16 round-trip, and 1-seed preview.

Run with:
    uv run python time_series_hdc/scripts/01_smoke_check.py
"""

from pathlib import Path

import torch

from time_series_hdc.config import DEFAULT_CONFIG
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
    select_k_shots,
)
from time_series_hdc.signals import BASE_CLASS_NAMES, NOVEL_CLASS_NAMES, generate_split
from time_series_hdc.storage import (
    measure_quantization_drift,
    read_hypervectors_table,
    write_hypervectors_table,
)


def main() -> None:
    cfg = DEFAULT_CONFIG
    seed = cfg.base_seed
    smoke_db = Path(cfg.lancedb_dir) / "smoke_check"

    print("=== Generating synthetic telemetry splits (1 seed) ===")
    base_train = generate_split(BASE_CLASS_NAMES, cfg.base_train_per_class, cfg, seed=seed + 1)
    base_val = generate_split(BASE_CLASS_NAMES, cfg.base_val_per_class, cfg, seed=seed + 2)
    novel_support_pool = generate_split(
        NOVEL_CLASS_NAMES, cfg.novel_support_pool_per_class, cfg, seed=seed + 3
    )
    novel_query = generate_split(NOVEL_CLASS_NAMES, cfg.novel_query_per_class, cfg, seed=seed + 4)

    print("=== Initializing 3 prior-regime encoders ===")
    enc_unstructured = UnstructuredRandomEncoder(cfg, seed=seed + 10)
    enc_handcrafted = HandcraftedHDCEncoder(cfg, seed=seed + 20)
    enc_neural = PretrainedNeuralHDCEncoder(
        cfg=cfg,
        num_base_classes=len(BASE_CLASS_NAMES),
        model_seed=seed + 30,
        projection_seed=seed + 31,
    )
    pretrain_report = enc_neural.fit_base_classes(base_train, base_val)
    print(
        f"Condition 3 base-class CNN val accuracy: {pretrain_report.base_val_accuracy:.3f} "
        f"(final train loss={pretrain_report.final_train_loss:.4f}, device={pretrain_report.device})"
    )

    all_signals = torch.cat([novel_support_pool.signals, novel_query.signals], dim=0)
    all_labels = torch.cat([novel_support_pool.labels, novel_query.labels], dim=0)
    all_shifts = torch.cat([novel_support_pool.time_shifts, novel_query.time_shifts], dim=0)
    n_sup = novel_support_pool.signals.shape[0]
    n_qry = novel_query.signals.shape[0]
    splits = ["support_pool"] * n_sup + ["query"] * n_qry
    class_names = [NOVEL_CLASS_NAMES[int(y)] for y in all_labels.tolist()]

    num_novel = len(NOVEL_CLASS_NAMES)
    for encoder in (enc_unstructured, enc_handcrafted, enc_neural):
        print(f"\n--- {encoder.display_name} ---")
        raw_hvs_f32 = encoder.encode(all_signals)

        # Round-trip through LanceDB using explicit float16 fixed-size lists.
        table_name = f"smoke_{encoder.name}"
        write_hypervectors_table(
            db_path=smoke_db,
            table_name=table_name,
            seed=seed,
            encoder_name=encoder.name,
            splits=splits,
            labels=all_labels,
            class_names=class_names,
            time_shifts=all_shifts,
            hypervectors_f32=raw_hvs_f32,
        )
        sup_stored = read_hypervectors_table(smoke_db, table_name, split_filter="support_pool")
        qry_stored = read_hypervectors_table(smoke_db, table_name, split_filter="query")
        rt_all = torch.cat([sup_stored.hypervectors, qry_stored.hypervectors], dim=0)

        drift = measure_quantization_drift(raw_hvs_f32, rt_all)
        geom = measure_encoder_geometry(qry_stored.hypervectors, qry_stored.labels, num_novel)
        print(
            f"LanceDB float16 round-trip: max_abs_err={drift['max_abs_error']:.6f}, "
            f"min_cos_fidelity={drift['min_cosine_fidelity']:.6f}"
        )
        print(
            f"Encoder geometry (queries): within_cos={geom['within_class_cosine']:.3f}, "
            f"between_cos={geom['between_class_cosine']:.3f}, "
            f"gap={geom['separation_gap']:.3f}, "
            f"max_centroid_cos={geom['max_centroid_cosine']:.3f}"
        )

        # Preview few-shot accuracy across shot counts.
        print(
            f"{'k':>4} | {'naive_acc':>9} | {'ref_acc':>9} | {'delta':>7} | {'updates':>7} | {'margin_n':>8} | {'margin_r':>8}"
        )
        for k in cfg.shot_counts:
            s_hvs, s_lbl = select_k_shots(sup_stored.hypervectors, sup_stored.labels, num_novel, k)

            p_naive = fit_naive_bundle(s_hvs, s_lbl, num_novel)
            res_naive = evaluate_prototypes(
                p_naive, qry_stored.hypervectors, qry_stored.labels, s_hvs, s_lbl, num_novel
            )

            p_ref, n_upd = fit_error_driven(
                s_hvs,
                s_lbl,
                num_novel,
                epochs=cfg.refinement_epochs,
                lr=cfg.refinement_lr,
                margin=cfg.refinement_margin,
                seed=seed + k,
            )
            res_ref = evaluate_prototypes(
                p_ref,
                qry_stored.hypervectors,
                qry_stored.labels,
                s_hvs,
                s_lbl,
                num_novel,
                num_refinement_updates=n_upd,
            )
            delta = res_ref.accuracy - res_naive.accuracy
            print(
                f"{k:>4} | {res_naive.accuracy:>9.3f} | {res_ref.accuracy:>9.3f} | "
                f"{delta:>+7.3f} | {n_upd:>7d} | {res_naive.mean_margin:>8.3f} | {res_ref.mean_margin:>8.3f}"
            )


if __name__ == "__main__":
    main()
