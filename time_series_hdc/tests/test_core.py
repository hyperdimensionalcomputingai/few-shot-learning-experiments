"""Fast unit tests for core HDC encoding, LanceDB float16 storage, and prototype learning."""

from pathlib import Path

import torch

from time_series_hdc.config import ExperimentConfig
from time_series_hdc.encoders import (
    HandcraftedHDCEncoder,
    PretrainedNeuralHDCEncoder,
    UnstructuredRandomEncoder,
    _quantize_to_bins,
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

SMALL_CFG = ExperimentConfig(hv_dim=256, signal_length=48)


def test_quantize_to_bins_bounds_and_endpoints() -> None:
    values = torch.tensor([-10.0, -2.5, 0.0, 2.5, 10.0], dtype=torch.float32)
    bins = _quantize_to_bins(values, low=-2.5, high=2.5, num_bins=11)
    assert bins.dtype == torch.int64
    assert bins.tolist() == [0, 0, 5, 10, 10]


def test_encoders_unit_norm_and_deterministic() -> None:
    split = generate_split(NOVEL_CLASS_NAMES[:2], samples_per_class=4, cfg=SMALL_CFG, seed=7)

    for enc_cls in (UnstructuredRandomEncoder, HandcraftedHDCEncoder):
        enc_a = enc_cls(SMALL_CFG, seed=42)
        enc_b = enc_cls(SMALL_CFG, seed=42)
        hvs_a = enc_a.encode(split.signals)
        hvs_b = enc_b.encode(split.signals)

        assert hvs_a.shape == (8, SMALL_CFG.hv_dim)
        assert hvs_a.dtype == torch.float32
        assert torch.allclose(hvs_a, hvs_b)
        norms = torch.linalg.vector_norm(hvs_a, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_neural_encoder_isolated_rng_and_bipolar_mode() -> None:
    torch.manual_seed(1234)
    expected_next = torch.rand(4)

    torch.manual_seed(1234)
    enc = PretrainedNeuralHDCEncoder(
        cfg=SMALL_CFG,
        num_base_classes=len(BASE_CLASS_NAMES),
        model_seed=99,
        projection_seed=100,
    )
    actual_next = torch.rand(4)
    assert torch.equal(expected_next, actual_next)

    split = generate_split(NOVEL_CLASS_NAMES[:2], samples_per_class=2, cfg=SMALL_CFG, seed=11)
    bip = enc.encode(split.signals, bipolarize=True)
    expected_mag = 1.0 / (SMALL_CFG.hv_dim**0.5)
    assert torch.allclose(bip.abs(), torch.full_like(bip, expected_mag), atol=1e-6)


def test_storage_float16_roundtrip_and_quote_escaping(tmp_path: Path) -> None:
    db_path = tmp_path / "test_db"
    gen = torch.Generator().manual_seed(5)
    hvs = normalize_rows(torch.randn((6, SMALL_CFG.hv_dim), generator=gen, dtype=torch.float32))
    labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.int64)
    shifts = torch.linspace(-0.1, 0.1, 6, dtype=torch.float32)
    splits = ["train's", "train's", "query", "query", "train's", "query"]
    class_names = [f"cls_{y}" for y in labels.tolist()]

    write_hypervectors_table(
        db_path=db_path,
        table_name="roundtrip_test",
        seed=1,
        encoder_name="test_enc",
        splits=splits,
        labels=labels,
        class_names=class_names,
        time_shifts=shifts,
        hypervectors_f32=hvs,
    )

    train_stored = read_hypervectors_table(db_path, "roundtrip_test", split_filter="train's")
    assert train_stored.record_ids == [0, 1, 4]
    assert train_stored.hypervectors.dtype == torch.float32
    assert train_stored.hypervectors.shape == (3, SMALL_CFG.hv_dim)

    drift = measure_quantization_drift(hvs[[0, 1, 4]], train_stored.hypervectors)
    assert drift["min_cosine_fidelity"] > 0.9999


def test_error_driven_refinement_improves_skewed_clusters_and_selects_k_shots() -> None:
    # Construct two linearly separable classes with a shared common-mode direction so naive
    # bundling misclassifies boundary points while OnlineHD refinement separates them cleanly.
    gen = torch.Generator().manual_seed(21)
    d = 128
    base = normalize_rows(torch.randn((1, d), generator=gen))
    sep = normalize_rows(torch.randn((1, d), generator=gen))
    noise = 0.08 * torch.randn((20, d), generator=gen)

    c0 = normalize_rows(base + 0.12 * sep + noise[:10])
    c1 = normalize_rows(base - 0.12 * sep + noise[10:])
    hvs = torch.cat([c0, c1], dim=0)
    labels = torch.cat([torch.zeros(10, dtype=torch.int64), torch.ones(10, dtype=torch.int64)])

    s_hvs, s_lbl = select_k_shots(hvs, labels, num_classes=2, k=6)
    assert s_hvs.shape == (12, d)
    assert int((s_lbl == 0).sum()) == 6
    assert int((s_lbl == 1).sum()) == 6

    p_naive = fit_naive_bundle(s_hvs, s_lbl, num_classes=2)
    p_ref, updates = fit_error_driven(
        s_hvs, s_lbl, num_classes=2, epochs=20, lr=0.5, margin=0.05, seed=3
    )
    res_naive = evaluate_prototypes(p_naive, hvs, labels, s_hvs, s_lbl, num_classes=2)
    res_ref = evaluate_prototypes(
        p_ref, hvs, labels, s_hvs, s_lbl, num_classes=2, num_refinement_updates=updates
    )
    assert res_ref.support_accuracy >= res_naive.support_accuracy
    assert res_ref.mean_margin >= res_naive.mean_margin

    geom = measure_encoder_geometry(hvs, labels, num_classes=2)
    assert geom["separation_gap"] > 0.0
