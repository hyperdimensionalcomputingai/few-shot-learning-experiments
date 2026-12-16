"""Explicit PyArrow / LanceDB storage layer for hypervectors using float16 at rest.

Hypervectors are cast to pa.float16() fixed-size lists strictly at the LanceDB write boundary and
cast back to torch.float32 immediately upon retrieval for all TorchHD/PyTorch math.
"""

from dataclasses import dataclass
from pathlib import Path

import lancedb
import polars as pl
import pyarrow as pa
import torch


@dataclass(frozen=True)
class StoredHypervectors:
    """Hypervectors and metadata retrieved from LanceDB with vectors cast to torch.float32."""

    record_ids: list[int]
    splits: list[str]
    class_names: list[str]
    labels: torch.Tensor  # int64 [N]
    hypervectors: torch.Tensor  # float32 [N, D]


def build_hv_schema(hv_dim: int) -> pa.Schema:
    """Define explicit PyArrow schema with float16 fixed-size list hypervector storage."""
    return pa.schema(
        [
            pa.field("record_id", pa.int64(), nullable=False),
            pa.field("seed", pa.int64(), nullable=False),
            pa.field("encoder", pa.string(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("label", pa.int64(), nullable=False),
            pa.field("class_name", pa.string(), nullable=False),
            pa.field("time_shift", pa.float32(), nullable=False),
            pa.field("hypervector", pa.list_(pa.float16(), hv_dim), nullable=False),
        ]
    )


def write_hypervectors_table(
    db_path: Path,
    table_name: str,
    seed: int,
    encoder_name: str,
    splits: list[str],
    labels: torch.Tensor,
    class_names: list[str],
    time_shifts: torch.Tensor,
    hypervectors_f32: torch.Tensor,
) -> lancedb.table.Table:
    """Write encoded hypervectors to LanceDB via Polars + PyArrow with float16 storage."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows, hv_dim = hypervectors_f32.shape
    schema = build_hv_schema(hv_dim)

    # Tabular metadata constructed in Polars and bridged to Arrow without pandas.
    meta_df = pl.DataFrame(
        {
            "record_id": list(range(n_rows)),
            "seed": [seed] * n_rows,
            "encoder": [encoder_name] * n_rows,
            "split": splits,
            "label": labels.detach().cpu().to(torch.int64).tolist(),
            "class_name": class_names,
            "time_shift": time_shifts.detach().cpu().to(torch.float32).tolist(),
        }
    )
    meta_arrow = meta_df.to_arrow()

    # Cast float32 -> float16 strictly at the LanceDB write boundary.
    hv_f16_flat = hypervectors_f32.detach().cpu().to(torch.float16).contiguous().reshape(-1)
    hv_arrow_values = pa.array(hv_f16_flat.numpy(), type=pa.float16())
    hv_arrow_col = pa.FixedSizeListArray.from_arrays(hv_arrow_values, hv_dim)

    arrow_table = pa.Table.from_arrays(
        [
            meta_arrow["record_id"].cast(pa.int64()),
            meta_arrow["seed"].cast(pa.int64()),
            meta_arrow["encoder"].cast(pa.string()),
            meta_arrow["split"].cast(pa.string()),
            meta_arrow["label"].cast(pa.int64()),
            meta_arrow["class_name"].cast(pa.string()),
            meta_arrow["time_shift"].cast(pa.float32()),
            hv_arrow_col,
        ],
        schema=schema,
    )

    db = lancedb.connect(str(db_path))
    return db.create_table(table_name, data=arrow_table, schema=schema, mode="overwrite")


def read_hypervectors_table(
    db_path: Path,
    table_name: str,
    split_filter: str | None = None,
) -> StoredHypervectors:
    """Read hypervectors from LanceDB and cast float16 storage vectors back to torch.float32."""
    db = lancedb.connect(str(db_path))
    table = db.open_table(table_name)
    if split_filter is not None:
        safe_split = split_filter.replace("'", "''")
        arrow_table = table.search().where(f"split = '{safe_split}'").to_arrow()
    else:
        arrow_table = table.to_arrow()

    # Sort deterministically by record_id so indexing stays aligned with splits.
    order = pa.compute.sort_indices(arrow_table["record_id"])
    arrow_table = arrow_table.take(order)

    hv_col = arrow_table["hypervector"].combine_chunks()
    hv_dim = hv_col.type.list_size
    n_rows = len(hv_col)
    flat_f16 = hv_col.values.to_numpy(zero_copy_only=False)
    # Cast back to torch.float32 immediately at the read boundary.
    hv_f32 = torch.from_numpy(flat_f16.copy()).reshape(n_rows, hv_dim).to(torch.float32)

    labels = torch.tensor(arrow_table["label"].to_pylist(), dtype=torch.int64)
    return StoredHypervectors(
        record_ids=arrow_table["record_id"].to_pylist(),
        splits=arrow_table["split"].to_pylist(),
        class_names=arrow_table["class_name"].to_pylist(),
        labels=labels,
        hypervectors=hv_f32,
    )


def measure_quantization_drift(
    original_f32: torch.Tensor,
    roundtripped_f32: torch.Tensor,
) -> dict[str, float]:
    """Quantify float16 LanceDB storage distortion relative to in-memory float32 hypervectors."""
    diff = (original_f32 - roundtripped_f32).abs()
    cos = torch.nn.functional.cosine_similarity(original_f32, roundtripped_f32, dim=-1)
    return {
        "max_abs_error": float(diff.max().item()),
        "mean_abs_error": float(diff.mean().item()),
        "min_cosine_fidelity": float(cos.min().item()),
        "mean_cosine_fidelity": float(cos.mean().item()),
    }
