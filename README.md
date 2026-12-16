# time-series-hdc

Controlled synthetic time-series experiments investigating **prior-rich few-shot learning** and **prototype refinement** in Hyperdimensional Computing (HDC).

## Stack

- **PyTorch + TorchHD** (`torch.float32` computation)
- **Polars + PyArrow + LanceDB** (explicit `pa.float16()` fixed-size list hypervector storage, cast back to `torch.float32` at read time)
- **Matplotlib** (custom ggplot-inspired figures)
- **uv + Ruff** (`line-length = 100`)

## Running the scripts

```bash
# 1. Small end-to-end smoke check (encoding, LanceDB float16 round-trip, 1-seed preview)
uv run python scripts/time_series/01_smoke_check.py

# 2. Full multi-seed Experiment A sweep (saves raw + summary results to results/)
uv run python scripts/time_series/02_run_experiment.py

# 3. Generate figures from saved results (writes to results/figures/)
uv run python scripts/time_series/03_plot_results.py
```

See [REPORT.md](./REPORT.md) for the executive summary, experimental findings, and mechanistic analysis.
