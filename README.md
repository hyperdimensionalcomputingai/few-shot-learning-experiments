# few-shot-learning-experiments

We are building better priors to help hyperdimensional computing (HDC) learners be sample-efficient, and building intuition on what makes HDC learning generalize better.

This repository is our home for controlled, reproducible experiments that test how encoder prior structure, hypervector geometry, and prototype update rules govern few-shot learning across domains.

## Repository layout

Each benchmark lives in its own self-contained experiment package managed through a shared `uv` workspace:

```text
<experiment>_hdc/
├── src/        # Encoders, data generators, storage, and prototype learners
├── scripts/    # Smoke checks, full sweeps, and figure generation
├── tests/      # Fast unit tests
├── results/    # Saved Parquet/JSON measurements and figures
└── REPORT.md   # Findings, mechanistic analysis, and reproduction steps
```

## Experiments

### 1. Synthetic Time-Series HDC (`time_series_hdc/`)

Controlled 1D sensor telemetry benchmark comparing unstructured random lookup, hand-designed temporal HDC, and frozen base-pretrained neural priors under naive additive bundling vs. OnlineHD error-driven prototype refinement.

- **Report:** [time_series_hdc/REPORT.md](./time_series_hdc/REPORT.md)
- **Stack:** PyTorch + TorchHD (`torch.float32`), Polars + PyArrow + LanceDB (`pa.float16()` at rest), Matplotlib, `uv` + Ruff.

```bash
# 1-seed end-to-end smoke check
uv run python time_series_hdc/scripts/01_smoke_check.py

# Full 10-seed sweep (writes to time_series_hdc/results/)
uv run python time_series_hdc/scripts/02_run_experiment.py

# Regenerate figures (writes to time_series_hdc/results/figures/)
uv run python time_series_hdc/scripts/03_plot_results.py

# Run unit tests
uv run pytest
```
