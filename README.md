# few-shot-learning-experiments

Controlled empirical studies investigating **prior-rich few-shot learning** and **prototype refinement** in Hyperdimensional Computing (HDC).

Each benchmark lives in its own self-contained experiment directory (`src/`, `scripts/`, `tests/`, `results/`, and `REPORT.md`) managed via a `uv` workspace.

## Experiments

### `time_series_hdc/`

Controlled synthetic 1D sensor telemetry study comparing unstructured lookup, hand-designed temporal HDC, and frozen base-pretrained neural priors under naive additive bundling vs. OnlineHD error-driven prototype refinement.

- **Stack:** PyTorch + TorchHD (`torch.float32`), Polars + PyArrow + LanceDB (`pa.float16()` at rest), Matplotlib, `uv` + Ruff (`line-length = 100`).
- **Report:** [time_series_hdc/REPORT.md](./time_series_hdc/REPORT.md)

```bash
# 1. Small end-to-end smoke check (encoding, LanceDB float16 round-trip, 1-seed preview)
uv run python time_series_hdc/scripts/01_smoke_check.py

# 2. Full multi-seed Experiment A sweep (saves raw + summary results to time_series_hdc/results/)
uv run python time_series_hdc/scripts/02_run_experiment.py

# 3. Generate figures from saved results (writes to time_series_hdc/results/figures/)
uv run python time_series_hdc/scripts/03_plot_results.py

# Run unit tests
uv run pytest
```
