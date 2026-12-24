# Thumb-AI Studio HTTP API Reference

All endpoints are served by `thumb-ai dashboard` (default `http://127.0.0.1:8501`).

- `GET /api/scenario/<name>?horizon=500&gpu_cost=2.50&num_gpus=1&hardware=...&region=...&max_budget=...&metric=val_loss`
  Returns full TCV, regime, counterfactuals, compute economics, frontier curve, diagnostics, and carbon impact.
- `POST /api/analyze`
  Accepts `{ "records": [...], "horizon": 500, "gpu_cost": 2.50, "num_gpus": 1, "hardware": "...", "region": "...", "max_budget": null, "metric": "val_loss" }`.
- `GET /api/fleet?budget=100&horizon=500`
  Runs `FleetAllocator` across concurrent trajectories and returns per-run `BOOST`, `MAINTAIN`, or `REALLOCATE` budgets.
- `GET /api/compare?horizon=500`
  Returns normalized loss curves and side-by-side metrics for all 4 real datasets.
- `GET /api/benchmark`
  Runs `run_benchmark()` comparing TCV optimal stopping against Patience early stopping.
- `GET /api/hardware`
  Lists all 9 hardware accelerator profiles and regional grid carbon intensities.
- `POST /api/copilot`
  Accepts `{ "telemetry": {...}, "question": "...", "role": "engineer|student|teacher|researcher|developer" }`.
- `POST /api/alert-test`
  Accepts `{ "webhook_url": "...", "scenario": "..." }` and formats/dispatches a Slack/Discord alert payload.
