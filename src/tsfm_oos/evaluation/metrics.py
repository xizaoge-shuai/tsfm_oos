from __future__ import annotations

import numpy as np


def _pinball(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    error = y - q
    return float(np.mean(np.maximum(tau * error, (tau - 1.0) * error)))


def compute_metrics(
    context: np.ndarray,
    truth: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    seasonality: int,
) -> dict[str, float]:
    y = np.asarray(truth, dtype=np.float64).reshape(-1)
    p10 = np.asarray(q10, dtype=np.float64).reshape(-1)
    p50 = np.asarray(q50, dtype=np.float64).reshape(-1)
    p90 = np.asarray(q90, dtype=np.float64).reshape(-1)

    n = min(y.size, p10.size, p50.size, p90.size)
    y, p10, p50, p90 = y[:n], p10[:n], p50[:n], p90[:n]
    mask = np.isfinite(y) & np.isfinite(p10) & np.isfinite(p50) & np.isfinite(p90)
    if not mask.any():
        return {"n_valid": 0}

    y, p10, p50, p90 = y[mask], p10[mask], p50[mask], p90[mask]
    error = p50 - y
    abs_error = np.abs(error)
    mae = float(np.mean(abs_error))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    wape = float(np.sum(abs_error) / max(float(np.sum(np.abs(y))), 1e-12))
    smape = float(np.mean(2.0 * abs_error / (np.abs(y) + np.abs(p50) + 1e-8)))

    ctx = np.asarray(context, dtype=np.float64).reshape(-1)
    lag = int(seasonality) if seasonality > 0 and ctx.size > seasonality else 1
    if ctx.size > lag:
        scale = float(np.nanmean(np.abs(ctx[lag:] - ctx[:-lag])))
    else:
        scale = float(np.nanmean(np.abs(np.diff(ctx)))) if ctx.size > 1 else 1.0
    mase = float(mae / max(scale, 1e-8))

    pin10 = _pinball(y, p10, 0.1)
    pin50 = _pinball(y, p50, 0.5)
    pin90 = _pinball(y, p90, 0.9)
    mean_pinball = float(np.mean([pin10, pin50, pin90]))
    # Project-defined normalized q10/q50/q90 score; not claimed to be FEV WQL.
    wql_10_50_90 = float(
        2.0 * (pin10 + pin50 + pin90)
        / max(3.0 * float(np.mean(np.abs(y))), 1e-12)
    )

    return {
        "n_valid": int(y.size),
        "mae": mae,
        "rmse": rmse,
        "mase": mase,
        "smape": smape,
        "wape": wape,
        "pinball_q10": pin10,
        "pinball_q50": pin50,
        "pinball_q90": pin90,
        "mean_pinball_10_50_90": mean_pinball,
        "wql_10_50_90": wql_10_50_90,
        "coverage_80": float(np.mean((y >= p10) & (y <= p90))),
        "interval_width_80": float(np.mean(p90 - p10)),
    }
