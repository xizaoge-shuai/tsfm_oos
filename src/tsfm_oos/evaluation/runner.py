from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tsfm_oos.data import load_fev_task_windows
from tsfm_oos.evaluation.metrics import compute_metrics
from baselines.registry import create_adapter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run clean chronological TSFM forecasting baselines."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/baseline_pilot.yaml",
    )
    parser.add_argument("--models", default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--max-series-per-window", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def cuda_sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def cuda_peak_gib():
    try:
        import torch
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    except Exception:
        pass
    return float("nan")


def package_versions():
    result = {}
    for package in [
        "torch", "fev", "datasets", "tirex-2", "timesfm",
        "chronos-forecasting", "numpy", "pandas",
    ]:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def save_outputs(output_dir, metric_rows, prediction_rows, manifest, errors):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    summary_path = output_dir / "summary.csv"
    predictions_path = output_dir / "predictions.parquet"
    manifest_path = output_dir / "run_manifest.json"
    errors_path = output_dir / "errors.jsonl"

    metrics_df = pd.DataFrame(metric_rows)
    if not metrics_df.empty:
        metrics_df.to_csv(metrics_path, index=False)
        metric_columns = [
            col for col in [
                "mae", "rmse", "mase", "smape", "wape",
                "mean_pinball_10_50_90", "wql_10_50_90",
                "coverage_80", "interval_width_80",
                "inference_seconds_per_series",
            ] if col in metrics_df.columns
        ]
        summary = (
            metrics_df.groupby(["model", "dataset"], dropna=False)[metric_columns]
            .agg(["mean", "std"])
        )
        summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
        summary.reset_index().to_csv(summary_path, index=False)

    if prediction_rows:
        pd.DataFrame(prediction_rows).to_parquet(
            predictions_path, index=False, compression="zstd"
        )

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with errors_path.open("w", encoding="utf-8") as stream:
        for error in errors:
            stream.write(json.dumps(error, ensure_ascii=False) + "\n")

    print(f"[SAVED] {metrics_path}")
    if summary_path.exists():
        print(f"[SAVED] {summary_path}")
    if predictions_path.exists():
        print(f"[SAVED] {predictions_path}")
    print(f"[SAVED] {manifest_path}")
    if errors:
        print(f"[WARN] {len(errors)} model/task errors in {errors_path}")


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    data_cfg = config["data"]
    task_config_path = Path(data_cfg["task_config"])
    if not task_config_path.is_absolute():
        task_config_path = (Path.cwd() / task_config_path).resolve()
    task_config = yaml.safe_load(
        task_config_path.read_text(encoding="utf-8")
    )["tasks"]

    max_windows = (
        args.max_windows if args.max_windows is not None
        else int(data_cfg.get("max_windows", 5))
    )
    max_series = (
        args.max_series_per_window
        if args.max_series_per_window is not None
        else int(data_cfg.get("max_series_per_window", 0))
    )
    context_length = (
        args.context_length if args.context_length is not None
        else int(data_cfg.get("context_length", 2048))
    )
    inference_cfg = config.get("inference", {})
    batch_size = (
        args.batch_size if args.batch_size is not None
        else int(inference_cfg.get("batch_size", 4))
    )
    device = args.device or inference_cfg.get("device", "cuda")
    seed = int(inference_cfg.get("seed", 42))

    if args.models:
        model_names = [name.strip() for name in args.models.split(",") if name.strip()]
    else:
        model_names = list(config.get("models", []))

    output_cfg = config.get("output", {})
    output_dir = Path(
        args.output_dir or output_cfg.get("directory", "outputs/baseline_pilot")
    )
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)

    task_windows = []
    for task in task_config:
        task_name = task.get("task_name") or task.get("dataset_config")
        print(f"\n[DATA] Loading task: {task_name}")
        windows = load_fev_task_windows(
            task,
            max_windows=max_windows,
            context_length=context_length,
            max_series_per_window=max_series,
        )
        for window in windows:
            print(
                f"[DATA] {window.dataset} | window={window.window} "
                f"| horizon={window.horizon} | series={len(window.records)}"
            )
            task_windows.append(window)

    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "host": platform.node(),
        "package_versions": package_versions(),
        "device": device,
        "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "hf_home": os.environ.get(
            "HF_HOME", str(Path.home() / ".cache/huggingface")
        ),
        "config": str(config_path),
        "task_config": str(task_config_path),
        "models_requested": model_names,
        "max_windows": max_windows,
        "max_series_per_window": max_series,
        "context_length": context_length,
        "batch_size": batch_size,
        "seed": seed,
        "protocol": (
            "clean chronological; zero-shot; target-only; "
            "univariate-per-channel; no future covariates"
        ),
        "model_runs": [],
    }

    metric_rows = []
    prediction_rows = []
    errors = []

    for model_name in model_names:
        print(f"\n{'=' * 72}\n[MODEL] {model_name}\n{'=' * 72}")
        adapter = None
        load_start = time.perf_counter()

        try:
            adapter = create_adapter(
                model_name,
                device=device,
                batch_size=batch_size,
            )
            load_seconds = time.perf_counter() - load_start
            print(f"[MODEL] Loaded in {load_seconds:.2f}s")

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

            model_manifest = {
                "model": model_name,
                "model_id": getattr(adapter, "model_id", model_name),
                "load_seconds": load_seconds,
                "windows_completed": 0,
            }

            for task_window in task_windows:
                if not task_window.records:
                    continue

                print(
                    f"[RUN] {model_name} | {task_window.dataset} "
                    f"| window={task_window.window} "
                    f"| series={len(task_window.records)} "
                    f"| horizon={task_window.horizon}"
                )
                cuda_sync()
                start = time.perf_counter()
                forecasts = adapter.predict_batch(
                    task_window.records,
                    horizon=task_window.horizon,
                    batch_size=batch_size,
                )
                cuda_sync()
                elapsed = time.perf_counter() - start
                per_series = elapsed / max(len(task_window.records), 1)

                for record in task_window.records:
                    prediction = forecasts.get(record.series_id)
                    if prediction is None:
                        raise RuntimeError(
                            f"{model_name} omitted {record.series_id}"
                        )

                    q10 = np.asarray(prediction.q10).reshape(-1)[:task_window.horizon]
                    q50 = np.asarray(prediction.q50).reshape(-1)[:task_window.horizon]
                    q90 = np.asarray(prediction.q90).reshape(-1)[:task_window.horizon]

                    scores = compute_metrics(
                        context=record.context,
                        truth=record.truth,
                        q10=q10,
                        q50=q50,
                        q90=q90,
                        seasonality=record.seasonality,
                    )
                    metric_rows.append({
                        "model": model_name,
                        "dataset": task_window.dataset,
                        "window": task_window.window,
                        "series_id": record.series_id,
                        "target_name": record.target_name,
                        "context_length": int(record.context.size),
                        "horizon": int(task_window.horizon),
                        "inference_seconds_per_series": per_series,
                        **scores,
                    })

                    n = min(
                        task_window.horizon,
                        len(record.truth), len(q10), len(q50), len(q90),
                    )
                    for step in range(n):
                        prediction_rows.append({
                            "model": model_name,
                            "dataset": task_window.dataset,
                            "window": task_window.window,
                            "series_id": record.series_id,
                            "step": step + 1,
                            "y_true": (
                                float(record.truth[step])
                                if np.isfinite(record.truth[step]) else np.nan
                            ),
                            "q10": float(q10[step]),
                            "q50": float(q50[step]),
                            "q90": float(q90[step]),
                        })

                model_manifest["windows_completed"] += 1
                print(
                    f"[DONE] elapsed={elapsed:.2f}s; "
                    f"{per_series:.4f}s/series"
                )

            model_manifest["peak_gpu_memory_gib"] = cuda_peak_gib()
            manifest["model_runs"].append(model_manifest)
            print(
                f"[MODEL DONE] {model_name}; peak GPU allocation "
                f"{model_manifest['peak_gpu_memory_gib']:.3f} GiB"
            )

        except Exception as exc:
            error = {
                "model": model_name,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "time_utc": datetime.now(timezone.utc).isoformat(),
            }
            errors.append(error)
            print(f"[ERROR] {model_name}: {repr(exc)}")
            if args.stop_on_error:
                save_outputs(
                    output_dir, metric_rows, prediction_rows, manifest, errors
                )
                raise
        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass
            adapter = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        # Persist completed models immediately; a later model failure will not
        # discard earlier baseline results.
        save_outputs(output_dir, metric_rows, prediction_rows, manifest, errors)

    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["completed_models"] = [
        item["model"] for item in manifest["model_runs"]
    ]
    save_outputs(output_dir, metric_rows, prediction_rows, manifest, errors)

    print("\n========== BASELINE SUMMARY ==========")
    summary_path = output_dir / "summary.csv"
    if summary_path.exists():
        print(pd.read_csv(summary_path).to_string(index=False))
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
