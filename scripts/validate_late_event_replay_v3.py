from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import heapq
import io
import json
import platform
import statistics
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from tsfm_oos.data import load_fev_task_windows
from baselines.foundation_models.tirex2 import TiRex2Adapter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Formal TiRex-2 out-of-sequence event replay baselines."
    )
    parser.add_argument(
        "--task-config",
        default="configs/datasets/fev_pilot.yaml",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--max-windows", type=int, default=5)
    parser.add_argument("--max-series-per-window", type=int, default=0)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--datasets", default="")
    parser.add_argument("--warmup-patches", type=int, default=8)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--late-rates", default="0.05,0.10,0.20")
    parser.add_argument("--delay-depths", default="1,4,8,16,32")
    parser.add_argument("--checkpoint-intervals", default="8")
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        default="outputs/oos_tirex2_formal",
    )
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def parse_ints(value):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_floats(value):
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def clone_state_cpu(states):
    return [
        tuple(x.detach().cpu().clone() for x in block)
        for block in states
    ]


def state_to_device(states, device):
    return [
        tuple(x.to(device) for x in block)
        for block in states
    ]


def state_diff(a, b):
    values = [
        (x.float() - y.float()).abs().reshape(-1)
        for sa, sb in zip(a, b, strict=True)
        for x, y in zip(sa, sb, strict=True)
    ]
    if not values:
        return float("nan")
    return torch.cat(values).max().item()


def tensor_max_diff(a, b):
    if a.shape != b.shape:
        return float("nan")
    return (a.float() - b.float()).abs().max().item()


def aligned_hidden_diff(candidate, event_ids, reference):
    order = np.argsort(np.asarray(event_ids))
    ids = np.asarray(event_ids, dtype=np.int64)[order]
    order_t = torch.as_tensor(order, dtype=torch.long, device=candidate.device)
    ids_t = torch.as_tensor(ids, dtype=torch.long, device=reference.device)
    aligned = candidate.index_select(1, order_t)
    expected = reference.index_select(1, ids_t)
    return tensor_max_diff(aligned, expected)


def aligned_prediction_diff(candidate, event_ids, reference):
    order = np.argsort(np.asarray(event_ids))
    ids = np.asarray(event_ids, dtype=np.int64)[order]
    order_t = torch.as_tensor(order, dtype=torch.long, device=candidate.device)
    ids_t = torch.as_tensor(ids, dtype=torch.long, device=reference.device)
    aligned = candidate.index_select(2, order_t)
    expected = reference.index_select(2, ids_t)
    return tensor_max_diff(aligned, expected)


@torch.inference_mode()
def run_order(tokens, model, group, mask, event_ids, state=None):
    outputs = []
    for event_id in event_ids:
        out, state = model.forward_stack_with_state(
            tokens[:, event_id:event_id + 1].contiguous(),
            group,
            mask,
            state,
        )
        outputs.append(out)
    if not outputs:
        raise RuntimeError("No events were processed.")
    return torch.cat(outputs, dim=1), state


@torch.inference_mode()
def run_chronological_with_checkpoints(
    tokens, model, group, mask, capture_points
):
    outputs = []
    state = None
    checkpoints = {}
    capture_seconds = {}

    for i in range(tokens.shape[1]):
        out, state = model.forward_stack_with_state(
            tokens[:, i:i + 1].contiguous(),
            group,
            mask,
            state,
        )
        outputs.append(out)

        boundary = i + 1
        if boundary in capture_points:
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            cpu_state = clone_state_cpu(state)
            buffer = io.BytesIO()
            torch.save({"states": cpu_state, "boundary": boundary}, buffer)
            checkpoints[boundary] = buffer.getvalue()

            torch.cuda.synchronize()
            capture_seconds[boundary] = time.perf_counter() - t0

    return torch.cat(outputs, dim=1), state, checkpoints, capture_seconds


@torch.inference_mode()
def decode(model, hidden, loc_scale):
    q = model._decode(hidden)
    q = model.scaler.re_scale(q, loc_scale)
    return q.sort(dim=1).values


def build_record_inputs(record, model, device, warmup_patches):
    context = torch.as_tensor(
        record.context, dtype=torch.float32, device=device
    ).reshape(1, -1)
    truth = torch.as_tensor(
        record.truth, dtype=torch.float32, device=device
    ).reshape(1, -1)

    patch = int(model.input_patch_size)
    stride = int(model.tokenizer.input_patch_stride)

    n = context.shape[-1] // stride
    context = context[:, -n * stride:]
    if n <= warmup_patches + 1:
        raise ValueError(
            f"Too few context patches: n={n}, warmup={warmup_patches}"
        )

    warmup_points = (warmup_patches - 1) * stride + patch
    _, loc_scale = model.scaler.scale(
        context[:, :warmup_points]
    )
    scaled_context = model.scaler.scale_with(context, loc_scale)
    patches, _ = model.tokenizer.input_transform(scaled_context)
    tokens = model._embed(patches)

    future_patch = torch.full(
        (1, patch), float("nan"), dtype=torch.float32, device=device
    )
    valid_future = min(int(truth.shape[-1]), patch)
    if valid_future > 0:
        future_patch[:, :valid_future] = truth[:, :valid_future]

    target_sequence = torch.cat([context, future_patch], dim=-1)
    targets = target_sequence.unfold(
        dimension=-1, size=patch, step=stride
    )

    if tokens.shape[1] != n or targets.shape[1] != n + 1:
        raise RuntimeError(
            f"Patch alignment failed: tokens={tokens.shape}, "
            f"targets={targets.shape}, expected n={n}"
        )

    group = torch.ones(1, device=device)
    mask = torch.ones(1, dtype=torch.bool, device=device)
    levels = model.quantiles.to(device=device, dtype=torch.float32)

    return tokens, targets, loc_scale, levels, group, mask, n, patch, stride


def score_predictions(q, event_ids, targets, levels, warmup_patches):
    positions = [
        pos for pos, event_id in enumerate(event_ids)
        if event_id >= warmup_patches
    ]
    scored_ids = [
        event_ids[pos] for pos in positions
    ]
    if not positions:
        return {
            "n_valid_points": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "mean_pinball": float("nan"),
            "coverage80": float("nan"),
            "width80": float("nan"),
        }

    pos_t = torch.as_tensor(
        positions, dtype=torch.long, device=q.device
    )
    target_idx = torch.as_tensor(
        [event_id + 1 for event_id in scored_ids],
        dtype=torch.long,
        device=targets.device,
    )

    q = q.index_select(2, pos_t)
    y = targets.index_select(1, target_idx)

    valid = torch.isfinite(y) & torch.isfinite(q).all(dim=1)
    if not valid.any():
        raise RuntimeError("No finite prediction/target pairs.")

    median_idx = int(torch.argmin((levels - 0.5).abs()).item())
    error = q[:, median_idx] - y
    mae = error.abs()[valid].mean()
    rmse = error[valid].square().mean().sqrt()

    levels_view = levels.view(1, -1, 1, 1)
    error_q = y.unsqueeze(1) - q
    pinball = torch.maximum(
        levels_view * error_q,
        (levels_view - 1.0) * error_q,
    )
    valid_q = valid.unsqueeze(1).expand_as(pinball)
    mean_pinball = pinball[valid_q].mean()

    coverage = (
        (y >= q[:, 0]) & (y <= q[:, -1])
    )[valid].float().mean()
    width = (q[:, -1] - q[:, 0])[valid].mean()

    return {
        "n_valid_points": int(valid.sum().item()),
        "mae": float(mae.item()),
        "rmse": float(rmse.item()),
        "mean_pinball": float(mean_pinball.item()),
        "coverage80": float(coverage.item()),
        "width80": float(width.item()),
    }


def make_arrival_order(n, late_ids, delay_depth):
    late_set = set(late_ids)
    arrival_time = {
        event_id: event_id + delay_depth
        if event_id in late_set else event_id
        for event_id in range(n)
    }
    # At equal arrival times, an on-time event is delivered before a
    # delayed event, so delay_depth=1 creates a genuine one-step inversion.
    return sorted(
        range(n),
        key=lambda event_id: (
            arrival_time[event_id],
            1 if event_id in late_set else 0,
            event_id,
        ),
    )


def watermark_order(arrival_order, delay_depth):
    pending = []
    max_seen = -1
    emitted = []
    release_positions = {}
    arrival_positions = {
        event_id: position
        for position, event_id in enumerate(arrival_order)
    }

    for position, event_id in enumerate(arrival_order):
        heapq.heappush(pending, event_id)
        max_seen = max(max_seen, event_id)
        watermark = max_seen - delay_depth

        while pending and pending[0] <= watermark:
            ready = heapq.heappop(pending)
            emitted.append(ready)
            release_positions[ready] = position

    while pending:
        ready = heapq.heappop(pending)
        emitted.append(ready)
        release_positions[ready] = len(arrival_order) - 1

    waits = [
        release_positions[event_id] - arrival_positions[event_id]
        for event_id in range(len(arrival_order))
    ]
    return emitted, waits


def make_late_ids(n, warmup, late_rate, delay_depth, seed, record_key):
    eligible = np.arange(warmup, n - delay_depth, dtype=np.int64)
    if eligible.size == 0:
        return []

    digest = hashlib.sha256(record_key.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "little")
    rng = np.random.default_rng(int(seed) + offset)

    count = max(1, int(round(late_rate * eligible.size)))
    count = min(count, eligible.size)
    selected = rng.choice(eligible, size=count, replace=False)
    return sorted(int(x) for x in selected)


def timed_run(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - t0


def package_versions():
    import importlib.metadata

    result = {}
    for package in [
        "torch", "fev", "datasets", "tirex-2", "numpy", "pandas"
    ]:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


FIELDS = [
    "dataset", "window", "series_id", "target_name", "seed",
    "late_rate", "delay_depth", "late_event_ids", "method",
    "checkpoint_interval", "n_events", "n_late", "n_dropped",
    "replayed_patches", "n_valid_points", "mae", "rmse",
    "mean_pinball", "coverage80", "width80",
    "full_replay_seconds", "recovery_seconds",
    "speedup_vs_full_replay", "checkpoint_size_bytes",
    "checkpoint_storage_bytes", "checkpoint_capture_seconds",
    "max_hidden_abs_diff", "max_prediction_abs_diff",
    "max_state_abs_diff", "buffer_wait_mean", "buffer_wait_p95",
    "buffer_wait_max", "peak_gpu_memory_gib",
]


def main():
    args = parse_args()

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA was requested but is not available.")

    seeds = parse_ints(args.seeds)
    late_rates = parse_floats(args.late_rates)
    delay_depths = parse_ints(args.delay_depths)
    checkpoint_intervals = parse_ints(args.checkpoint_intervals)

    if not seeds or not late_rates or not delay_depths or not checkpoint_intervals:
        raise ValueError("Seeds, rates, delays and checkpoint intervals must be nonempty.")
    if any(x <= 0 for x in delay_depths + checkpoint_intervals):
        raise ValueError("Delay depths and checkpoint intervals must be positive.")
    if any(not 0 < x < 1 for x in late_rates):
        raise ValueError("Late rates must be between 0 and 1.")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "oos_metrics.csv"
    summary_path = output_dir / "oos_summary.csv"
    manifest_path = output_dir / "oos_manifest.json"
    errors_path = output_dir / "errors.jsonl"

    if metrics_path.exists() and metrics_path.stat().st_size > 0:
        raise FileExistsError(
            f"{metrics_path} already contains results; choose a new --output-dir."
        )

    task_config_path = Path(args.task_config).resolve()
    task_config = yaml.safe_load(
        task_config_path.read_text(encoding="utf-8")
    )["tasks"]

    selected_datasets = {
        x.strip() for x in args.datasets.split(",") if x.strip()
    }
    if selected_datasets:
        task_config = [
            task for task in task_config
            if (task.get("task_name") or task.get("dataset_config"))
            in selected_datasets
        ]
    if not task_config:
        raise ValueError("No datasets selected.")

    task_windows = []
    for task in task_config:
        name = task.get("task_name") or task.get("dataset_config")
        print(f"\n[DATA] Loading {name}", flush=True)
        windows = load_fev_task_windows(
            task,
            max_windows=args.max_windows,
            context_length=args.context_length,
            max_series_per_window=args.max_series_per_window,
        )
        for window in windows:
            print(
                f"[DATA] {window.dataset} window={window.window} "
                f"series={len(window.records)} horizon={window.horizon}",
                flush=True,
            )
            task_windows.append(window)

    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        ).stdout.strip(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "host": platform.node(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "package_versions": package_versions(),
        "protocol": "causal patch-level one-step forecasting under delayed event arrivals",
        "device": args.device,
        "context_length": args.context_length,
        "max_windows": args.max_windows,
        "max_series_per_window": args.max_series_per_window,
        "warmup_patches": args.warmup_patches,
        "seeds": seeds,
        "late_rates": late_rates,
        "delay_depths": delay_depths,
        "checkpoint_intervals": checkpoint_intervals,
        "timing_repeats": args.timing_repeats,
        "datasets": [w.dataset for w in task_windows],
        "records_requested": sum(len(w.records) for w in task_windows),
        "records_completed": 0,
        "errors": 0,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    adapter = None
    row_count = 0
    record_count = 0

    with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()
        csv_file.flush()

        try:
            print("\n========== LOAD TIREX-2 ==========", flush=True)
            adapter = TiRex2Adapter(device=args.device)
            model = adapter.model.model
            model.eval()
            print("[MODEL] TiRex-2 state API ready", flush=True)

            for task_window in task_windows:
                for record in task_window.records:
                    if args.max_records > 0 and record_count >= args.max_records:
                        break

                    record_key = (
                        f"{record.dataset}|{record.window}|{record.series_id}"
                    )
                    print(
                        f"\n[RECORD {record_count + 1}] "
                        f"{record.dataset} window={record.window} "
                        f"{record.series_id}",
                        flush=True,
                    )

                    try:
                        if torch.cuda.is_available():
                            torch.cuda.reset_peak_memory_stats()

                        (
                            tokens, targets, loc_scale, levels,
                            group, mask, n, patch, stride,
                        ) = build_record_inputs(
                            record, model, args.device, args.warmup_patches
                        )

                        capture_points = {
                            boundary
                            for interval in checkpoint_intervals
                            for boundary in range(interval, n + 1, interval)
                        }

                        print(
                            f"[INPUT] patches={n} patch_size={patch} "
                            f"stride={stride} checkpoints={len(capture_points)}",
                            flush=True,
                        )

                        # Chronological oracle and reusable checkpoint snapshots.
                        (oracle_hidden, oracle_states, checkpoint_blobs,
                         capture_times), oracle_seconds = timed_run(
                            lambda: run_chronological_with_checkpoints(
                                tokens, model, group, mask, capture_points
                            )
                        )
                        oracle_q = decode(model, oracle_hidden, loc_scale)
                        oracle_ids = list(range(n))
                        oracle_metrics = score_predictions(
                            oracle_q, oracle_ids, targets, levels,
                            args.warmup_patches,
                        )

                        def emit(row):
                            nonlocal row_count
                            writer.writerow({key: row.get(key) for key in FIELDS})
                            csv_file.flush()
                            row_count += 1

                        base = {
                            "dataset": record.dataset,
                            "window": record.window,
                            "series_id": record.series_id,
                            "target_name": record.target_name,
                            "n_events": n,
                            "peak_gpu_memory_gib": float(
                                torch.cuda.max_memory_allocated() / (1024 ** 3)
                            ) if torch.cuda.is_available() else float("nan"),
                        }

                        emit({
                            **base,
                            "seed": -1,
                            "late_rate": 0.0,
                            "delay_depth": 0,
                            "late_event_ids": "",
                            "method": "chronological_oracle",
                            "checkpoint_interval": 0,
                            "n_late": 0,
                            "n_dropped": 0,
                            "replayed_patches": n,
                            **oracle_metrics,
                            "full_replay_seconds": oracle_seconds,
                            "recovery_seconds": 0.0,
                            "speedup_vs_full_replay": 1.0,
                            "checkpoint_size_bytes": 0,
                            "checkpoint_storage_bytes": 0,
                            "checkpoint_capture_seconds": 0.0,
                            "max_hidden_abs_diff": 0.0,
                            "max_prediction_abs_diff": 0.0,
                            "max_state_abs_diff": 0.0,
                        })

                        # Measure the full-replay baseline independently.
                        full_times = []
                        full_hidden = None
                        full_states = None
                        full_q = None
                        for _ in range(max(1, args.timing_repeats)):
                            def full_replay():
                                h, s = run_order(
                                    tokens, model, group, mask, oracle_ids
                                )
                                return h, s, decode(model, h, loc_scale)

                            (full_hidden, full_states, full_q), elapsed = timed_run(
                                full_replay
                            )
                            full_times.append(elapsed)
                        full_replay_seconds = statistics.median(full_times)

                        emit({
                            **base,
                            "seed": -1,
                            "late_rate": 0.0,
                            "delay_depth": 0,
                            "late_event_ids": "",
                            "method": "full_replay",
                            "checkpoint_interval": 0,
                            "n_late": 0,
                            "n_dropped": 0,
                            "replayed_patches": n,
                            **score_predictions(
                                full_q, oracle_ids, targets, levels,
                                args.warmup_patches,
                            ),
                            "full_replay_seconds": full_replay_seconds,
                            "recovery_seconds": full_replay_seconds,
                            "speedup_vs_full_replay": 1.0,
                            "checkpoint_size_bytes": 0,
                            "checkpoint_storage_bytes": 0,
                            "checkpoint_capture_seconds": 0.0,
                            "max_hidden_abs_diff": tensor_max_diff(
                                full_hidden, oracle_hidden
                            ),
                            "max_prediction_abs_diff": tensor_max_diff(
                                full_q, oracle_q
                            ),
                            "max_state_abs_diff": state_diff(
                                full_states, oracle_states
                            ),
                        })

                        for seed in seeds:
                            for late_rate in late_rates:
                                for delay_depth in delay_depths:
                                    late_ids = make_late_ids(
                                        n, args.warmup_patches, late_rate,
                                        delay_depth, seed, record_key,
                                    )
                                    if not late_ids:
                                        continue

                                    arrival_order = make_arrival_order(
                                        n, late_ids, delay_depth
                                    )

                                    common = {
                                        **base,
                                        "seed": seed,
                                        "late_rate": late_rate,
                                        "delay_depth": delay_depth,
                                        "late_event_ids": json.dumps(late_ids),
                                        "n_late": len(late_ids),
                                        "full_replay_seconds": full_replay_seconds,
                                    }

                                    # Naive append: process in arrival order.
                                    def naive_append():
                                        hidden, states = run_order(
                                            tokens, model, group, mask,
                                            arrival_order,
                                        )
                                        return hidden, states, decode(
                                            model, hidden, loc_scale
                                        )

                                    (b1_hidden, b1_states, b1_q), b1_seconds = (
                                        timed_run(naive_append)
                                    )
                                    emit({
                                        **common,
                                        "method": "naive_append",
                                        "checkpoint_interval": 0,
                                        "n_dropped": 0,
                                        "replayed_patches": n,
                                        **score_predictions(
                                            b1_q, arrival_order, targets, levels,
                                            args.warmup_patches,
                                        ),
                                        "recovery_seconds": b1_seconds,
                                        "speedup_vs_full_replay": (
                                            full_replay_seconds / b1_seconds
                                            if b1_seconds > 0 else float("nan")
                                        ),
                                        "checkpoint_size_bytes": 0,
                                        "checkpoint_storage_bytes": 0,
                                        "checkpoint_capture_seconds": 0.0,
                                        "max_hidden_abs_diff": aligned_hidden_diff(
                                            b1_hidden, arrival_order, oracle_hidden
                                        ),
                                        "max_prediction_abs_diff": aligned_prediction_diff(
                                            b1_q, arrival_order, oracle_q
                                        ),
                                        "max_state_abs_diff": state_diff(
                                            b1_states, oracle_states
                                        ),
                                    })

                                    # Drop late: reject any event older than the
                                    # latest event timestamp already processed.
                                    accepted_ids = []
                                    dropped_ids = []
                                    max_seen = -1
                                    for event_id in arrival_order:
                                        if event_id < max_seen:
                                            dropped_ids.append(event_id)
                                        else:
                                            accepted_ids.append(event_id)
                                            max_seen = event_id

                                    def drop_late():
                                        hidden, states = run_order(
                                            tokens, model, group, mask,
                                            accepted_ids,
                                        )
                                        return hidden, states, decode(
                                            model, hidden, loc_scale
                                        )

                                    (b2_hidden, b2_states, b2_q), b2_seconds = (
                                        timed_run(drop_late)
                                    )
                                    b2_metrics = score_predictions(
                                        b2_q, accepted_ids, targets, levels,
                                        args.warmup_patches,
                                    )
                                    emit({
                                        **common,
                                        "method": "drop_late",
                                        "checkpoint_interval": 0,
                                        "n_dropped": len(dropped_ids),
                                        "replayed_patches": len(accepted_ids),
                                        **b2_metrics,
                                        "recovery_seconds": b2_seconds,
                                        "speedup_vs_full_replay": (
                                            full_replay_seconds / b2_seconds
                                            if b2_seconds > 0 else float("nan")
                                        ),
                                        "checkpoint_size_bytes": 0,
                                        "checkpoint_storage_bytes": 0,
                                        "checkpoint_capture_seconds": 0.0,
                                        "max_hidden_abs_diff": aligned_hidden_diff(
                                            b2_hidden, accepted_ids, oracle_hidden
                                        ),
                                        "max_prediction_abs_diff": aligned_prediction_diff(
                                            b2_q, accepted_ids, oracle_q
                                        ),
                                        "max_state_abs_diff": state_diff(
                                            b2_states, oracle_states
                                        ),
                                    })

                                    # Watermark buffer: delay emission until
                                    # the bounded-lateness window is safe. This
                                    # avoids replay but adds event-time waiting.
                                    buffered_order, buffer_waits = watermark_order(
                                        arrival_order, delay_depth
                                    )
                                    if buffered_order != list(range(n)):
                                        raise RuntimeError(
                                            "Watermark buffer failed to restore chronological order."
                                        )

                                    def run_watermark():
                                        hidden, states = run_order(
                                            tokens, model, group, mask,
                                            buffered_order,
                                        )
                                        return hidden, states, decode(
                                            model, hidden, loc_scale
                                        )

                                    (wm_hidden, wm_states, wm_q), wm_seconds = (
                                        timed_run(run_watermark)
                                    )
                                    emit({
                                        **common,
                                        "method": "watermark_buffer",
                                        "checkpoint_interval": 0,
                                        "n_dropped": 0,
                                        "replayed_patches": n,
                                        **score_predictions(
                                            wm_q, buffered_order, targets,
                                            levels, args.warmup_patches,
                                        ),
                                        "recovery_seconds": wm_seconds,
                                        "speedup_vs_full_replay": (
                                            full_replay_seconds / wm_seconds
                                            if wm_seconds > 0 else float("nan")
                                        ),
                                        "checkpoint_size_bytes": 0,
                                        "checkpoint_storage_bytes": 0,
                                        "checkpoint_capture_seconds": 0.0,
                                        "max_hidden_abs_diff": aligned_hidden_diff(
                                            wm_hidden, buffered_order, oracle_hidden
                                        ),
                                        "max_prediction_abs_diff": aligned_prediction_diff(
                                            wm_q, buffered_order, oracle_q
                                        ),
                                        "max_state_abs_diff": state_diff(
                                            wm_states, oracle_states
                                        ),
                                        "buffer_wait_mean": float(np.mean(buffer_waits)),
                                        "buffer_wait_p95": float(np.quantile(buffer_waits, 0.95)),
                                        "buffer_wait_max": int(max(buffer_waits)),
                                    })

                                    # Checkpoint replay: restore the latest
                                    # checkpoint strictly before the earliest
                                    # late event, then replay the chronological
                                    # suffix exactly once.
                                    for interval in checkpoint_intervals:
                                        cp_idx = (
                                            min(late_ids) // interval
                                        ) * interval
                                        blob = (
                                            checkpoint_blobs.get(cp_idx)
                                            if cp_idx > 0 else None
                                        )

                                        def checkpoint_replay():
                                            if blob is None:
                                                restored_state = None
                                            else:
                                                payload = torch.load(
                                                    io.BytesIO(blob),
                                                    map_location="cpu",
                                                    weights_only=True,
                                                )
                                                restored_state = state_to_device(
                                                    payload["states"], args.device
                                                )

                                            suffix_ids = list(range(cp_idx, n))
                                            suffix_hidden, suffix_states = run_order(
                                                tokens, model, group, mask,
                                                suffix_ids, restored_state,
                                            )
                                            suffix_q = decode(
                                                model, suffix_hidden, loc_scale
                                            )
                                            return (
                                                suffix_hidden, suffix_states,
                                                suffix_q, suffix_ids,
                                            )

                                        (
                                            (suffix_hidden, suffix_states,
                                             suffix_q, suffix_ids),
                                            recovery_seconds,
                                        ) = timed_run(checkpoint_replay)

                                        recovered_hidden = torch.cat(
                                            [oracle_hidden[:, :cp_idx], suffix_hidden],
                                            dim=1,
                                        ) if cp_idx > 0 else suffix_hidden
                                        recovered_q = torch.cat(
                                            [oracle_q[:, :, :cp_idx, :], suffix_q],
                                            dim=2,
                                        ) if cp_idx > 0 else suffix_q

                                        recovered_metrics = score_predictions(
                                            recovered_q, oracle_ids, targets,
                                            levels, args.warmup_patches,
                                        )

                                        sample_blob = checkpoint_blobs.get(interval)
                                        one_checkpoint_bytes = (
                                            len(sample_blob) if sample_blob is not None else 0
                                        )
                                        stored_count = n // interval
                                        storage_bytes = (
                                            one_checkpoint_bytes * stored_count
                                        )
                                        capture_seconds = sum(
                                            capture_times.get(boundary, 0.0)
                                            for boundary in range(
                                                interval, n + 1, interval
                                            )
                                        )

                                        emit({
                                            **common,
                                            "method": "checkpoint_replay",
                                            "checkpoint_interval": interval,
                                            "n_dropped": 0,
                                            "replayed_patches": n - cp_idx,
                                            **recovered_metrics,
                                            "recovery_seconds": recovery_seconds,
                                            "speedup_vs_full_replay": (
                                                full_replay_seconds / recovery_seconds
                                                if recovery_seconds > 0
                                                else float("nan")
                                            ),
                                            "checkpoint_size_bytes": one_checkpoint_bytes,
                                            "checkpoint_storage_bytes": storage_bytes,
                                            "checkpoint_capture_seconds": capture_seconds,
                                            "max_hidden_abs_diff": tensor_max_diff(
                                                recovered_hidden, oracle_hidden
                                            ),
                                            "max_prediction_abs_diff": tensor_max_diff(
                                                recovered_q, oracle_q
                                            ),
                                            "max_state_abs_diff": state_diff(
                                                suffix_states, oracle_states
                                            ),
                                        })

                                    print(
                                        f"[DONE] seed={seed} rate={late_rate:.2f} "
                                        f"delay={delay_depth} late={len(late_ids)} "
                                        f"dropped={len(dropped_ids)}",
                                        flush=True,
                                    )

                        record_count += 1
                        manifest["records_completed"] = record_count
                        manifest["rows_written"] = row_count
                        manifest["last_record"] = record_key
                        manifest["updated_utc"] = datetime.now(
                            timezone.utc
                        ).isoformat()
                        manifest_path.write_text(
                            json.dumps(manifest, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )

                        del (
                            tokens, targets, loc_scale, levels, oracle_hidden,
                            oracle_states, oracle_q, checkpoint_blobs,
                            full_hidden, full_states, full_q,
                        )
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    except Exception as exc:
                        manifest["errors"] += 1
                        error = {
                            "record": record_key,
                            "error": repr(exc),
                            "traceback": traceback.format_exc(),
                            "time_utc": datetime.now(timezone.utc).isoformat(),
                        }
                        with errors_path.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(error, ensure_ascii=False) + "\n")
                        print(f"[ERROR] {record_key}: {exc}", flush=True)
                        if args.stop_on_error:
                            raise

                if args.max_records > 0 and record_count >= args.max_records:
                    break

        finally:
            if adapter is not None:
                adapter.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["records_completed"] = record_count
    manifest["rows_written"] = row_count
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        group_columns = [
            "dataset", "method", "late_rate", "delay_depth",
            "checkpoint_interval",
        ]
        metric_columns = [
            "mae", "rmse", "mean_pinball", "coverage80", "width80",
            "recovery_seconds", "speedup_vs_full_replay",
            "checkpoint_storage_bytes", "max_hidden_abs_diff",
            "max_prediction_abs_diff", "max_state_abs_diff",
        ]
        available = [c for c in metric_columns if c in df.columns]
        summary = (
            df.groupby(group_columns, dropna=False)[available]
            .agg(["mean", "std"])
        )
        summary.columns = [
            f"{metric}_{stat}" for metric, stat in summary.columns
        ]
        summary.reset_index().to_csv(summary_path, index=False)

    print("\n========== OOS BASELINE FINISHED ==========", flush=True)
    print("Records completed:", record_count, flush=True)
    print("Rows written:", row_count, flush=True)
    print("Errors:", manifest["errors"], flush=True)
    print("Metrics:", metrics_path, flush=True)
    print("Summary:", summary_path, flush=True)
    print("Manifest:", manifest_path, flush=True)


if __name__ == "__main__":
    main()
