import gc
import time
import statistics
import torch

from pathlib import Path
from tsfm_oos.data import load_fev_task_windows
from baselines.foundation_models.tirex2 import TiRex2Adapter

DEVICE = "cuda"
LATE = 40
WARMUP = 8
REPEATS = 5


def clone_state(states):
    return [
        tuple(x.detach().clone() for x in block)
        for block in states
    ]


def state_diff(a, b):
    values = [
        (x.float() - y.float()).abs().flatten()
        for sa, sb in zip(a, b, strict=True)
        for x, y in zip(sa, sb, strict=True)
    ]
    d = torch.cat(values)
    return {
        "max": d.max().item(),
        "mean": d.mean().item(),
        "p99": torch.quantile(d, 0.99).item(),
    }


def tensor_diff(a, b):
    d = (a.float() - b.float()).abs().flatten()
    return {
        "max": d.max().item(),
        "mean": d.mean().item(),
        "p99": torch.quantile(d, 0.99).item(),
    }


@torch.inference_mode()
def run_stream(tokens, model, group, mask, state=None):
    outputs = []

    for i in range(tokens.shape[1]):
        out, state = model.forward_stack_with_state(
            tokens[:, i:i+1].contiguous(),
            group,
            mask,
            state,
        )
        outputs.append(out)

    return torch.cat(outputs, dim=1), state


def decode(model, hidden, loc_scale):
    q = model._decode(hidden)
    q = model.scaler.re_scale(q, loc_scale)
    return q.sort(dim=1).values


def score(q, event_ids, targets, levels, name):
    indices = torch.tensor(
        [i + 1 for i in event_ids],
        dtype=torch.long,
        device=targets.device,
    )

    y = targets.index_select(1, indices)

    median = int(torch.argmin((levels - 0.5).abs()))
    q50 = q[:, median]

    valid = torch.isfinite(y) & torch.isfinite(q).all(dim=1)

    if valid.sum().item() == 0:
        raise RuntimeError(f"{name}: no valid target points")

    error = y - q50

    mae = error.abs()[valid].mean()
    rmse = error[valid].square().mean().sqrt()

    levels_view = levels.view(1, -1, 1, 1)
    error_q = y.unsqueeze(1) - q

    pinball = torch.maximum(
        levels_view * error_q,
        (levels_view - 1) * error_q,
    )

    valid_q = valid.unsqueeze(1).expand_as(pinball)

    pinball_mean = pinball[valid_q].mean()

    coverage = (
        (y >= q[:, 0]) & (y <= q[:, -1])
    )[valid].float().mean()

    width = (q[:, -1] - q[:, 0])[valid].mean()

    result = {
        "n_patches": len(event_ids),
        "n_points": int(valid.sum().item()),
        "MAE": mae.item(),
        "RMSE": rmse.item(),
        "Pinball": pinball_mean.item(),
        "Coverage80": coverage.item(),
        "Width80": width.item(),
    }

    print(f"\n[{name}]")
    for k, v in result.items():
        print(f"{k}: {v}")

    return result


def measure(fn, repeats=REPEATS):
    times = []
    result = None

    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        result = fn()

        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    return result, times


adapter = None
checkpoint = Path("/tmp/tirex_lsr_v3.pt")

try:
    torch.manual_seed(42)

    print("========== ENVIRONMENT ==========")
    print("Torch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    cfg = __import__("yaml").safe_load(
        Path("configs/datasets/fev_pilot.yaml").read_text()
    )["tasks"][0]

    windows = load_fev_task_windows(
        cfg,
        max_windows=1,
        context_length=2048,
        max_series_per_window=1,
    )

    record = windows[0].records[0]

    print("Dataset:", record.dataset)
    print("Series:", record.series_id)
    print("Context length:", len(record.context))
    print("Truth length:", len(record.truth))

    adapter = TiRex2Adapter(device=DEVICE)
    model = adapter.model.model
    model.eval()

    # --------------------------------------------------
    # 1. Use actual data, not internally padded batch["x"]
    # --------------------------------------------------

    context = torch.as_tensor(
        record.context,
        dtype=torch.float32,
        device=DEVICE,
    ).reshape(1, -1)

    truth = torch.as_tensor(
        record.truth,
        dtype=torch.float32,
        device=DEVICE,
    ).reshape(1, -1)

    patch = model.input_patch_size
    stride = model.tokenizer.input_patch_stride

    assert len(record.context) % stride == 0
    assert truth.shape[-1] >= patch

    n = context.shape[-1] // stride

    assert n > LATE + 1

    # --------------------------------------------------
    # 2. Causal normalization using warm-up only
    # --------------------------------------------------

    warmup_points = (WARMUP - 1) * stride + patch

    _, loc_scale = model.scaler.scale(
        context[:, :warmup_points]
    )

    scaled_context = model.scaler.scale_with(
        context,
        loc_scale,
    )

    patches, _ = model.tokenizer.input_transform(
        scaled_context
    )

    tokens = model._embed(patches)

    # One target variate in one group.
    group = torch.ones(1, device=DEVICE)
    mask = torch.ones(1, dtype=torch.bool, device=DEVICE)

    # 64 context patches + 1 real future target patch.
    sequence = torch.cat(
        [context, truth[:, :patch]],
        dim=-1,
    )

    targets = sequence.unfold(
        dimension=-1,
        size=patch,
        step=stride,
    )

    assert tokens.shape[1] == n
    assert targets.shape[1] == n + 1

    levels = model.quantiles.to(
        device=DEVICE,
        dtype=torch.float32,
    )

    print("\n========== CAUSAL INPUT ==========")
    print("Warmup patches:", WARMUP)
    print("Actual context patches:", n)
    print("Tokens:", tuple(tokens.shape))
    print("Target patches:", tuple(targets.shape))
    print("Patch size:", patch)

    # --------------------------------------------------
    # 3. B0: chronological online oracle
    # --------------------------------------------------

    print("\n========== B0: CHRONOLOGICAL ORACLE ==========")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    oracle, oracle_states = run_stream(
        tokens, model, group, mask
    )

    torch.cuda.synchronize()
    b0_seconds = time.perf_counter() - t0

    oracle_q = decode(model, oracle, loc_scale)

    all_ids = list(range(n))
    evaluation_ids = list(range(WARMUP, n))

    score(
        oracle_q[:, :, WARMUP:, :],
        evaluation_ids,
        targets,
        levels,
        "B0",
    )

    # --------------------------------------------------
    # 4. Create checkpoint after event 39
    # --------------------------------------------------

    print("\n========== CHECKPOINT ==========")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    prefix, prefix_states = run_stream(
        tokens[:, :LATE],
        model,
        group,
        mask,
    )

    torch.cuda.synchronize()
    prefix_seconds = time.perf_counter() - t0

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    torch.save(
        {
            "states": [
                tuple(x.detach().cpu().clone() for x in block)
                for block in prefix_states
            ],
            "late_idx": LATE,
        },
        checkpoint,
    )

    save_seconds = time.perf_counter() - t0
    checkpoint_bytes = checkpoint.stat().st_size

    print("Checkpoint bytes:", checkpoint_bytes)
    print("Prefix processing:", prefix_seconds)
    print("Checkpoint save:", save_seconds)

    # --------------------------------------------------
    # 5. B2: discard late event, process 41..63
    # --------------------------------------------------

    print("\n========== B2: DROP LATE EVENT ==========")

    b2_ids = list(range(LATE + 1, n))

    b2_hidden, b2_states = run_stream(
        tokens[:, LATE+1:],
        model,
        group,
        mask,
        clone_state(prefix_states),
    )

    b2_q = decode(model, b2_hidden, loc_scale)

    score(
        oracle_q[:, :, LATE+1:, :],
        b2_ids,
        targets,
        levels,
        "B0_OVERLAP_B2",
    )

    score(
        b2_q,
        b2_ids,
        targets,
        levels,
        "B2_DROP",
    )

    print("B2 hidden difference:",
          tensor_diff(b2_hidden, oracle[:, LATE+1:]))

    print("B2 prediction difference:",
          tensor_diff(b2_q, oracle_q[:, :, LATE+1:, :]))

    print("B2 state difference:",
          state_diff(b2_states, oracle_states))

    # --------------------------------------------------
    # 6. B1: naive append after later events
    # --------------------------------------------------

    print("\n========== B1: NAIVE APPEND ==========")

    _, b1_states = model.forward_stack_with_state(
        tokens[:, LATE:LATE+1],
        group,
        mask,
        clone_state(b2_states),
    )

    print("Late event appended after events 41..63.")
    print("This is deliberately nonchronological.")
    print("Its output is not time-aligned with the oracle.")

    # --------------------------------------------------
    # 7. B4: full chronological replay
    # --------------------------------------------------

    print("\n========== B4: FULL REPLAY ==========")

    def run_b4():
        return run_stream(
            tokens, model, group, mask
        )

    # Warm-up before timing.
    _ = run_b4()

    b4_out, b4_times = measure(run_b4)

    b4_hidden, b4_states = b4_out
    b4_q = decode(model, b4_hidden, loc_scale)

    score(
        b4_q[:, :, WARMUP:, :],
        evaluation_ids,
        targets,
        levels,
        "B4_FULL_REPLAY",
    )

    print("B4 hidden difference:",
          tensor_diff(b4_hidden, oracle))

    print("B4 state difference:",
          state_diff(b4_states, oracle_states))

    # --------------------------------------------------
    # 8. B5: restore checkpoint and replay 40..63
    # --------------------------------------------------

    print("\n========== B5: CHECKPOINT RECOVERY ==========")

    def run_b5():
        saved = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        restored = [
            tuple(x.to(DEVICE) for x in block)
            for block in saved["states"]
        ]

        snapshot = clone_state(restored)

        hidden, states = run_stream(
            tokens[:, LATE:],
            model,
            group,
            mask,
            restored,
        )

        immutable = all(
            torch.equal(x, y)
            for sa, sb in zip(
                restored, snapshot, strict=True
            )
            for x, y in zip(sa, sb, strict=True)
        )

        return hidden, states, immutable

    # Warm-up before timing.
    _ = run_b5()

    b5_out, b5_times = measure(run_b5)

    b5_hidden, b5_states, immutable = b5_out

    b5_ids = list(range(LATE, n))
    b5_q = decode(model, b5_hidden, loc_scale)

    score(
        oracle_q[:, :, LATE:, :],
        b5_ids,
        targets,
        levels,
        "B0_OVERLAP_B5",
    )

    score(
        b5_q,
        b5_ids,
        targets,
        levels,
        "B5_RECOVERY",
    )

    print("B5 hidden difference:",
          tensor_diff(b5_hidden, oracle[:, LATE:]))

    print("B5 prediction difference:",
          tensor_diff(b5_q, oracle_q[:, :, LATE:, :]))

    print("B5 state difference:",
          state_diff(b5_states, oracle_states))

    print("Checkpoint immutable:", immutable)

    # --------------------------------------------------
    # 9. Repeated timing summary
    # --------------------------------------------------

    b4_median = statistics.median(b4_times)
    b5_median = statistics.median(b5_times)

    print("\n========== TIMING SUMMARY ==========")

    print("B0 first run:", b0_seconds)
    print("B4 times:", b4_times)
    print("B5 times:", b5_times)

    print("B4 median:", b4_median)
    print("B5 median:", b5_median)

    print("Recovery speedup:", b4_median / b5_median)
    print(
        "Recovery latency reduction:",
        (1 - b5_median / b4_median) * 100,
        "%",
    )

    print("\n========== FINAL SUMMARY ==========")

    print("ACTUAL_CONTEXT_PATCHES:", n)
    print("B2_FORECASTS:", len(b2_ids))
    print("B5_FORECASTS:", len(b5_ids))
    print("CHECKPOINT_BYTES:", checkpoint_bytes)
    print("CHECKPOINT_IMMUTABLE:", immutable)

    print("B4_REPLAY_MEDIAN:", b4_median)
    print("B5_RECOVERY_MEDIAN:", b5_median)

    print("B4_B5_HIDDEN_MATCH:",
          torch.allclose(b4_hidden, oracle, rtol=0.03, atol=0.03))

    print("B5_ORACLE_MATCH:",
          torch.allclose(b5_hidden, oracle[:, LATE:], rtol=0.03, atol=0.03))

    print("\nLSR_V3_FINISHED=PASS")

finally:
    checkpoint.unlink(missing_ok=True)

    if adapter is not None:
        adapter.close()

    gc.collect()
    torch.cuda.empty_cache()
