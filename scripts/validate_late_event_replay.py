import gc
import time
import torch
import yaml

from pathlib import Path
from tirex2 import TimeseriesType
from baselines.foundation_models.tirex2 import TiRex2Adapter
from tsfm_oos.data import load_fev_task_windows

DEVICE = "cuda"
LATE_IDX = 40
TOL = {"rtol": 0.03, "atol": 0.03}
SCHEDULE = [1, 2, 4]


def clone_states(states):
    return [
        tuple(x.detach().clone() for x in block)
        for block in states
    ]


def cpu_states(states):
    return [
        tuple(x.detach().cpu().clone() for x in block)
        for block in states
    ]


def gpu_states(states):
    return [
        tuple(x.to(DEVICE) for x in block)
        for block in states
    ]


def state_diff(a, b):
    return max(
        (
            (x.float() - y.float()).abs().max().item()
            for sa, sb in zip(a, b, strict=True)
            for x, y in zip(sa, sb, strict=True)
        ),
        default=0.0,
    )


def run_stream(tokens, model, group, mask, initial_state=None):
    outputs = []
    state = initial_state
    pos = 0
    idx = 0

    while pos < tokens.shape[1]:
        size = min(
            SCHEDULE[idx % len(SCHEDULE)],
            tokens.shape[1] - pos,
        )

        out, state = model.forward_stack_with_state(
            tokens[:, pos:pos+size].contiguous(),
            group,
            mask,
            state,
        )

        outputs.append(out)
        pos += size
        idx += 1

    return torch.cat(outputs, dim=1), state


def check(name, a, b):
    try:
        torch.testing.assert_close(a, b, **TOL)
        print(f"[PASS] {name}")
        return True
    except AssertionError as e:
        print(f"[EXPECTED/OBSERVED DIFFERENCE] {name}")
        print(str(e)[:600])
        return False


def unchanged(a, b):
    return all(
        torch.equal(x, y)
        for sa, sb in zip(a, b, strict=True)
        for x, y in zip(sa, sb, strict=True)
    )


adapter = None

try:
    torch.manual_seed(42)

    print("========== ENVIRONMENT ==========")
    print("Torch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    cfg = yaml.safe_load(
        Path("configs/datasets/fev_pilot.yaml").read_text()
    )["tasks"][0]

    windows = load_fev_task_windows(
        cfg,
        max_windows=1,
        context_length=2048,
        max_series_per_window=1,
    )

    window = windows[0]
    record = window.records[0]

    print("Dataset:", window.dataset)
    print("Series:", record.series_id)

    adapter = TiRex2Adapter(device=DEVICE)
    model = adapter.model.model
    model.eval()

    ts = TimeseriesType(
        target=torch.as_tensor(
            record.context, dtype=torch.float32
        ).unsqueeze(0),
        past_covariates=None,
        future_covariates=None,
    )

    _, batch, _, _ = adapter.model._prepare_input(
        [ts], window.horizon, tta_diff=False
    )

    tokens, group, mask, _, _, _ = model._prepare_forward(batch)

    if mask is None:
        mask = torch.ones(
            tokens.shape[0], dtype=torch.bool, device=DEVICE
        )

    n = len(record.context) // model.input_patch_size
    tokens = tokens[:, :n].contiguous()

    assert n > LATE_IDX + 1

    print("Patches:", n)
    print("Late patch:", LATE_IDX)

    # B0: chronological oracle
    print("\n========== B0: ORACLE ==========")

    with torch.inference_mode():
        oracle, oracle_states = model.forward_stack_with_state(
            tokens, group, mask
        )
        oracle_q = model._decode(oracle)

    # Prefix: events that arrived before the late event
    print("\n========== CHECKPOINT CREATION ==========")

    prefix, prefix_states = run_stream(
        tokens[:, :LATE_IDX],
        model, group, mask,
    )

    checkpoint_path = Path("/tmp/tirex_late_event_checkpoint.pt")

    torch.save(
        {
            "states": cpu_states(prefix_states),
            "late_idx": LATE_IDX,
        },
        checkpoint_path,
    )

    checkpoint_bytes = checkpoint_path.stat().st_size

    print("Checkpoint bytes:", checkpoint_bytes)

    # Simulate later events arriving before patch 40.
    print("\n========== OUT-OF-ORDER ARRIVAL ==========")

    suffix = tokens[:, LATE_IDX+1:]

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    suffix_hidden, advanced_states = run_stream(
        suffix, model, group, mask, prefix_states
    )

    torch.cuda.synchronize()
    arrival_seconds = time.perf_counter() - t0

    print("Processed patches:", LATE_IDX, "to", n-1,
          "(excluding late patch)")
    print("Arrival processing seconds:", arrival_seconds)

    # B1: append the old event to the advanced state.
    print("\n========== B1: APPEND LATE ==========")

    t0 = time.perf_counter()

    _, append_states = model.forward_stack_with_state(
        tokens[:, LATE_IDX:LATE_IDX+1],
        group,
        mask,
        clone_states(advanced_states),
    )

    torch.cuda.synchronize()
    append_seconds = time.perf_counter() - t0

    b1_diff = state_diff(append_states, oracle_states)

    print("B1 final state max difference:", b1_diff)
    print("B1 append seconds:", append_seconds)

    # Do not compare B1's last hidden to the oracle's last hidden:
    # they represent different event timestamps.

    # B2: drop the late event.
    print("\n========== B2: DROP LATE ==========")

    b2_diff = state_diff(advanced_states, oracle_states)

    b2_hidden_ok = check(
        "B2 latest-event hidden",
        suffix_hidden[:, -1:],
        oracle[:, -1:],
    )

    b2_prediction_ok = check(
        "B2 latest-event quantiles",
        model._decode(suffix_hidden[:, -1:]),
        oracle_q[:, :, -1:, :],
    )

    print("B2 final state max difference:", b2_diff)

    # B4: full replay after late arrival.
    print("\n========== B4: FULL REPLAY ==========")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    full_hidden, full_states = run_stream(
        tokens, model, group, mask
    )

    torch.cuda.synchronize()
    b4_seconds = time.perf_counter() - t0

    b4_hidden_ok = check(
        "B4 full replay hidden",
        full_hidden, oracle,
    )

    b4_prediction_ok = check(
        "B4 full replay quantiles",
        model._decode(full_hidden),
        oracle_q,
    )

    print("B4 state max difference:",
          state_diff(full_states, oracle_states))
    print("B4 replay seconds:", b4_seconds)

    # B5: restore the checkpoint created before patch 40,
    # then replay patch 40 and every subsequent patch.
    print("\n========== B5: CHECKPOINT RECOVERY ==========")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    saved = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    restored_states = gpu_states(saved["states"])
    restored_snapshot = clone_states(restored_states)

    recovered_hidden, recovered_states = run_stream(
        tokens[:, LATE_IDX:],
        model,
        group,
        mask,
        restored_states,
    )

    torch.cuda.synchronize()
    b5_seconds = time.perf_counter() - t0

    b5_hidden_ok = check(
        "B5 recovered hidden",
        recovered_hidden,
        oracle[:, LATE_IDX:],
    )

    b5_prediction_ok = check(
        "B5 recovered quantiles",
        model._decode(recovered_hidden),
        oracle_q[:, :, LATE_IDX:, :],
    )

    b5_immutable = unchanged(
        restored_states, restored_snapshot
    )

    print("B5 checkpoint immutable:", b5_immutable)
    print("B5 final state max difference:",
          state_diff(recovered_states, oracle_states))
    print("B5 recovery seconds:", b5_seconds)

    checkpoint_path.unlink(missing_ok=True)

    print("\n========== FINAL SUMMARY ==========")

    results = {
        "B1_APPEND_STATE_DIFF": b1_diff,
        "B2_DROP_STATE_DIFF": b2_diff,
        "B2_HIDDEN": b2_hidden_ok,
        "B2_PREDICTION": b2_prediction_ok,
        "B4_HIDDEN": b4_hidden_ok,
        "B4_PREDICTION": b4_prediction_ok,
        "B5_HIDDEN": b5_hidden_ok,
        "B5_PREDICTION": b5_prediction_ok,
        "B5_IMMUTABLE": b5_immutable,
        "B4_SECONDS": b4_seconds,
        "B5_SECONDS": b5_seconds,
        "CHECKPOINT_BYTES": checkpoint_bytes,
    }

    for key, value in results.items():
        print(f"{key}={value}")

    smoke_pass = (
        b4_hidden_ok
        and b4_prediction_ok
        and b5_hidden_ok
        and b5_prediction_ok
        and b5_immutable
    )

    print("LATE_EVENT_RECOVERY_SMOKE=", "PASS" if smoke_pass else "FAIL")

    if not smoke_pass:
        raise RuntimeError("Late-event recovery validation failed.")

finally:
    if adapter is not None:
        adapter.close()

    gc.collect()
    torch.cuda.empty_cache()
