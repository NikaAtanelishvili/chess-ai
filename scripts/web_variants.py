"""Model variants for the browser (fp32, fp16, int8) and their accuracy against fp32.

For the browser speed test: writes variants of the base network's ONNX export and measures
each on validation positions with ONNX Runtime on the CPU. Accuracy: how often the variant's
best legal move equals fp32's (top-1 agreement), and how far its value v = P(win) - P(loss)
is from fp32's. A variant is acceptable with top-1 agreement >= 99% and mean |dv| <= 0.01.
Native speed (ONNX Runtime CPU, 1 and 4 threads) is measured too, as a reference for the
browser's numbers.

    uv run --extra onnx python scripts/web_variants.py \
        --onnx runs/hf/chessnet-base/model.onnx --shards data/val-shard/shards \
        --out web/public/models
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.float16 import convert_float_to_float16

from chessnet.data.shards import load_shard
from chessnet.encoding.board import encode_board
from chessnet.encoding.moves import legal_mask
from chessnet.encoding.packed import unpack_board
from chessnet.weights import HUB_MODELS, sha256_of

BATCHES = (1, 16, 32, 64)


def positions(records: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Input planes and legal-move masks of records (the boards as the mover sees them)."""
    boards = [unpack_board(record) for record in records]
    return (np.stack([encode_board(board) for board in boards]),
            np.stack([legal_mask(board) for board in boards]))  # fmt: skip


class Calibration(CalibrationDataReader):
    def __init__(self, planes: np.ndarray, batch: int = 32) -> None:
        self.batches = iter(
            [{"planes": planes[i : i + batch]} for i in range(0, len(planes), batch)]
        )

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self.batches, None)


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run(
    sess: ort.InferenceSession, planes: np.ndarray, batch: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    policies, values = [], []
    for start in range(0, len(planes), batch):
        policy, value = sess.run(["policy", "value"], {"planes": planes[start : start + batch]})
        policies.append(policy)
        values.append(value)
    return np.concatenate(policies), np.concatenate(values)


def scalar_value(wdl_logits: np.ndarray) -> np.ndarray:
    exp = np.exp(wdl_logits - wdl_logits.max(axis=1, keepdims=True))
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    return probabilities[:, 0] - probabilities[:, 2]


def speed(
    sess: ort.InferenceSession, planes: np.ndarray, batch: int, seconds: float = 1.5
) -> float:
    """Milliseconds per batch, after a warm-up."""
    feed = {"planes": planes[:batch]}
    for _ in range(3):
        sess.run(None, feed)
    runs, started = 0, time.perf_counter()
    while time.perf_counter() - started < seconds or runs < 5:
        sess.run(None, feed)
        runs += 1
    return (time.perf_counter() - started) / runs * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=5000)
    parser.add_argument("--calibration", type=int, default=512)
    args = parser.parse_args()
    if sha256_of(args.onnx) != HUB_MODELS["base"].files["model.onnx"]:
        raise SystemExit(f"{args.onnx} is not the released model.onnx")
    records = load_shard(next(args.shards.glob("val-*.npy")))
    test, test_masks = positions(records[: args.positions])
    calibration, _ = positions(records[-args.calibration :])  # positions not tested on
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    paths = {"fp32": out / "fp32.onnx", "fp16": out / "fp16.onnx", "int8": out / "int8.onnx",
             "int8-dynamic": out / "int8-dynamic.onnx"}  # fmt: skip
    shutil.copyfile(args.onnx, paths["fp32"])
    fp16 = convert_float_to_float16(onnx.load(str(args.onnx)), keep_io_types=True)
    onnx.save(fp16, str(paths["fp16"]))
    prepared = out / "prepared.onnx"
    quant_pre_process(str(args.onnx), str(prepared))
    quantize_static(str(prepared), str(paths["int8"]), Calibration(calibration),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)  # fmt: skip
    quantize_dynamic(str(prepared), str(paths["int8-dynamic"]), weight_type=QuantType.QInt8)
    prepared.unlink()

    reference_policy, reference_value = run(session(paths["fp32"], 4), test)
    masked = np.where(test_masks, reference_policy, -np.inf).argmax(axis=1)
    reference_v = scalar_value(reference_value)
    report: dict[str, dict[str, object]] = {}
    for name, path in paths.items():
        entry: dict[str, object] = {"file": path.name, "bytes": path.stat().st_size}
        try:
            four = session(path, 4)
        except Exception as error:  # an operator without a CPU kernel for this type
            entry["error"] = f"{type(error).__name__}: {str(error)[:200]}"
            report[name] = entry
            print(name, entry["error"])
            continue
        policy, value = run(four, test)
        v = scalar_value(value)
        entry["top1_agreement"] = float(
            np.mean(np.where(test_masks, policy, -np.inf).argmax(axis=1) == masked)
        )
        entry["mean_abs_dv"] = float(np.mean(np.abs(v - reference_v)))
        entry["max_abs_dv"] = float(np.max(np.abs(v - reference_v)))
        entry["acceptable"] = entry["top1_agreement"] >= 0.99 and entry["mean_abs_dv"] <= 0.01
        native: dict[str, dict[str, float]] = {}
        for threads, sess in ((4, four), (1, session(path, 1))):
            native[f"{threads}t"] = {str(b): round(speed(sess, test, b), 3) for b in BATCHES}
        entry["native_ms"] = native
        report[name] = entry
        print(f"{name:13} {entry['bytes'] / 1e6:6.2f} MB  top-1 {entry['top1_agreement']:.4f}  "
              f"mean|dv| {entry['mean_abs_dv']:.5f}  max|dv| {entry['max_abs_dv']:.4f}  "
              f"native 4 threads ms/batch {entry['native_ms']['4t']}")  # fmt: skip
    summary = {"positions": len(test), "calibration": len(calibration),
               "onnxruntime": ort.__version__, "variants": report}  # fmt: skip
    (out / "variants.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
