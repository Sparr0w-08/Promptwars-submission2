"""ONNX Runtime CPU latency and FPS benchmark for UAV edge object detection."""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def create_dummy_onnx_model(out_path: str | Path, imgsz: int = 640) -> Path:
    """Create a lightweight dummy ONNX YOLO-shaped model for CPU benchmarking."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import onnx  # type: ignore[import-not-found]
        from onnx import TensorProto, helper

        x_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])
        y_info = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, 8400])
        # Lightweight ReduceMean -> Reshape/Identity placeholder
        node = helper.make_node(
            "ReduceMean",
            inputs=["images"],
            outputs=["reduced"],
            axes=[2, 3],
            keepdims=False,
        )
        # Keep simple Identity if shapes match, or export via torch below
        _ = (x_info, y_info, node)
    except ImportError:
        onnx = None

    try:
        import torch
        import torch.nn as nn

        class _DummyYOLO(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
                self.pool = nn.AdaptiveAvgPool2d((1, 1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.pool(self.conv(x)).flatten(1)

        model = _DummyYOLO().eval()
        dummy_input = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy_input,
            str(path),
            input_names=["images"],
            output_names=["output0"],
            opset_version=17,
        )
        return path
    except Exception as exc:
        logger.debug("PyTorch ONNX export unavailable (%s); trying onnx helper.", exc)

    if onnx is not None:
        from onnx import TensorProto, helper

        x_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])
        y_info = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, imgsz, imgsz])
        node = helper.make_node("Identity", inputs=["images"], outputs=["output0"])
        graph = helper.make_graph([node], "dummy_yolo", [x_info], [y_info])
        model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        onnx.save(model_proto, str(path))
        return path

    raise RuntimeError(
        "Unable to generate dummy ONNX model: install `torch` or `onnx`, or pass --model."
    )


def run_onnx_benchmark(
    model_path: str | Path | None = None,
    *,
    iters: int = 50,
    warmup: int = 5,
    imgsz: int = 640,
    ort_module: Any | None = None,
) -> dict[str, Any]:
    """Run warmup + N timed CPU inferences via onnxruntime and return latency/FPS stats."""
    if iters <= 0:
        raise ValueError(f"iters must be positive, got {iters}")

    if ort_module is None:
        try:
            import onnxruntime as ort_module  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed. Install `onnxruntime` to run CPU benchmarks."
            ) from exc

    tmp_dir_ctx = None
    if model_path is None:
        tmp_dir_ctx = tempfile.TemporaryDirectory()
        resolved_model = create_dummy_onnx_model(Path(tmp_dir_ctx.name) / "dummy_yolo.onnx", imgsz=imgsz)
    else:
        resolved_model = Path(model_path)
        if not resolved_model.is_file():
            raise FileNotFoundError(f"ONNX model not found: {resolved_model}")

    try:
        session = ort_module.InferenceSession(
            str(resolved_model),
            providers=["CPUExecutionProvider"],
        )
        input_meta = session.get_inputs()[0]
        input_name = input_meta.name
        shape = [
            dim if isinstance(dim, int) and dim > 0 else (1 if idx == 0 else (3 if idx == 1 else imgsz))
            for idx, dim in enumerate(input_meta.shape)
        ]
        dummy_input = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)

        for _ in range(max(0, warmup)):
            session.run(None, {input_name: dummy_input})

        latencies_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            session.run(None, {input_name: dummy_input})
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0

    return {
        "model": str(model_path or "dummy_yolo.onnx"),
        "provider": "CPUExecutionProvider",
        "imgsz": imgsz,
        "warmup": warmup,
        "iters": iters,
        "mean_latency_ms": round(mean_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "fps": round(fps, 2),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `python -m disasterai.benchmark.onnx_bench`."""
    parser = argparse.ArgumentParser(
        prog="disasterai.benchmark.onnx_bench",
        description="Stage 6: Benchmark ONNX YOLO inference latency and FPS on CPU.",
    )
    parser.add_argument("--model", default=None, help="Path to ONNX model (uses dummy model if omitted).")
    parser.add_argument("--iters", type=int, default=50, help="Number of timed inference iterations.")
    parser.add_argument("--warmup", type=int, default=5, help="Number of warmup iterations.")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input image size.")
    parser.add_argument("--out-json", default=None, help="Optional path to write JSON metrics.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ONNX CPU benchmark."""
    parser = build_parser()
    args = parser.parse_args(argv)
    metrics = run_onnx_benchmark(
        model_path=args.model,
        iters=args.iters,
        warmup=args.warmup,
        imgsz=args.imgsz,
    )
    print(
        f"ONNX CPU Benchmark ({metrics['iters']} iters @ {metrics['imgsz']}x{metrics['imgsz']}): "
        f"mean={metrics['mean_latency_ms']} ms | p95={metrics['p95_latency_ms']} ms | "
        f"FPS={metrics['fps']}"
    )
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
