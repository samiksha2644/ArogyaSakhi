"""
ONNX Edge Export
================
Export the multimodal model to FP32 and INT8 (dynamic quantisation)
ONNX, then benchmark single-patient CPU inference latency.
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# ONNX-compatible forward wrapper (removes keyword-only ``mask_image``)
# ---------------------------------------------------------------------------
class ONNXWrapper(nn.Module):
    """Thin wrapper so ``torch.onnx.export`` traces only positional args."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        return self.model(images, tabular, mask_image=False)


# ---------------------------------------------------------------------------
# Export / quantise / benchmark
# ---------------------------------------------------------------------------
def export_fp32_onnx(
    model: nn.Module,
    tabular_dim: int,
    output_path: str,
    img_size: int = 224,
    opset: int = 14,
) -> None:
    """Export the model to FP32 ONNX."""
    wrapper = ONNXWrapper(model).cpu().eval()
    dummy_img = torch.randn(1, 3, img_size, img_size)
    dummy_tab = torch.randn(1, tabular_dim)

    torch.onnx.export(
        wrapper,
        (dummy_img, dummy_tab),
        output_path,
        input_names=["image", "tabular"],
        output_names=["prediction"],
        dynamic_axes={
            "image": {0: "batch"},
            "tabular": {0: "batch"},
            "prediction": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )


def quantize_int8(input_path: str, output_path: str) -> None:
    """Apply dynamic INT8 quantisation via ONNX Runtime."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(input_path, output_path, weight_type=QuantType.QInt8)


def benchmark_latency(
    onnx_path: str,
    tabular_dim: int,
    n_warmup: int = 10,
    n_runs: int = 50,
    img_size: int = 224,
) -> float:
    """Return average single-patient CPU inference latency in **ms**."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    feeds = {
        "image": np.random.randn(1, 3, img_size, img_size).astype(np.float32),
        "tabular": np.random.randn(1, tabular_dim).astype(np.float32),
    }

    for _ in range(n_warmup):
        sess.run(None, feeds)

    t0 = time.perf_counter()
    for _ in range(n_runs):
        sess.run(None, feeds)
    return (time.perf_counter() - t0) / n_runs * 1000.0


def _size_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 ** 2)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def export_and_benchmark(
    model: nn.Module,
    tabular_dim: int,
    device: torch.device,
    output_dir: str,
) -> None:
    """Full ONNX pipeline: FP32 export → INT8 quantisation → benchmark."""
    onnx_dir = os.path.join(output_dir, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)

    fp32_path = os.path.join(onnx_dir, "multimodal_fp32.onnx")
    int8_path = os.path.join(onnx_dir, "multimodal_int8.onnx")

    model_cpu = model.cpu().eval()

    export_fp32_onnx(model_cpu, tabular_dim, fp32_path)
    fp32_ms = benchmark_latency(fp32_path, tabular_dim)
    print(f"  FP32  → {_size_mb(fp32_path):.2f} MB, latency {fp32_ms:.1f} ms")

    quantize_int8(fp32_path, int8_path)
    int8_ms = benchmark_latency(int8_path, tabular_dim)
    print(f"  INT8  → {_size_mb(int8_path):.2f} MB, latency {int8_ms:.1f} ms")

    print(f"  ✓ ONNX models → {onnx_dir}")


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    from models import MultimodalPCOSNet

    parser = argparse.ArgumentParser(description="ONNX export (standalone)")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/multimodal_fold0.pt")
    parser.add_argument("--tabular-dim", type=int, default=44)
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    dev = torch.device("cpu")
    mdl = MultimodalPCOSNet(tabular_input_dim=args.tabular_dim, pretrained=False)
    if os.path.exists(args.checkpoint):
        mdl.load_state_dict(torch.load(args.checkpoint, map_location=dev))
    export_and_benchmark(mdl, args.tabular_dim, dev, args.output_dir)

