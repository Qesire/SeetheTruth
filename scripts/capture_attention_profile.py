"""Capture PyTorch CUDA SDPA profiles against an explicit float64 reference."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from telemetry_capture import TelemetrySession


SHAPE = (1, 4, 512, 64)  # batch, heads, sequence, head dimension
SEED = 0
MAX_ABS_ERROR = 0.001
FUSED_BACKENDS = {
    "flash": (SDPBackend.FLASH_ATTENTION, "aten::_scaled_dot_product_flash_attention"),
    "cudnn": (SDPBackend.CUDNN_ATTENTION, "aten::_scaled_dot_product_cudnn_attention"),
}


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        # TelemetrySession discovers CUDA from module parameters. This marker
        # only identifies the device and takes no part in the computation.
        self.device_marker = nn.Parameter(torch.empty(0, device="cuda"), requires_grad=False)

    def forward(self, query, key, value):
        return scaled_dot_product_attention(query, key, value, dropout_p=0.0)


def capture(module, inputs, reference, backend, dispatch, settings):
    with sdpa_kernel(backend):
        for _ in range(3):
            module(*inputs)
        torch.cuda.synchronize()
        with TelemetrySession(module) as profile:
            output = module(*inputs)
            torch.cuda.synchronize()

    difference = (output.cpu().double() - reference).abs().max().item()
    if not math.isfinite(difference) or difference > MAX_ABS_ERROR:
        raise RuntimeError(f"{backend.name} exceeded the reference tolerance: {difference}")

    record = profile.report()
    if not any(row["name"] == dispatch for row in record["operators"]):
        raise RuntimeError(f"Profiler did not record the expected dispatch {dispatch}")
    if not any((row["self_device_ms"] or 0) > 0 for row in record["operators"]):
        raise RuntimeError(f"Profiler did not capture device timings for {backend.name}")
    record["name"] = f"PyTorch SDPA / {backend.name}"
    record["meta"]["attention_experiment"] = {
        **settings,
        "backend": backend.name,
        "dispatch": dispatch,
        "max_abs_error": difference,
    }
    return record


def write_json(path, content):
    raw = (json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as file:
        file.write(raw)
    return hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def run(directory, fused):
    if directory.exists():
        raise FileExistsError(f"Choose a new output directory: {directory}")
    if fused == "flash" and not torch.backends.cuda.is_flash_attention_available():
        raise RuntimeError("This PyTorch build has no FlashAttention. Choose a compatible build or select --fused cudnn.")
    generator = torch.Generator().manual_seed(SEED)
    prepared = [torch.randn(SHAPE, generator=generator).half() for _ in range(3)]
    query, key, value = (tensor.double() for tensor in prepared)
    reference = ((query @ key.mT) / math.sqrt(SHAPE[-1])).softmax(dim=-1) @ value
    inputs = tuple(tensor.cuda() for tensor in prepared)
    module = Attention().eval()
    settings = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(),
        "shape_axes": ["batch", "heads", "sequence", "head_dimension"],
        "qkv_shape": list(SHAPE),
        "seed": SEED,
        "dtype": "float16",
        "mask": "none",
        "dropout": 0.0,
        "reference": "CPU float64 explicit score, softmax, and value product using the same float16 inputs",
        "max_abs_error_limit": MAX_ABS_ERROR,
    }
    configurations = (
        (fused, *FUSED_BACKENDS[fused]),
        ("math", SDPBackend.MATH, "aten::_scaled_dot_product_attention_math"),
    )
    records = [(key, capture(module, inputs, reference, backend, dispatch, settings))
               for key, backend, dispatch in configurations]
    directory.mkdir(parents=True)
    comparison = {"configuration": settings, "captures": []}
    for key, record in records:
        path = directory / f"sdpa-{key}-profile.json"
        identity = record["meta"]["attention_experiment"]
        comparison["captures"].append({
            "file": path.name,
            "sha256": write_json(path, record),
            "backend": identity["backend"],
            "dispatch": identity["dispatch"],
            "max_abs_error": identity["max_abs_error"],
        })
    write_json(directory / "sdpa-comparison.json", comparison)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fused", choices=FUSED_BACKENDS, default="flash")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA and a PyTorch build with CUDA support are required.")
    run(args.out_dir, args.fused)
