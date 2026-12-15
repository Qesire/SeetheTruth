"""Check terminal Query slicing against one complete synthetic attention layer."""

import argparse
import json

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


@torch.inference_mode()
def check(device):
    shape = (1, 4, 128, 64)
    generator = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
               for _ in range(3))
    video = torch.arange(40, 128, device=device)
    text_and_video = torch.cat((torch.arange(0, 8, device=device), video))
    video_q = q.index_select(-2, video)
    with sdpa_kernel(SDPBackend.MATH):
        reference = scaled_dot_product_attention(q, k, v, dropout_p=0).index_select(-2, video)
        sliced = scaled_dot_product_attention(video_q, k, v, dropout_p=0)
        dropped = scaled_dot_product_attention(
            video_q, k.index_select(-2, text_and_video), v.index_select(-2, text_and_video),
            dropout_p=0,
        )
    query_error = (reference - sliced).abs().max().item()
    dropped_error = (reference - dropped).abs().max().item()
    if not (query_error < 1e-6 and dropped_error > 1e-3):
        raise RuntimeError(f"Unexpected differences: Query slice {query_error}, dropped audio {dropped_error}")
    return {
        "scope": "synthetic float32 scaled dot-product attention, math backend, no dropout",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "shape": shape,
        "seed": 0,
        "rows": {"text": [0, 8], "audio": [8, 40], "video": [40, 128]},
        "video_query_only_max_abs_error": query_error,
        "without_audio_keys_and_values_max_abs_error": dropped_error,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run with --device cpu.")
    print(json.dumps(check(args.device), indent=2, allow_nan=False))
