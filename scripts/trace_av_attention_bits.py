"""Execute one inspectable attention row on a CUDA GPU using handwritten PTX."""

import argparse
import ctypes as C
import json
import math
import os
from pathlib import Path

import torch


# K and V are little-endian binary16 in separate device buffers. This teaching
# kernel uses a single thread so the load predicate and live state are explicit.
PTX = b"""
.version 7.0
.target sm_80
.address_size 64

.visible .entry attention_row(
    .param .u64 keys, .param .u64 vals, .param .u64 out,
    .param .u32 routes, .param .u32 flip
) {
    .reg .pred %audio;
    .reg .b16 %h<6>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<3>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [keys];
    ld.param.u64 %rd1, [vals];
    ld.param.u64 %rd2, [out];
    ld.param.u32 %r0, [routes];
    ld.param.u32 %r1, [flip];
    and.b32 %r2, %r0, 2;
    setp.ne.u32 %audio, %r2, 0;

    ld.global.b16 %h0, [%rd0];
    ld.global.b16 %h2, [%rd0+4];
    cvt.f32.f16 %f0, %h0;
    cvt.f32.f16 %f2, %h2;
    mov.b32 %f1, 0fFF800000;
    @%audio ld.global.b16 %h1, [%rd0+2];
    @%audio cvt.u16.u32 %h5, %r1;
    @%audio xor.b16 %h1, %h1, %h5;
    @%audio cvt.f32.f16 %f1, %h1;
    // q = 1, head dimension = 1, so the FP32 K values are the scores.

    max.f32 %f3, %f0, %f1;
    max.f32 %f3, %f3, %f2;
    sub.f32 %f4, %f0, %f3;
    sub.f32 %f5, %f1, %f3;
    sub.f32 %f6, %f2, %f3;
    mul.f32 %f4, %f4, 0f3FB8AA3B;
    mul.f32 %f5, %f5, 0f3FB8AA3B;
    mul.f32 %f6, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f4;
    ex2.approx.f32 %f5, %f5;
    ex2.approx.f32 %f6, %f6;
    add.f32 %f7, %f4, %f5;
    add.f32 %f7, %f7, %f6;

    ld.global.b16 %h3, [%rd1];
    ld.global.b16 %h4, [%rd1+4];
    cvt.f32.f16 %f8, %h3;
    cvt.f32.f16 %f10, %h4;
    mov.f32 %f9, 0f00000000;
    @%audio ld.global.b16 %h5, [%rd1+2];
    @%audio cvt.f32.f16 %f9, %h5;
    mul.f32 %f11, %f4, %f8;
    fma.rn.f32 %f11, %f5, %f9, %f11;
    fma.rn.f32 %f11, %f6, %f10, %f11;
    div.rn.f32 %f12, %f11, %f7;
    st.global.f32 [%rd2], %f12;
    st.global.f32 [%rd2+4], %f3;
    st.global.f32 [%rd2+8], %f7;
    ret;
}
"""


def driver_function(driver, name, *types):
    function = getattr(driver, name)
    function.argtypes = types
    function.restype = C.c_int

    def checked(*args):
        result = function(*args)
        if result:
            raise RuntimeError(f"{name} failed with CUDA driver error {result}")

    return checked


def reference(routes, flipped):
    scores = [0, (-1 if flipped else 1) if routes & 2 else -math.inf, 0]
    maximum = max(scores)
    weights = [math.exp(score - maximum) for score in scores]
    total = sum(weights)
    return sum(a * b for a, b in zip(weights, [0, 4, 2])) / total, maximum, total


def run():
    device = torch.cuda.current_device()
    keys = torch.tensor([0, 1, 0], device="cuda", dtype=torch.float16)
    values = torch.tensor([0, 4, 2], device="cuda", dtype=torch.float16)
    output = torch.empty(3, device="cuda", dtype=torch.float32)
    driver = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
    pointer, uint = C.c_void_p, C.c_uint
    load = driver_function(driver, "cuModuleLoadData", C.POINTER(pointer), C.c_char_p)
    lookup = driver_function(driver, "cuModuleGetFunction", C.POINTER(pointer), pointer, C.c_char_p)
    unload = driver_function(driver, "cuModuleUnload", pointer)
    launch = driver_function(driver, "cuLaunchKernel", pointer, *([uint] * 7),
                             pointer, C.POINTER(pointer), C.POINTER(pointer))

    module, kernel = pointer(), pointer()
    load(C.byref(module), PTX)
    cases = []
    key_words = keys.view(torch.int16)
    original_keys = [f"0x{word:04x}" for word in key_words.tolist()]
    try:
        lookup(C.byref(kernel), module, b"attention_row")
        stream = torch.cuda.current_stream()
        for label, routes, flip, word in (
            ("all_visible", 0b111, 0, 0x3c00),
            ("audio_sign_flipped_in_register", 0b111, 0x8000, 0x3c00),
            ("audio_sign_flipped_in_memory", 0b111, 0, 0xbc00),
            ("audio_hidden", 0b101, 0, 0x3c00),
            ("hidden_audio_sign_flipped", 0b101, 0x8000, 0x3c00),
        ):
            key_words[1] = C.c_int16(word).value
            parameters = [pointer(keys.data_ptr()), pointer(values.data_ptr()), pointer(output.data_ptr()),
                          uint(routes), uint(flip)]
            args = (pointer * len(parameters))(*(C.addressof(value) for value in parameters))
            launch(kernel, 1, 1, 1, 1, 1, 1, 0, pointer(stream.cuda_stream), args, None)
            result = output.tolist()
            stored_key = key_words[1].item() & 0xffff
            oracle = reference(routes, (word ^ flip) & 0x8000)
            if stored_key != word:
                raise RuntimeError(f"{label} changed the stored Key word")
            if any(not math.isclose(gpu, cpu, rel_tol=2e-6, abs_tol=2e-6) for gpu, cpu in zip(result, oracle)):
                raise RuntimeError(f"{label} disagrees with the independent reference: {result} vs {oracle}")
            cases.append({
                "case": label, "routes": f"{routes:03b}", "audio_key_xor": f"0x{flip:04x}",
                "audio_key_in_memory": f"0x{stored_key:04x}",
                "output_binary32": f"0x{output.view(torch.int32)[0].item() & 0xffffffff:08x}",
                "gpu": dict(zip(("output", "max_score", "normalizer"), result)),
                "reference": dict(zip(("output", "max_score", "normalizer"), oracle)),
            })
    finally:
        unload(module)
    return {
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": torch.cuda.get_device_capability(device),
        "torch": torch.__version__,
        "q": 1,
        "keys_binary16": original_keys,
        "values_binary16": [f"0x{word:04x}" for word in values.view(torch.int16).tolist()],
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save JSON to a new file.")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        parser.error("A CUDA device with compute capability 8.0 or newer is required.")
    report = json.dumps(run(), indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            file.write(report)
    print(report, end="")
