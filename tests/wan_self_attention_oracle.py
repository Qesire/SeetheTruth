"""PyTorch CPU check of the Wan self-attention teaching graph and A14B frequency tables.

Wan-Video/Wan2.2@1ea34ff, wan/modules/model.py lines 27–85, 126–155,
237–245, 399–405. Compare real arithmetic in float64 on synthetic inputs.
"""
import json
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F


def run():
    root = Path(__file__).resolve().parents[1]
    raw = subprocess.check_output(["node", "-e", """
      const core = require('./learning_experience_core.js');
      const nd = require('./nd_tensor.js');
      const rec = core.openPreset('nd_wan_adaln_self_gated', {numeric:true});
      const bands = Array.from({length:64}, (_, i) => nd.wanVideoRoPE3DFrequency(128, i).frequency);
      console.log(JSON.stringify({bands, trace:Object.fromEntries(
        rec.session.trace.steps.map(s=>[s.id,s.values]))}));
    """], cwd=root)
    fixture = json.loads(raw)
    t = {k: torch.tensor(v, dtype=torch.float64) for k, v in fixture["trace"].items()}
    errors = {}

    def check(name, x, ref=None):
        goal = t[name] if ref is None else ref
        torch.testing.assert_close(x, goal, rtol=2e-12, atol=2e-12)
        errors[name] = (x - goal).abs().max().item()

    def omega(width):
        return 1 / 10000 ** (torch.arange(0, width, 2, dtype=torch.float64) / width)

    bands = torch.cat([omega(44), omega(42), omega(42)])
    check("A14B", bands, torch.tensor(fixture["bands"], dtype=torch.float64))
    # A single global schedule fails at the very first height and width pairs.
    assert (bands[[22, 43]] - omega(128)[[22, 43]]).abs().min().item() > 0.9
    coords = torch.cartesian_prod(*[torch.arange(2, dtype=torch.float64)] * 3)
    angles = torch.cat([torch.outer(axis, omega(2)) for axis in coords.T], dim=-1)
    phase = torch.polar(torch.ones_like(angles), angles)

    def rotate(x):
        z = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
        return torch.view_as_real(z * phase).flatten(-2)

    x = t["attention_input"]
    shift, scale, gate = [t[f"e{j}"] + t[f"mod{j}"] for j in range(3)]
    u = F.layer_norm(x, (6,), eps=1e-6) * (1 + scale) + shift
    check("conditioned", u)
    projected = {}
    for l in "qkv":
        z = u @ t["w_" + l] + t["b_" + l]
        check(l + "_bias", z)
        if l != "v":
            z = F.rms_norm(z, (6,), t["gamma_" + l].flatten(), eps=1e-6)
            check(l + "_norm", z)
            z = rotate(z)
            check(l + "_rope", z)
        projected[l] = z
    q, k, v = [projected[l] for l in "qkv"]
    scores = q @ k.transpose(-1, -2) / (6 ** 0.5)
    check("scaled", scores)
    check("prob", scores.softmax(-1))
    context = F.scaled_dot_product_attention(q, k, v)
    check("context", context)
    out = context @ t["w_o"] + t["b_o"]
    check("out", out)
    check("after_self", x + gate * out)
    print(json.dumps({"torch": torch.__version__, "cpu_float64_max_abs": max(errors.values()),
                      "per_stage": errors}, indent=2))


if __name__ == "__main__":
    run()
