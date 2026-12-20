"""Capture complete events for the atlas's *local* projection ruler.

No checkpoints or user assets. Random full-width weights, B=1, 16 rows,
float32. Records one intact repetition, never a sum of per-op medians.
Run with PyTorch and Node installed. No CUDA dependency for --device cpu.
"""
import argparse
import json
import platform
from pathlib import Path
import subprocess
from time import perf_counter_ns

import torch
from torch.nn import functional as F


def template(model, variant):
    script = Path(__file__).with_name('atlas-time-template.mjs')
    raw = subprocess.check_output(['node', str(script), model, variant, '1', '1', 'q', '--example'])
    return json.loads(raw)


def hardware(device):
    if device == 'cuda':
        return torch.cuda.get_device_name()
    if platform.system() == 'Windows':
        import winreg
        try:
            key = r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as processor:
                return winreg.QueryValueEx(processor, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


class Timer:
    def __init__(self, events, device):
        self.cuda = device == 'cuda'
        self.events = events
        self.pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in events] if self.cuda else []
        self.reset()

    def reset(self):
        self.i = 0
        self.stamps = []

    def __call__(self, op, fn):
        name = self.events[self.i]['name']
        if '='+op+'@' not in name:
            raise ValueError(f'Call {op} does not match {name}')
        if self.cuda:
            start, end = self.pairs[self.i]
            start.record()
            value = fn()
            end.record()
        else:
            a = perf_counter_ns()
            value = fn()
            self.stamps.append((a, perf_counter_ns()))
        self.i += 1
        return value

    def finish(self):
        assert self.i == len(self.events)
        if self.cuda:
            # The only wait is at the end of a run. Event distance includes
            # idle time on this stream, not pure kernel time.
            self.pairs[-1][1].synchronize()
            first = self.pairs[0][0]
            return [(round(first.elapsed_time(a)*1000, 3), round(first.elapsed_time(b)*1000, 3))
                    for a, b in self.pairs]
        origin = self.stamps[0][0]
        return [((a-origin)/1000, (b-origin)/1000) for a, b in self.stamps]


def h3_rotation(op, x, angles, call):
    # hm L65–74. Both entries of chunk(2) are returned by a single call.
    cos, sin = angles
    head = call(op, lambda: x[..., :cos.shape[-1]])
    tail = call(op, lambda: x[..., cos.shape[-1]:])
    c = call(op, lambda: cos.to(x.dtype)[None, :, None, :])
    s = call(op, lambda: sin.to(x.dtype)[None, :, None, :])
    a, b = call(op, lambda: head.chunk(2, dim=-1))
    rotated = call(op, lambda: torch.cat((-b, a), dim=-1))
    left = call(op, lambda: head*c)
    right = call(op, lambda: rotated*s)
    result = call(op, lambda: left+right)
    joined = call(op, lambda: torch.cat((result, tail), dim=-1))
    return call(op, joined.contiguous)


def wan_rotation(op, x, angles, call):
    # wm L43–66. One sample with twelve valid rows and four pad rows.
    freqs, grid = angles
    heads = x.size(2)
    parts = call(op, lambda: freqs.split([22, 21, 21], dim=1))
    sizes = call(op, grid.tolist)
    output = []
    for i, (f, h, w) in enumerate(sizes):
        count = call(op, lambda: f*h*w)
        valid = call(op, lambda: x[i, :count])
        doubles = call(op, lambda: valid.to(torch.float64))
        pairs = call(op, lambda: doubles.reshape(count, heads, -1, 2))
        complex_x = call(op, lambda: torch.view_as_complex(pairs))
        expanded = []
        for axis, length in enumerate((f, h, w)):
            one = call(op, lambda: parts[axis][:length])
            shape = [1, 1, 1, -1]
            shape[axis] = length
            mapped = call(op, lambda: one.view(*shape))
            expanded.append(call(op, lambda: mapped.expand(f, h, w, -1)))
        phase = call(op, lambda: torch.cat(expanded, dim=-1))
        phase_rows = call(op, lambda: phase.reshape(count, 1, -1))
        product = call(op, lambda: complex_x*phase_rows)
        real = call(op, lambda: torch.view_as_real(product))
        flat = call(op, lambda: real.flatten(2))
        pad = call(op, lambda: x[i, count:])
        joined = call(op, lambda: torch.cat([flat, pad]))
        call(op, lambda: output.append(joined))
    stacked = call(op, lambda: torch.stack(output))
    return call(op, stacked.float)


def wan_norm(op, x, gain, call):
    value = call(op, x.float)
    mean = call(op, lambda: value.pow(2).mean(dim=-1, keepdim=True))
    scale = call(op, lambda: torch.rsqrt(mean+1e-6))
    normalized = call(op, lambda: value*scale)
    original = call(op, lambda: normalized.type_as(x))
    return call(op, lambda: original*gain)


def evaluate(model, variant, x, weights, bias, gain, angles, call):
    if model == 'h3':
        # hm L176–194. No per-slice timer for one multi-output chunk.
        if variant == 'fused':
            whole = call('q', lambda: F.linear(x, weights))
            projected = call('q', lambda: whole.chunk(3, dim=-1))
        else:
            projected = [call(op, lambda: F.linear(x, weights[i])) for i, op in enumerate('qkv')]
        q, k, v = [call(op+'heads', lambda: value.unflatten(-1, (-1, 128)))
                   for op, value in zip('qkv', projected)]
        q = call('qnorm', lambda: F.rms_norm(q, (128,), gain[0], 1e-5))
        k = call('knorm', lambda: F.rms_norm(k, (128,), gain[1], 1e-5))
        rotate = h3_rotation
    else:
        # wm L138–147. Each projection is immediately consumed.
        result = []
        for i, op in enumerate('qkv'):
            value = call(op, lambda: F.linear(x, weights[i], bias[i]))
            if op != 'v':
                value = wan_norm(op+'norm', value, gain[i], call)
            result.append(call(op+'heads', lambda: value.view(1, 16, 40, 128)))
        q, k, v = result
        rotate = wan_rotation
    return rotate('qrope', q, angles, call), rotate('krope', k, angles, call), v


def verify(outputs, model, x, weights, bias, gain, angles):
    # Independent check of all coordinates, including untouched tails.
    for i, actual in enumerate(outputs):
        value = x @ weights[i].T
        if model == 'wan':
            value += bias[i]
            if i < 2:
                value = F.rms_norm(value, (5120,), gain[i], 1e-6)
        expected = value.reshape(1, 16, -1, 128)
        if i < 2 and model == 'h3':
            normalized = expected*torch.rsqrt(expected.square().mean(-1, keepdim=True)+1e-5)*gain[i]
            a, b = normalized[..., :48], normalized[..., 48:96]
            c, s = [angle[:,:48].reshape(1,16,1,48) for angle in angles]
            expected = torch.cat([a*c-b*s, b*c+a*s, normalized[..., 96:]], dim=-1)
        if i < 2 and model == 'wan':
            freq = angles[0]
            phase = torch.stack([torch.cat([freq[t,:22],freq[y,22:43],freq[z,43:]])
                                 for t in range(2) for y in range(2) for z in range(3)])[:,None,:]
            a, b = expected[0,:12,:,::2].double(), expected[0,:12,:,1::2].double()
            rotated = torch.stack([a*phase.real-b*phase.imag,b*phase.real+a*phase.imag],dim=-1)
            expected[0,:12] = rotated.flatten(2).float()
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)


@torch.inference_mode()
def capture(model, variant, device):
    data = template(model, variant)
    torch.manual_seed(6627)
    wide, inner = (5376, 7168) if model == 'h3' else (5120, 5120)
    x = torch.randn(1, 16, wide, device=device)
    w = torch.randn(3, inner, wide, device=device).mul_(wide**-.5)
    bias = torch.randn(3, wide, device=device) if model == 'wan' else None
    gain = torch.ones(2, wide if model == 'wan' else 128, device=device)
    if model == 'wan':
        phase = torch.randn(16, 64, device=device, dtype=torch.float64)
        angles = torch.polar(torch.ones_like(phase), phase), torch.tensor([[2,2,3]], device=device)
    else:
        phase = torch.randn(16, 48, device=device).repeat(1,2)
        angles = phase.cos(), phase.sin()
    weights = w.flatten(0,1) if variant == 'fused' else tuple(w.unbind())
    timer = Timer(data['traceEvents'], device)
    runs = []
    for i in range(8):
        timer.reset()
        out = evaluate(model, variant, x, weights, bias, gain, angles, timer)
        intervals = timer.finish()
        if i >= 3:
            runs.append(intervals)
    verify(out, model, weights=w, x=x, bias=bias, gain=gain, angles=angles)
    winner = sorted(runs, key=lambda r:r[-1][1])[2]
    for e, (a, b) in zip(data['traceEvents'], winner):
        e['ts'], e['dur'] = a, round(b-a,3)
    data['atlas'].update(clock='cuda' if device=='cuda' else 'host', device=hardware(device), torch=str(torch.__version__),
                         dtype='float32', rows=16, valid=12 if model=='wan' else 16, seed=6627,
                         warmup=3, repetitions=5, elapsedUs=[r[-1][1] for r in runs],
                         chosen=runs.index(winner)+1)
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=['cpu','cuda','both'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    devices = ['cpu','cuda'] if args.device=='both' else [args.device]
    samples = []
    for backend in devices:
        for m, var in [('h3','normal'), ('h3','fused'), ('wan','normal')]:
            record = capture(m,var,backend)
            samples.append(record)
            print(backend,m,var,len(record['traceEvents']),record['atlas']['elapsedUs'],flush=True)
    args.output.write_text(json.dumps(samples,indent=2)+'\n',encoding='utf-8')
