// Per video row, after gathering the gates. Terms denote retained paths,
// not nonzero weights. Attention includes its own projection in Wan and H3.
export const models = ['Wan 2.2', 'MiniMax H3', '混元单流'];
export function paths(action) {
  if (!['keep', 'activation', 'gate'].includes(action)) throw new RangeError('unknown intervention');
  const gate = action !== 'gate', hidden = action !== 'activation';
  return [
    [true, true, gate && hidden, gate],
    [true, true, gate && hidden, null],
    [true, gate, gate && hidden, gate],
  ];
}

const base = [-.8, .42, -.16, 1.04, .6, -.48, .23, -.85];
const gate = [.18, .87, .39, .22, .95, .73, .19, .91];
const mean = xs => xs.reduce((sum, x) => sum + x, 0) / xs.length;
export function normalize(xs, center, eps = 1e-6) {
  const mu = center ? mean(xs) : 0;
  const shifted = xs.map(x => x - mu);
  const scale = Math.sqrt(mean(shifted.map(x => x * x)) + eps);
  return shifted.map(x => x / scale);
}

export function profiles(mode, delta) {
  if (!['after', 'before', 'split'].includes(mode) || !Number.isFinite(delta)) throw new RangeError('invalid edit');
  const next = base.map((v, i) => v + delta * (mode === 'before' ? gate[i] : mode === 'split' && i % 2 ? -1 : 1));
  return [x => x, x => normalize(x, true), x => normalize(x, false)].map(fn => {
    const left = fn(base), right = fn(next);
    const changed = left.some((v, i) => Math.abs(v - right[i]) > 1e-10);
    return {left, right, changed};
  });
}
