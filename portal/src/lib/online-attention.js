const keys = [[-2, 0], [0, 0], [1, 0], [0, 1], [2, 0], [8, 0]];
const values = [[1, 3], [2, -1], [3, 2], [-2, 2], [4, -2], [0, 5]];

export function exampleInput(chunk, steep) {
  return { q: [[steep ? 160 : 1, 0]], k: keys, v: values, chunk };
}

// A dense reference with a single full-row shift. No online merge is used.
function denseRow(query, keys, values) {
  const scores = keys.map(key =>
    query.reduce((dot, x, i) => dot + x * key[i], 0) / Math.sqrt(query.length),
  );
  const max = Math.max(...scores);
  const weights = scores.map(score => Math.exp(score - max));
  const sum = weights.reduce((total, weight) => total + weight, 0);
  return values[0].map((_, axis) =>
    weights.reduce((total, weight, i) => total + (weight / sum) * values[i][axis], 0),
  );
}

export function runAttention(core, native, chunk, steep) {
  const input = exampleInput(chunk, steep);
  const accepted = core.executeLab(native.lab, native.action, input);
  const prefixes = [];
  for (let end = chunk; end < input.k.length; end += chunk) {
    prefixes.push(core.executeLab(native.lab, native.action, {
      ...input, k: input.k.slice(0, end), v: input.v.slice(0, end),
    }));
  }
  prefixes.push(accepted);
  const dense = denseRow(input.q[0], input.k, input.v);
  const error = Math.max(...dense.map((value, i) => Math.abs(value - accepted.value.output[0][i])));
  // Read the two actual prefix maxima to recover the unit change used at the last merge.
  const previous = prefixes.at(-2);
  let lastMerge = null;
  if (previous) {
    const before = previous.value.rows[0].runningMax;
    const after = accepted.value.rows[0].runningMax;
    lastMerge = { before, after, scale: Math.exp(before - after) };
  }
  return { accepted, prefixes, error, lastMerge };
}
