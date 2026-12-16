// The same M/L/C commands drive SVG rendering and collision tests. Approximate
// arc length with short chords, then sample at uniform distances so a long
// trunk and its short bends contribute in proportion to their lengths.
export function samplePath(commands) {
  const [, x, y] = commands[0];
  const points = [{ x, y, distance: 0 }];
  let length = 0;
  function append(x, y) {
    const prev = points.at(-1);
    const delta = Math.hypot(x - prev.x, y - prev.y);
    if (!delta) return;
    length += delta;
    points.push({ x, y, distance: length });
  }
  for (const [op, bx, by, cx, cy, dx, dy] of commands.slice(1)) {
    if (op === 'L') {
      append(bx, by);
      continue;
    }
    if (op !== 'C') throw new Error(`Unsupported atlas path command: ${op}`);
    const a = points.at(-1);
    for (let step = 1; step <= 24; step++) {
      const t = step / 24;
      const s = 1 - t;
      const b = 3 * s * s * t;
      const c = 3 * s * t * t;
      append(s ** 3 * a.x + b * bx + c * cx + t ** 3 * dx,
        s ** 3 * a.y + b * by + c * cy + t ** 3 * dy);
    }
  }
  if (!length) return [{ x, y }];
  const count = Math.max(12, Math.ceil(length / 12));
  let i = 1;
  return Array.from({ length: count + 1 }, (_, index) => {
    const d = length * (index / count);
    while (points[i].distance < d) i++;
    const a = points[i - 1];
    const b = points[i];
    const t = (d - a.distance) / (b.distance - a.distance);
    return { x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y) };
  });
}
