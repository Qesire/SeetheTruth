// Mouse wheels report pixels, lines or pages; trackpads emit many fractional
// deltas. Integrate distance instead of counting events. A single page tick
// must not jump over the internal preview of a module.
export function wheelTravel(event) {
  const unit = event.deltaMode === 1 ? 32 : event.deltaMode === 2 ? 120 : 1;
  return Math.max(-120, Math.min(120, event.deltaY * unit));
}

export const WHEEL_GAIN = .0008;
export const BLOOM_MS = 1960;
