// Resolve the endpoints of repeated reads without allocating all operations
// on the main thread. A jump is a compressed *range*, never a new tensor.
const plans = new WeakMap();

function plan(tree) {
  if (plans.has(tree)) return plans.get(tree);
  const incoming = new Map(), outgoing = new Map();
  function add(from, to, mode = 'local') {
    const edge = { from, to, mode };
    if (!incoming.has(to)) incoming.set(to, []);
    if (!outgoing.has(from)) outgoing.set(from, []);
    incoming.get(to).push(edge);
    outgoing.get(from).push(edge);
  }
  for (const n of tree.leaves) {
    if (n.jump) continue;
    for (const a of n.reads) {
      if (n.id === 'residual') {
        add('patch', n.id, 'startLayer');
        add('afterFFN', n.id, 'nextLayer');
      } else if (n.id === 'final') add('afterFFN', n.id, 'endLayer');
      else if (['decode0','unpack','mono'].includes(n.id)) add(n.id === 'mono' ? 'nextA' : 'nextV', n.id, 'endCall');
      else if (a === 'noise' || tree.records.get(a).jump?.unit === 'step') {
        // A target is read twice in the next call, once at the input
        // projection and again as the old x in the sampler. Keep ports typed.
        add('noise', n.id, 'startCall');
        add(['audio','nextA'].includes(n.id) ? 'nextA' : 'nextV', n.id, 'nextCall');
      } else {
        if (tree.records.get(a).jump) throw Error('Unresolved read '+a+' → '+n.id);
        add(a,n.id);
      }
    }
  }
  const graph = { incoming, outgoing };
  plans.set(tree, graph);
  return graph;
}

export function inputPoints(tree, point) {
  const { clock } = tree;
  const inputs = [];
  for (const { from, mode } of plan(tree).incoming.get(point.id) || []) {
    let { step, layer } = point;
    if (mode === 'startCall' && step || mode === 'startLayer' && layer) continue;
    if (mode === 'nextCall') step--;
    if (mode === 'nextLayer') layer--;
    if (step < 0 || layer < 0) continue;
    if (mode === 'endLayer') layer = tree.spec.layers - 1;
    inputs.push(clock.at(clock.indexOf(from,step,layer)));
  }
  return inputs;
}

// Group identical sites across calls and layers. The interval describes
// logical accessibility up to the final read, not physical memory use.
export function valueLife(tree, point) {
  const { clock, spec, records } = tree;
  const { id, step, layer } = point;
  const birth = clock.at(clock.indexOf(id,step,layer));
  if (!birth) throw Error('A folded range is not one value: ' + id);
  const groups = [];
  for (const { to, mode } of plan(tree).outgoing.get(id) || []) {
    const zone = records.get(to).zone;
    let k0 = birth.step, k1 = k0, l0 = birth.layer, l1 = l0;
    if (birth.zone === 'request' && zone !== 'request' && mode !== 'startCall') k1 = spec.calls - 1;
    if (zone === 'block' && birth.zone !== 'block' && mode !== 'startLayer') l1 = spec.layers - 1;
    if (mode === 'nextLayer') {
      if (birth.layer + 1 === spec.layers) continue;
      l0 = l1 = birth.layer + 1;
    }
    if (mode === 'endLayer' && birth.layer + 1 !== spec.layers) continue;
    if (mode === 'nextCall') {
      if (birth.step + 1 === spec.calls) continue;
      k0 = k1 = birth.step + 1;
    }
    if (mode === 'endCall' && birth.step + 1 !== spec.calls) continue;
    const first = clock.at(clock.indexOf(to,k0,l0));
    const last = clock.at(clock.indexOf(to,k1,l1));
    const count = (k1-k0+1) * (l1-l0+1);
    if (!first || !last || first.index <= birth.index) throw Error('Invalid live range ' + id + '/' + to);
    groups.push({ id:to, first, last, count });
  }
  groups.sort((a,b) => a.first.index-b.first.index);
  const first = groups[0]?.first;
  const last = groups.reduce((p,g) => p && p.index > g.last.index ? p : g.last, null);
  return { birth, groups, first, last, count:groups.reduce((n,g)=>n+g.count,0), inputs:inputPoints(tree,birth) };
}
