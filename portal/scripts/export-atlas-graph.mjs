// Export the same unfolded operation clock as the atlas. The only edges are
// actual reads. In particular, neighbouring arguments are not made dependent.
import { createWriteStream } from 'node:fs';
import { resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { createGzip } from 'node:zlib';
import { executionTree } from '../src/lib/atlas-execution.js';
import { mathAt, projectMathematics } from '../src/lib/atlas-projection.js';
import { structureURL } from '../src/lib/atlas-math.js';
import { outputPort, readPort } from '../src/lib/atlas-tensors.js';
import { valueLife } from '../src/lib/atlas-values.js';
import { profile } from '../src/lib/atlas-shapes.js';
import { sourceScope } from '../src/lib/atlas-sources.js';

const schema = {
  graph: { model:'string', path:'string', scope:'string', fusedQKV:'boolean', clock:'string' },
  node: {
    order:'int', operation:'string', label:'string', zone:'string', step:'int', layer:'int',
    profile:'string', tau:'double', readers:'int', firstRead:'int', lastRead:'int', atlas:'string',
  },
  edge: { input:'int', port:'string', shape:'string', features:'int' },
};
const key = (type, name) => type[0] + '_' + name;
const xml = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const data = (type, fields) => Object.keys(schema[type]).map(name => fields[name] == null ? '' :
  `<data key="${key(type,name)}">${xml(fields[name])}</data>`).join('');

export function* graphML(model, fused=false) {
  if (!['wan','h3'].includes(model) || fused && model!=='h3') throw Error('Expected wan, h3 or h3 --fused');
  let tree = executionTree(model,0,0,{fused});
  const { clock } = tree, scope = sourceScope(tree), math = projectMathematics(tree);
  let chunk = '<?xml version="1.0" encoding="UTF-8"?>\n<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n';
  for (const [type, fields] of Object.entries(schema)) {
    for (const [name, style] of Object.entries(fields)) {
      chunk += `<key id="${key(type,name)}" for="${type}" attr.name="${name}" attr.type="${style}"/>\n`;
    }
  }
  chunk += `<graph id="${model}" edgedefault="directed">\n` + data('graph',{
    model, path:scope.name, scope:scope.description, fusedQKV:fused,
    clock:'One-based operation order. Equal tau = simultaneous outputs or given inputs. Logical reads only, no measured durations.',
  }) + '\n';
  // Keep only the selected step and layer resident. Resolve the original
  // local socket AND the expanded producer before accepting a folded read.
  let edges=0;
  for (let i=0; i<clock.total; i++) {
    const p=clock.at(i), {step,layer,id,zone}=p;
    if (tree.step!==step || tree.layer!==layer) tree=executionTree(model,step,layer,{fused});
    const n=tree.records.get(id), life=valueLife(tree,p), order=i+1;
    if (n.first!==i || n.reads.length!==life.inputs.length) throw Error('Unresolved inputs at '+order);
    const url=structureURL('#atlas',model,mathAt(math,n).family,step,layer,id)+'&level=source'+(fused?'&qkv=fused':'');
    const attrs={
      order, operation:id, label:n.label, zone, profile:profile(n),
      step:zone==='request'||zone==='decode'?null:step+1, layer:zone==='block'?layer+1:null,
      tau:clock.tickAt(i)+1+n.offset, readers:life.count, atlas:url,
      firstRead:life.first && life.first.index+1, lastRead:life.last && life.last.index+1,
    };
    chunk+=`<node id="v${order}">${data('node',attrs)}</node>\n`;
    for (const [j,a] of life.inputs.entries()) {
      const local=n.reads[j], origin=tree.records.get(local);
      if (a.index<origin.first || a.index>origin.last || a.index>=i) throw Error('Unresolved producer at '+order);
      const port=readPort(tree,local,id);
      if (outputPort(tree,a.id,id).key!==port.key) throw Error('Changed tensor at '+order+' input '+(j+1));
      const info={input:j+1,port:port.key,shape:port.label,features:port.width};
      chunk+=`<edge id="e${++edges}" source="v${a.index+1}" target="v${order}">${data('edge',info)}</edge>\n`;
    }
    if (i%128===127) { yield chunk; chunk=''; }
  }
  yield chunk+'</graph>\n</graphml>\n';
}

if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const [model,target,option,...other]=process.argv.slice(2);
  if (!['wan','h3'].includes(model) || !target?.match(/\.graphml(\.gz)?$/) || other.length ||
      option!=null && !(model==='h3' && option==='--fused')) {
    throw Error('Usage: node portal/scripts/export-atlas-graph.mjs wan|h3 <path.graphml[.gz]> [--fused]');
  }
  const compression=target.endsWith('.gz')?[createGzip()]:[];
  await pipeline(graphML(model,option==='--fused'),...compression,createWriteStream(target,{flags:'wx'}));
  console.log(resolve(target));
}
