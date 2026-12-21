// The microscope refines a single operator or an indivisible call site.
// A virtual input is a pointer to a real producer, not an extra copy.
// Only the selected site is materialized, never a request-sized micrograph.
import { sourceMark } from './atlas-sources.js';
import { outputPort, readPort, rows as rowPort, heads } from './atlas-tensors.js';
import { inputPoints, valueLife } from './atlas-values.js';
import { lane } from './atlas-shapes.js';
import { modelInstructions } from './atlas-instruction-model.js';
import { stackInstructions } from './atlas-instruction-stack.js';

export const actionKinds={
  read:'读取', write:'写入', move:'搬运', view:'换轴与视图', cast:'类型或设备', compute:'计算',
  split:'拆分', join:'合流', state:'保存', call:'后端调用', index:'索引', guard:'条件检查',
};
const siteGroups=[
  ['qkv','查询、键和值','q qnorm qheads k knorm kheads v vheads qrope krope'],
  ['crossQkv','跨模态投影','crossq crossk crossv'],
  ['attend','自注意力调用','qPacked kPacked vPacked scores scaled prob context'],
  ['crossAttend','交叉注意力调用','crossscores crossscaled crossprob crosscontext'],
  ['ff','前馈映射','up glu silu act down'],
  ['time','时间路径','time mod'],
  ['head','输出头','final scale vhead ahead vout aout'],
];

export function siteOf(tree,id) {
  const n=tree.records.get(id);
  if (!n || n.group || n.jump) return null;
  const call=tree.model==='wan'?['clock','freqs','concat']:['clock','poswave','video','audio','embed'];
  if (call.includes(id)) return {key:'call',label:'本轮调度与前向入口',ids:call};
  const patches=['patchConv','position','patchRows','validLength','patch'];
  if (tree.model==='wan' && patches.includes(id))
    return {key:'patch',label:'卷积、坐标与补齐',ids:patches};
  for (const [key,label,list] of siteGroups) {
    const ids=list.split(' ');
    if (ids.includes(id)) return { key,label:tree.model==='h3'&&key==='attend'?'联合注意力调用':label,
      ids:ids.filter(k=>tree.records.has(k)).sort((a,b)=>tree.records.get(a).first-tree.records.get(b).first) };
  }
  return {key:id,label:n.label,ids:[id]};
}

export function instructions(tree,id,variant) {
  const site=siteOf(tree,id);
  if (!site) throw Error('请先展开折叠区间 '+id);
  const wan=tree.model==='wan';
  const unit=tree.records.get(id).unit;
  if (variant==null && tree.fused && site.key==='qkv') variant='fused';
  const cached=wan && ['vae','decode'].includes(unit?.stack) &&
    (['residual','conv'].includes(unit.row.kind) && !['vae18','decode1'].includes(id) ||
      ['vae6','vae9','decode9','decode13'].includes(id));
  const options=cached?(['decode9','decode13'].includes(id)?['normal','next','later']:['normal','later']):unit?.stack==='vision'?['normal','fa2']:
    !wan && ['qkv','refine0','refine1'].includes(site.key) ? ['normal','fused'] :
    wan && ['attend','crossAttend'].includes(site.key) ? ['normal','fa2'] : ['normal'];
  if (variant==='next' && cached && !options.includes('next')) variant='later';
  if (!options.includes(variant)) variant='normal';
  const nodes=new Map(), rows=[], links=[], origins=new Map(), finished=new Map(), entries=new Map(), branches=new Map();
  let owner=site.ids[0], last, inputs, tick=0;
  const instant=(id,label,value,kind,src,deps,detail,opts)=>{
    if (nodes.has(id)||!actionKinds[kind]) throw Error('微观步骤无效 '+id+' / '+kind);
    const ref=src ? sourceMark(src) : null;
    const n={id,label,value,kind,ref,detail,op:owner,inputs:[...new Set(deps)],outputs:[],
      tick, rank:rows.length, lane:opts.lane ?? lane(owner) ?? 0, note:opts.note, param:opts.param,
      conditional:opts.conditional, history:opts.history};
    if (typeof value==='object') {
      n.spec=value;
      n.value=value.label;
    } else if (opts.width) n.spec={kind:opts.layout||'rows',width:opts.width,label:value};
    if (opts.parallel) {
      n.rank--;
      n.tick--;
    }
    for (const from of n.inputs) {
      const source=nodes.get(from);
      if (!source || source.rank>=n.rank) throw Error('微观步骤依赖无效 '+owner+' / '+from+' → '+id);
      source.outputs.push(id);
      links.push({from,to:id});
    }
    if (!n.spec && n.kind==='cast' && n.inputs.length===1) {
      const source=nodes.get(n.inputs[0]).spec;
      if (source?.width) n.spec={...source,label:n.value};
    }
    nodes.set(id,n);
    if (opts.parallel) rows.at(-1).push(n);
    else { rows.push([n]); tick++; }
    return id;
  };
  function entry(from,to) {
    if (finished.has(from)) return finished.get(from);
    if (site.ids.includes(from)) throw Error('尚未生成的微观输入 '+from+' → '+to);
    const spec=readPort(tree,from,to);
    const name=from+'@'+spec.key;
    if (!entries.has(name)) {
      const n=tree.records.get(from);
      const p=tree.clock.at(tree.records.get(to).first);
      const sources=inputPoints(tree,p);
      const point=n.jump ? sources.find(x=>x.index>=n.first && x.index<=n.last && (n.jump.unit==='layer'||x.id===('next'+(['nextA','audio','mono'].includes(to)?'A':'V'))))
        : tree.clock.at(n.first);
      const t=point?tree.records.get(point.id):n;
      const id=instant('input'+entries.size,t.label,spec.label,'read',null,[],
        '来自 '+n.label+'。边界标记前一步交付的值，进入此处时无需额外复制。',{});
      entries.set(name,id);
      Object.assign(nodes.get(id),{origin:from,point,spec});
    }
    return entries.get(name);
  }
  // Collect all boundary ports first. The source body then occupies one
  // uninterrupted, independently numbered sequence.
  for(const target of site.ids) {
    owner=target;
    for(const a of tree.records.get(target).reads) if(!site.ids.includes(a)) entry(a,target);
  }
  tick=1;
  const push=(kind,label,value,code,deps,detail='',opts={})=>{
    if (deps==null) deps=last?[last]:inputs;
    else if (!Array.isArray(deps)) deps=[deps];
    last=instant('i'+(nodes.size-entries.size),label,value,kind,code,deps,detail,opts);
    if(!origins.has(owner)) origins.set(owner,last);
    return last;
  };
  push.bindOutput=(name,step=last)=>{
    if (!nodes.has(step)) throw Error('没有生成接口 '+name);
    finished.set(name,step);
    if (!origins.has(name)) origins.set(name,step);
    (nodes.get(step).results??=[]).push(name);
    // The operator can export a bundle, but the final instruction may
    // produce just one member of it. Other members were saved earlier.
    const recipient=branches.size?tree.leaves.find(r=>r.reads.includes(name) && !branches.has(r.id)):null;
    nodes.get(step).spec??=outputPort(tree,name,recipient?.id);
  };
  push.get=from=>entry(from,owner);
  push.within=id=>{
    if (!site.ids.includes(id)) throw Error('步骤越出源码片段 '+id);
    owner=id;
  };
  push.branch=(target,step=last)=>branches.set(target,step);
  push.input=entry;
  push.fork=(label,shape,src,from,detail,lane,parallel=false)=>push('split',label,shape,src,from,detail,{lane,parallel});
  push.value=name=>outputPort(tree,name);
  push.rows=rowPort;
  push.heads=heads;
  push.tensor=(label,width,kind='rows')=>({kind,label,width});
  push.channels=(label,width)=>push.tensor(label,width,'grid');
  // A call must explicitly name the source whose feature width is preserved.
  // This is not inferred from digits in display text, or from equal volumes.
  push.like=(label,from=last)=>{
    const spec=nodes.get(from)?.spec;
    if (!spec?.width) throw Error('缺少输入宽度 '+owner+' / '+from+' → '+label);
    return push.tensor(label,spec.width,spec.kind);
  };
  for(const name of site.ids) {
    if (finished.has(name)) continue;
    owner=name;
    last=null;
    const n=tree.records.get(name);
    inputs=n.reads.map(push.get);
    const generate=n.unit ? stackInstructions : modelInstructions;
    const start=nodes.size;
    generate({tree,wan,n,site,variant,inputs,put:push,shape:outputPort(tree,name)});
    if (start===nodes.size) throw Error('缺少源码步骤 '+name);
    if (!finished.has(name)) push.bindOutput(name);
  }
  // Index real external readers even when their layer/call is folded.
  for (const [name,step] of finished) {
    const n=nodes.get(step);
    const reads=valueLife(tree,tree.records.get(name)).groups.filter(g=>!finished.has(g.id));
    for (const g of reads) {
      const source=nodes.get(branches.get(g.id))||n;
      if (source!==n) source.spec=outputPort(tree,name,g.id);
      (source.receivers??=[]).push({...g,via:name});
    }
  }
  // Imported values have no local evaluation order. Give them a separate
  // header band. Their true production points are links into the parent clock.
  const boundary=[...entries.values()].map(key=>nodes.get(key));
  const bands=[];
  while(boundary.length) bands.push(boundary.splice(0,3));
  rows.splice(0,entries.size,...bands);
  rows.forEach((row,rank)=>row.forEach(n=>{
    n.rank=rank;
    if (n.origin) n.tick=0;
    n.members=n.origin?[n.origin]:n.results||[n.op];
    n.section=n.origin?'boundary':'body';
  }));
  // A single unbind/chunk hands out non-overlapping slices. A regular
  // fan-out (e.g. three AMP branches) reads the whole source each time.
  for (const row of rows) {
    if (row.length<2 || row[0].kind!=='split') continue;
    const source=nodes.get(row[0].inputs[0]), total=source?.spec?.width;
    if (!total || source.outputs.length!==row.length ||
      row.some(n=>n.kind!=='split'||n.inputs.length!==1||n.inputs[0]!==source.id||!n.spec?.width) ||
      row.reduce((sum,n)=>sum+n.spec.width,0)!==total) continue;
    let start=0;
    for(const n of row) {
      n.slice={start,end:start+n.spec.width,total};
      start=n.slice.end;
    }
  }
  const slots={read:0,write:0};
  for (const n of nodes.values()) {
    if (n.history) n.slot=slots[n.history]++;
    const uses=n.outputs.map(id=>nodes.get(id)).sort((a,b)=>a.rank-b.rank);
    n.last=uses.at(-1)?.id;
    n.first=uses[0]?.id;
    if (!n.outputs.length && !n.results?.length && !n.note && !n.receivers?.length) throw Error('未交付的中间值 '+owner+' / '+n.id+' '+n.label);
  }
  const locate=raw=>nodes.get(finished.get(raw.id)||finished.get(site.ids[0]));
  return {kind:'source',site,rows,nodes,links,origins,finished,entries,variant,options,locate};
}

// Slots are local to the call site. In a residual block both convolutions
// own an independent slot. A template can represent many later iterations.
export function historyHops(view,n) {
  if (!n.history) return [];
  const rep=view.options.includes('next');
  if (n.history==='write') return [
    {variant:rep&&view.variant==='normal'?'next':'later',kind:'read',slot:n.slot,title:'下一片读取'},
  ];
  const first=view.variant==='next'||!rep;
  const hops=[{variant:first?'normal':'next',kind:'write',slot:n.slot,title:first?'首片写入':'第二片写入'}];
  if (view.variant==='later') hops.push({variant:'later',kind:'write',slot:n.slot,title:'更晚的前片写入'});
  return hops;
}

export function historyStep(view,hop) {
  return [...view.nodes.values()].find(a=>a.history===hop.kind && a.slot===hop.slot);
}
