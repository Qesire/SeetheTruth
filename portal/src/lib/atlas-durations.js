// Chrome complete events use microseconds. A call is named by its source
// site and simultaneous outputs, never by array position in a profiler log.
import { sourceFiles } from './atlas-sources.js';

export function timeText(us,precision=3) {
  if (us==null) return '未记录';
  const [unit,factor]=us>=1e6?['s',1e6]:us>=1e3?['ms',1e3]:us>0&&us<1?['ns',.001]:['µs',1];
  return Number((us/factor).toPrecision(precision))+' '+unit;
}

export function timingTemplate(tree,source,{example=false}={}) {
  const {model,step,layer,fused}=tree;
  const site=source?.site.key||'ops';
  const variant=source?.variant||'normal';
  const files=new Set();
  const rows=source ? source.rows.filter(r=>!r[0].origin) :
    tree.leaves.filter(n=>!n.jump && !(n.fused && n.parallel && n.id!==n.parallel[0]))
      .map(n=>n.fused && n.parallel?n.parallel.map(id=>tree.records.get(id)):[n]);
  const traceEvents=rows.map(row=>{
    const labels=row.map(n=>{
      if (!source) return n.id;
      if (n.ref) files.add(n.ref.file);
      return n.id+'='+n.members.join(',')+'@'+(n.ref?n.ref.file+'.'+n.ref.a+'-'+n.ref.b:n.kind);
    });
    return {ph:'X',cat:'atlas',name:'atlas/'+site+'/'+variant+'/'+labels.join('+'),pid:1,tid:1,ts:null,dur:null};
  });
  const atlas={model,site,variant,qkv:fused?'fused':'normal',step:example?null:step+1,layer:example?null:layer+1,
    clock:'host',sources:Object.fromEntries([...files].map(file=>[file,sourceFiles[file].sha256]))};
  return {atlas,traceEvents};
}

const fail=msg=>{ throw new Error(msg); };
const validId=id=>Number.isSafeInteger(id)||(typeof id==='string'&&id.length>0&&id.length<=80);
const compare=(a,b)=>a.start-b.start||a.end-b.end;

// Intervals from the same event can belong to several operations. A
// projection never triples a fused projection's time or counts waits twice.
export function intervalUnion(events) {
  const spans=[];
  for(const event of [...events].sort(compare)) {
    const last=spans.at(-1);
    if (last && event.start<=last.end) last.end=Math.max(last.end,event.end);
    else spans.push({start:event.start,end:event.end});
  }
  if(!spans.length) return null;
  return {spans,start:spans[0].start,end:spans.at(-1).end,
    duration:spans.reduce((sum,t)=>sum+(t.end-t.start),0)};
}

// The time range alone can't identify an event. Independent streams can
// start and finish together, while one fused expression can own many ids.
function measuredInterval(events) {
  return {...intervalUnion(events),indices:[...new Set(events.map(e=>e.index))]};
}

export function readTiming(data,tree,source,{example=false}={}) {
  const meta=data?.atlas;
  if (!meta || !Array.isArray(data?.traceEvents)) fail('需要含 atlas 和 traceEvents 的计时文件。');
  const local=meta.site!=='ops';
  if(local && !source) fail('请在对应调用的源码层导入。');
  const input=local?source:null;
  const template=timingTemplate(tree,input,{example});
  for (const field of ['model','site','variant','qkv','step','layer']) {
    if(meta[field]!==template.atlas[field]) fail('模型、预测步、层或调用路径不一致，请用当前位置的模板。');
  }
  if(!['host','cuda'].includes(meta.clock)) fail('请使用同一台主机或同一设备的单一时钟。');
  for(const [file,hash] of Object.entries(template.atlas.sources)) {
    if(meta.sources?.[file]!==hash) fail('源码版本不一致。');
  }
  const known=new Map(template.traceEvents.map((e,i)=>[e.name,i]));
  const indexed=new Map();
  let pid,origin=Infinity,limit=-Infinity;
  for(const raw of data.traceEvents) {
    if (typeof raw?.name!=='string'||!raw.name.startsWith('atlas/')) continue;
    if (!known.has(raw.name)) fail('文件包含未知调用或其他分支。');
    if (indexed.has(raw.name)) fail('同一次调用出现了多个区间，请按一次执行导出。');
    const {ph,ts,dur,tid}=raw;
    if (ph!=='X' || !validId(raw.pid) || !validId(tid) || !(Number.isFinite(ts)&&Number.isFinite(dur)) ||
        ts<0 || dur<0 || ts+dur>Number.MAX_SAFE_INTEGER || (dur>0&&ts+dur===ts)) {
      fail('需要每次调用的起点 ts 和耗时 dur，单位为微秒。');
    }
    if(pid!==undefined && pid!==raw.pid) fail('跨进程的计时必须先对齐到同一个时钟。');
    pid=raw.pid;
    indexed.set(raw.name,{ts,dur,tid});
    origin=Math.min(origin,ts);
    limit=Math.max(limit,ts+dur);
  }
  if(!indexed.size || limit<=origin || limit-origin<Number.EPSILON) fail('没有可显示的计时跨度。');
  if(local && indexed.size!==known.size) fail('当前调用缺少源码时刻，不能按比例补齐。');
  const byStep=new Map(), byOp=new Map(), events=[], producers=new Map(), groups=new Map();
  const rows=local?source.rows.filter(row=>!row[0].origin):null;
  for (const [name,i] of known) {
    const raw=indexed.get(name);
    if(!raw) continue;
    const start=raw.ts-origin;
    const nodes=local ? rows[i] : name.split('/').at(-1).split('+').map(id=>tree.records.get(id));
    const event={index:events.length,name,start,end:start+raw.dur,tid:raw.tid,
      ids:nodes.map(n=>n.id),ops:[...new Set(nodes.flatMap(n=>local?n.members:[n.id]))],
      label:nodes.map(n=>n.label).join('、'),tick:local?nodes[0].tick:null};
    events.push(event);
    for(const n of nodes) {
      producers.set(n.id,event);
      if(local) byStep.set(n.id,measuredInterval([event]));
    }
    for(const op of event.ops) {
      if (!groups.has(op)) groups.set(op,[]);
      groups.get(op).push(event);
    }
  }
  // Distinct streams may overlap. The start of a consumer still follows
  // the completion of all of its measured operands on this clock.
  const threads=new Map();
  for(const event of [...events].sort(compare)) {
    if ((threads.get(event.tid)??0)>event.start+1e-6) fail('同一执行线的区间相互重叠。');
    threads.set(event.tid,event.end);
    for(const id of event.ids) {
      const inputs=local ? source.nodes.get(id).inputs : tree.records.get(id).reads;
      for (const inputId of inputs||[]) {
        const producer=producers.get(inputId);
        if(producer && producer!==event && producer.end>event.start+1e-6) fail('读取早于输入就绪，请核对时间戳和调用路径。');
      }
    }
  }
  // A single fused matmul feeds all slices, even though its first source
  // expression is attached to q. Keep the same interval for each alias.
  if(local && meta.site==='qkv' && meta.variant==='fused') {
    events[0].ops=[...events[1].ops];
    for(const id of events[0].ops) if(!groups.get(id).includes(events[0])) groups.get(id).unshift(events[0]);
  }
  for(const [id,group] of groups) byOp.set(id,measuredInterval(group));
  const total=events.reduce((end,e)=>Math.max(end,e.end),0);
  const fixture=example?{
    input:'random weights and rows',model:meta.model,torch:meta.torch,dtype:meta.dtype,
    batch:1,rows:meta.rows,valid:meta.valid,seed:meta.seed,clock:meta.clock,device:meta.device,
    method:meta.clock==='host'?'perf_counter_ns, single CPU thread':'CUDA events, one stream including waits',
    warmup:meta.warmup,elapsedUs:meta.elapsedUs,chosen:meta.chosen,
  }:undefined;
  return {model:tree.model,step:tree.step,layer:tree.layer,fused:tree.fused,
    site:meta.site,variant:meta.variant,clock:meta.clock,example,fixture,events,byOp,byStep,total,
    label:(example?'教学输入':'导入')+' · '+(meta.clock==='cuda'?'CUDA 流':'主机')};
}

export function sameTiming(record,tree) {
  return record && ['model','step','layer','fused'].every(k=>record[k]===tree[k]);
}

export function projectTiming(record,view) {
  const map=new Map();
  if (!record || !view || view.kind==='continuity') return map;
  if (view.kind==='source') {
    if (view.site.key===record.site && view.variant===record.variant) return record.byStep;
    return map;
  }
  for(const n of view.nodes.values()) {
    const ids=n.members||[n.id];
    if (ids.length && ids.every(id=>record.byOp.has(id))) {
      const indices=ids.flatMap(id=>record.byOp.get(id).indices);
      map.set(n.id, measuredInterval([...new Set(indices)].map(i=>record.events[i])));
    }
  }
  return map;
}

export function timeMeta(timing,map) {
  if(!timing || !map?.size) return undefined;
  return {clock:timing.clock,unit:'us',site:timing.site,variant:timing.variant,example:timing.example,
    span:timing.total,fixture:timing.fixture,events:timing.events,intervals:Object.fromEntries(map)};
}
