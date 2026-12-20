// Both complete forward passes run on the shared 89-node graph. Scalar
// reductions below explain the recorded tensors; assertions bind them to it.
import { parameter } from './wan-self-attention.js';

export const preset = 'nd_wan_i2v_self_cross';
export const defaults = {mode:'video', j:2, token:1, amount:2};
const total = xs => xs.reduce((x,y)=>x+y,0);
export const diff = (a,b) => b.map((x,i)=>x-a[i]);
const span = xs => Math.max(...xs) - Math.min(...xs);
const softmax = xs => {
  const top = Math.max(...xs);
  const e = xs.map(x=>Math.exp(x-top));
  return e.map(x=>x/total(e));
};
function close(x,y) {
  if (!(Math.abs(x-y)<1e-10)) throw Error('交叉注意力分解与引擎记录不符');
}
const column = (a,d) => a.map(row=>row[d]);
const dot = (a,b) => total(a.map((x,i)=>x*b[i]));
const rows = record => Object.fromEntries(record.session.trace.steps.map(s=>[s.id,s.values[0][0]]));
function verified(core, record) {
  if (!record.numericOk || record.evidence!=='SYNTHETIC_NUMERIC' ||
      !record.graph.nodes.some(n=>n.id==='after_cross' && n.kind==='nd_broadcast_add') ||
      !core.replayGraph(record).reproduced) throw Error('交叉注意力图复跑失败');
  return record;
}
export const original = core => verified(core,core.openPreset(preset,{numeric:true}));

function index(i,n) {
  if (!Number.isInteger(i) || i<0 || i>=n) throw RangeError('超出张量范围');
}
export function paired(core, base, {mode,j,token,amount}) {
  index(j,8); index(token,4);
  if (!['video','row','text','both','local'].includes(mode) || ![2,1,0,-2].includes(amount))
    throw RangeError('未知干预');
  const graph = structuredClone(base.graph);
  const a = rows(base);
  function edit(id, row, shift) {
    const values = structuredClone(a[id]);
    values[row] = values[row].map((x,c)=>x+(shift||c===0 ? amount : 0));
    parameter(graph.nodes.find(n=>n.id===id),values);
  }
  if (mode==='local') {
    // Intervene at the actual post-self residual. Its old parents must no
    // longer feed the replacement input. All later nodes execute as usual.
    graph.edges=graph.edges.filter(edge=>edge.to!=='after_self');
    edit('after_self',j,false);
  } else if (mode!=='text') edit('attention_input',j,mode==='row');
  if (mode==='text' || mode==='both') edit('text_context',token,false);
  const after = verified(core,core.inspectGraph(graph,{numeric:true,id:'portal_wan-cross-attention'}));
  const b = rows(after);
  const changed = name => diff(a[name].flat(),b[name].flat()).filter(x=>Math.abs(x)>1e-10).length;
  return {base,after,a,b,changed, fixed: !changed('cross_k_heads') && !changed('cross_v_heads')};
}

// H reads the old table with the new query. It is the only extra state needed
// to decompose a finite intervention in the order Q, K, V.
export function examine(pair,i,d,t) {
  index(i,8); index(d,6); index(t,4);
  const {a,b,fixed} = pair;
  const qo = a.cross_q_heads[i], qn = b.cross_q_heads[i];
  const so = a.cross_scaled[i], sn = b.cross_scaled[i];
  const old = a.cross_probabilities[i], next = b.cross_probabilities[i];
  const wo = column(b.cw_o,d);
  const scores = a.cross_k_heads.map(k=>dot(qn,k)/Math.sqrt(6));
  const h = softmax(scores);
  const ds = diff(so,sn), dp = diff(old,next);
  const threshold = Math.log(dot(old,ds.map(Math.exp)));
  const margin = ds.map(x=>x-threshold);
  margin.forEach((x,k)=>close(x,Math.log(next[k]/old[k])));
  const terms = qn.map((x,c)=>x*b.cross_k_heads[t][c]/Math.sqrt(6));
  close(total(terms),sn[t]);
  softmax(sn).forEach((x,k)=>close(x,next[k]));
  const projection = diff(a.cross_context[i],b.cross_context[i]).map((x,c)=>x*wo[c]);
  const r = b.after_self[i][d]-a.after_self[i][d];
  const y = b.cross_out_bias[i][d]-a.cross_out_bias[i][d];
  const g = b.after_cross[i][d]-a.after_cross[i][d];
  close(total(projection),y); close(r+y,g);
  const dr = diff(a.after_self[i],b.after_self[i]);
  const dy = diff(a.cross_out_bias[i],b.cross_out_bias[i]);
  const dg = diff(a.after_cross[i],b.after_cross[i]);
  const squared = dr.map((x,k)=>dg[k]**2 - x**2);
  close(total(squared),2*dot(dr,dy)+dot(dy,dy));
  const row = {squared, before:Math.hypot(...dr), after:Math.hypot(...dg)};
  const vo = a.cross_v_heads.map(v=>dot(v,wo)), vn = b.cross_v_heads.map(v=>dot(v,wo));
  const paths = [dot(diff(old,h),vo),dot(diff(h,next),vo),dot(next,diff(vo,vn))];
  close(total(paths),y);
  const staleKV = dot(h,vo)+b.cb_o[0][d]-b.cross_out_bias[i][d];
  close(staleKV, -paths[1]-paths[2]);
  const readTerms = next.map((p,k)=>p*b.cross_v_heads[k][d]-old[k]*a.cross_v_heads[k][d]);
  const z = b.cross_context[i][d]-a.cross_context[i][d];
  close(total(readTerms),z);
  const tv = total(dp.map(Math.abs))/2;
  const bound = span(vo)*tv, logitBound = span(vo)*Math.tanh(span(ds)/4);
  if (fixed && (Math.abs(y)>bound+1e-10 || bound>logitBound+1e-10 || Math.abs(staleKV)>1e-10))
    throw Error('固定文本表界检查失败');
  return {qo,qn,so,sn,old,next,terms,ds,dp,threshold,margin,projection,r,y,g,row,paths,staleKV,readTerms,z,
          tv,bound,logitBound,range:span(ds),valueRange:span(vo)};
}

// A separate counterfactual: repeat one visible, identical K/V row m times.
// Reconstruct the full softmax as an independent reference for log(m).
export function repeatProbe(pair,i,d,t,m) {
  index(i,8); index(d,6); index(t,4);
  if (!Number.isInteger(m) || m<1 || m>512) throw RangeError('重数范围 1–512');
  const s = pair.b.cross_scaled[i], v = column(pair.b.cross_v_heads,d);
  const full = xs=>xs.flatMap((x,k)=>Array(k===t ? m : 1).fill(x));
  const probs = softmax(s.map((x,k)=>x+(k===t ? Math.log(m) : 0)));
  const exact = dot(softmax(full(s)),full(v)), folded = dot(probs,v);
  close(exact,folded);
  const plain = pair.b.cross_context[i][d];
  const drop = xs=>xs.filter((_,k)=>k!==t);
  return {exact,folded,plain,deleted:dot(softmax(drop(s)),drop(v)),mass:probs[t]};
}

// 40 layers, one conditional stream, full attention. Count matrix MACs only.
export function budget(active) {
  index(active-1,512);
  const n=31668, d=5120, layers=40;
  const width = Math.min(active+1,512);
  const kv = l=>2*l*d*d*layers, attn = l=>2*n*l*d*layers;
  const other = (6*n*d*d + 2*n*n*d + 2*n*d*13824)*layers;
  const baseline = 4*(other+kv(512)+attn(512));
  const saving = calls=>100*(1-(4*(other+attn(width))+calls*kv(width))/baseline);
  return {width,mb:2*width*d*layers*2/(1024**2),both:saving(2),fold:saving(4),
          reuse:100*2*kv(512)/baseline};
}
