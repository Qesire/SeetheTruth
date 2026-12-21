// Logical liveness at an execution cut. A new occurrence of a producer is
// considered only after its assignment. For these two programs no value is
// read past its own replacement (checked against the fully expanded edges).
import { valueLife } from './atlas-values.js';
import { outputPort } from './atlas-tensors.js';
import { escape } from './atlas-figure.js';

function previous(tree,op,cut) {
  const {clock,spec}=tree;
  let k=cut.step, l=cut.layer;
  let index=clock.indexOf(op.id,k,l);
  if(index<=cut.index) return clock.at(index);
  if (op.zone==='request'||op.zone==='decode') return null;
  if (op.zone==='block' && l>0) l--;
  else { k--; l=spec.layers-1; }
  return clock.at(clock.indexOf(op.id,k,l));
}

export function retainedAt(tree,point) {
  const {clock,records}=tree;
  let cut=clock.at(point.index);
  const r=records.get(cut.id);
  // Same-call results are available together, even when the sequential
  // locator happens to point at only the first member.
  if (r.parallel && (r.fused || r.parallel[0]==='prompt'))
    cut=clock.at(clock.indexOf(r.parallel.at(-1),cut.step,cut.layer));
  const values=[];
  for(const op of tree.leaves) {
    if (op.jump) continue;
    const birth=previous(tree,op,cut);
    if(!birth) continue;
    const life=valueLife(tree,birth);
    if (!life.last || life.last.index<=cut.index) continue;
    const ports=new Map();
    for(const g of life.groups) {
      if (g.last.index<=cut.index) continue;
      const spec=outputPort(tree,op.id,g.id);
      const old=ports.get(spec.key);
      if (!old || old.end<g.last.index+1)
        ports.set(spec.key,{id:op.id,label:op.label,value:spec.label,start:birth.index+1,end:g.last.index+1,
          origin:birth.index,last:g.last.index,reader:records.get(g.id).label});
    }
    values.push(...ports.values());
  }
  return {now:cut.index+1,local:false,values};
}

export function retainedIn(view,n) {
  const end=view.rows.at(-1)[0].tick+1;
  const values=[];
  for(const a of view.nodes.values()) {
    if (a.tick>n.tick) continue;
    const last=view.nodes.get(a.last);
    const outside=!!a.receivers?.length || a.history==='write';
    if (!outside && (!last||last.tick<=n.tick)) continue;
    const reader=a.history==='write'?'跨片保存':outside?'交给外层':last.label;
    values.push({id:a.id,label:a.label,value:a.value,start:a.tick,end:outside?end:last.tick,origin:a.id,
      last:outside?null:last.id,reader,outside});
  }
  return {now:n.tick,local:true,values};
}

export function retainedMarkup(cut) {
  const {now,local,values}=cut;
  const first=Math.min(now,...values.map(v=>v.start));
  const last=Math.max(now,...values.map(v=>v.end));
  const pos=i=>100*(i-first)/(last-first||1);
  const caption=i=>local&&!i?'已备':'#'+i;
  const action=local?'local-step':'value-at';
  const jump=(n,title)=>`<button type="button" data-${action}="${n}">${escape(title)}</button>`;
  const rows=values.sort((a,b)=>a.end-b.end||a.start-b.start).map(v=>{
    const begin=jump(v.origin,caption(v.start)+' '+v.label);
    const finish=v.outside?`<span>${v.reader} ↗</span>`:jump(v.last,caption(v.end)+' '+v.reader);
    const life=`<i aria-hidden="true"><b style="left:${pos(v.start)}%;width:${pos(v.end)-pos(v.start)}%"></b><em style="left:${pos(now)}%"></em></i>`;
    return `<div class="af-retained-row" data-retained-id="${v.id}"><div>${begin}${finish}</div>${life}<small>${escape(v.value)}</small></div>`;
  }).join('');
  const desc=local?'只看本段。箭头表示交给外层或下一片，不推算外部读取时刻。':
    '按逐项序号比较。保留到最后一次直接读取，拆分输出按接口分别计数。';
  return `<p>${caption(now)} 之后 · ${values.length} 项。${desc}</p>
    ${rows?' <p>左端为来源，右端为末读。橙线标出现在。点击两端可跳转。</p>':''}
    ${rows}<p>这是逻辑依赖。视图可以共享存储，源码分支和内核融合会改变实际分配。</p>`;
}
