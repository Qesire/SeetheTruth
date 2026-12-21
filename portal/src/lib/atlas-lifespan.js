import { valueLife } from './atlas-values.js';

const centre=n=>n.y+n.height/2;
const ink='#9b451c';
const axis=83;

// A clock interval crossing // stays split. Its hidden endpoint is only
// localized to the compressed interval, not to a fictitious visible row.
function locate(tree,view,point) {
  const tick=tree.clock.tickAt(point.index), offset=tree.records.get(point.id).offset;
  const {ticks,unit}=view.scale;
  const i=ticks.findIndex(t=>t.at>=tick);
  if (i<0) return {y:ticks.at(-1).y,hidden:true};
  const t=ticks[i];
  if (t.at===tick) return {y:t.y+(t.positions?.[offset]??offset*unit),hidden:t.minor || !t.slots?.includes(offset)};
  if (!i) return {y:t.y-unit*.57,hidden:true};
  const before=ticks[i-1];
  return {y:before.y+(t.y-before.y)*(tick+offset-before.at)/(t.at-before.at),hidden:true};
}

function span(from,readers,breaks,external,last,x=axis) {
  const a=from.y;
  const ordered=readers.sort((l,r)=>l.y-r.y);
  const b=ordered.at(-1)?.y??a;
  const hidden=from.hidden||ordered.at(-1)?.hidden;
  const d=[];
  let y=a;
  for(const gap of breaks) if (gap.y>a+9 && gap.y<b-9) {
    d.push(`M${x} ${y}V${gap.y-7}m-4 6l8-8m-8 15l8-8`);
    y=gap.y+7;
  }
  d.push(`M${x} ${y}V${b}`);
  const dots=ordered.map(t=>`<circle data-use="" data-use-at="${t.index??''}" cx="${x}" cy="${t.y}" r="3.25" fill="${t.hidden?'#faf9f3':ink}" stroke="${ink}" stroke-width="1.35"/>`);
  const extra=external?`<path d="M${x} ${b+5}v14m-4-5 4 5 4-5" stroke="${ink}" stroke-width="1.7" fill="none" stroke-dasharray="3 2"/>`:'';
  return `<g data-lifespan="" data-axis="${x}" data-birth-y="${a}" data-last-y="${b}" data-birth-at="${from.index??''}" data-last-at="${last??''}" data-external="${!!external}" pointer-events="none" aria-hidden="true">
   <path d="${d.join('')}" fill="none" stroke="${ink}" stroke-width="2.1"${hidden?' stroke-dasharray="4 3"':''}/>
   <path d="M${x-4} ${a-4}h8v8h-8Z" fill="${from.hidden?'#faf9f3':ink}" stroke="${ink}"/>${dots.join('')}${extra}</g>`;
}

export function lifeBand(tree,view,n,selected) {
  if (view.kind==='source') {
    // An imported value keeps its producer, and the instruction actually
    // returning a result inherits that call's clock. Private temporaries
    // have only a local lifetime, even if they share the same owner.
    const result=n.results?.includes(selected?.id)?selected?.id:n.results?.length===1?n.results[0]:null;
    const source=n.point||tree.records.get(result);
    const life=source && !source.jump && valueLife(tree,source);
    const uses=new Map();
    for(const id of n.outputs) {
      const step=view.nodes.get(id),y=centre(step);
      const op=tree.records.get(step.op);
      const witness=life?.groups?.find(g=>g.id===step.op);
      const index=witness && op.first>=witness.first.index && op.first<=witness.last.index?op.first:null;
      if(!uses.has(y)||index!=null) uses.set(y,{y,index});
    }
    return span({y:centre(n),index:life?.birth?.index,hidden:!!n.origin},[...uses.values()],[],
      n.receivers?.length || n.history==='write',life?.last?.index);
  }
  if (n.jump||n.group) return '';
  const life=valueLife(tree,n);
  const uses=new Map();
  for (const g of life.groups) {
    for (const p of [g.first,g.last]) uses.set(p.index,p);
    // Include visible intermediate reads when both endpoints are folded.
    const here=tree.clock.at(tree.records.get(g.id).first);
    if (here.index>g.first.index && here.index<g.last.index) uses.set(here.index,here);
  }
  const band=view.life;
  const event=p=>({...(band?band.locate(p):locate(tree,view,p)),index:p.index});
  const beyond=band?.until!=null && life.last?.index>band.until;
  return span(event(life.birth),[...uses.values()].map(event),band?.breaks||view.scale.breaks,
    beyond,life.last?.index,band?.x);
}
