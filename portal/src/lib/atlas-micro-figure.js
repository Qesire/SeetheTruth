import { escape } from './atlas-figure.js';
import { instructionAction } from './atlas-actions.js';
import { drawWire, wireMarkers } from './atlas-wires.js';
import { projectTiming, timeMeta, timeText } from './atlas-durations.js';
import { printScale } from './atlas-time-scale.js';
import { actionKinds } from './atlas-instructions.js';
import { route, drawFinger, siteScale } from './atlas-routing.js';
import { outline } from './atlas-shapes.js';
import { lifeBand } from './atlas-lifespan.js';
import { contourSVG } from './atlas-contours.js';
import { sourceScope } from './atlas-sources.js';

const inks={
  read:['#225b82','#e6f1f7'],write:['#88401a','#fbeedf'],state:['#693e77','#f1e9f4'],
  move:['#146058','#e2f2ec'],join:['#85415e','#f9eaf1'],split:['#775115','#fcf2d9'],
  call:['#394d87','#e9edfb'],compute:['#243f4e','#fffefa'],
};
const profile=kind=>({cast:'move',view:'move',index:'read',guard:'call'})[kind]||kind;
function sourcePort(view,link) {
  const n=view.nodes.get(link.from);
  const child=view.nodes.get(link.to);
  if (child.slice) {
    const {start,end,total}=child.slice;
    return {id:n.id+'/'+child.id,spec:{...child.spec,slice:child.slice,
      label:child.spec.label+' · ['+start+', '+end+') / '+total}};
  }
  const spec=n.spec||{width:null,kind:'control',label:n.value};
  return {id:n.id,spec};
}
export function variants(view) {
  const {options}=view;
  return options.includes('next')?['首片','第二片','第三片起']:options.includes('later')?['首片','后续片']:options.includes('fused')?['分开投影','联合投影']:
    options.includes('fa2')?[view.site.key.startsWith('vision')?'分段调用':'FA3','FA2']:['参考路径'];
}

export function drawMicro(tree,view,{uid='micro',interactive=true,selected,closures=[],small=false,timing}={}) {
  const {site,rows,nodes,variant}=view;
  const clock=view.intervals=projectTiming(timing,view);
  const measured=clock.size>0, inset=!interactive&&measured?144:0;
  // Leave room for both the clock and all three branches on a short
  // landscape screen. Keep the same type and the same vertical tick pitch.
  const gutter=small?84:92, width=small?780:896, mid=(gutter+width)/2, h=measured?74:80, entryH=66, unit=h+24;
  let y=102, timeY=0;
  const text=(x,y,t,size,ink,bold,anchor='middle')=>
    `<text x="${x}" y="${y}" fill="${ink}" text-anchor="${anchor}" font-size="${size}" font-weight="${bold?650:400}">${escape(t)}</text>`;
  for (const row of rows) {
    const input=!!row[0].origin;
    // Leave a legible footprint for each source expression. The whole
    // measured interval adds at most one extra gap, even after a long pause.
    // Concurrent work can finish out of order. Preserve source order and
    // carry the exact (possibly overlapping) intervals on the linear strip.
    if (measured && !input) timeY=Math.max(timeY,24*clock.get(row[0].id).end/timing.total);
    row.forEach((n,i)=>{
      const lane=input?i-(row.length-1)/2:n.lane;
      const tight=small && !(input && row.length===2);
      const side=row.length>1 || lane!==0 || (!input && (site.key==='qkv'||site.key==='crossQkv') && !n.label.includes('联合'));
      n.x=mid+lane*(tight?202:238);
      n.width=side ? (tight?182:214) : 302;
      n.height=input?entryH:h;
      n.action=instructionAction(tree,n);
      n.y=y+timeY;
    });
    y+=input?entryH+24:unit;
  }
  y+=timeY;
  const height=Math.max(y+4,inset?454:0), cursor=selected&&nodes.get(selected);
  view.pinUnit=siteScale(view);
  const {wires,contacts}=route(tree,view,width,gutter,(_,link)=>sourcePort(view,link));
  const title=tree.spec.title+'   /   '+site.label;
  const path=variants(view)[view.options.indexOf(variant)];
  const op=tree.records.get(site.ids[0]);
  const scope=op.zone==='request'?'准备':op.zone==='decode'?'解码':
    '预测 '+(tree.step+1)+(op.zone==='block'?' · 层 '+(tree.layer+1):'');
  const styles=wireMarkers(uid);
  const parts=[
    `<svg xmlns="http://www.w3.org/2000/svg" data-figure="source" data-tick-unit="${unit}" data-site="${site.key}" data-mode="${variant}" width="${width+inset}" height="${height}" viewBox="${-inset} 0 ${width+inset} ${height}" font-family="system-ui, 'Microsoft YaHei', sans-serif" role="group" aria-label="${escape(title)}">`,
    `<title>${escape(title)}</title><desc>上方输入在进入时已就绪。同高表示同一次拆分，虚线标记条件分支。${measured?'小尺按实际时间线性映射。各行预留固定高度，额外纵距按截至该行的最晚完成时刻分配。':'各行按源码求值次序等距排列。时间间距不计 GPU 耗时。'}</desc>`,
    interactive?'':`<rect x="${-inset}" width="100%" height="100%" fill="#faf9f3"/>`,
    `<defs>${styles}</defs>`,
    text(mid,31,title,20,'#233f52',true),
    text(mid,56,scope+'   ·   '+path+'   ·   '+rows.at(-1)[0].tick+' 个源码时刻   ·   '+(measured?timing.label+' · 小尺等时':'↓ 求值次序   ·   虚线为条件路径')+(view.pinUnit?'   ·   每齿 '+view.pinUnit+' 维':''),15,'#445b67'),
  ];
  if (!interactive) {
    const meta={model:tree.model,step:tree.step,layer:tree.layer,projection:'source',site,variant,reference:sourceScope(tree),
      clock:measured?'source order with bounded elapsed offsets':'local source evaluation, not wall time',
      timing:timeMeta(timing,clock),pinUnit:view.pinUnit,selected,steps:[...nodes.values()],links:view.links};
    parts.push('<metadata>'+escape(JSON.stringify(meta))+'</metadata>');
    if(measured) parts.push(printScale(timing,clock.get(selected),Math.max(28,Math.min(height-410,(cursor?.y||120)-100))));
    if (cursor) parts.push(lifeBand(tree,view,cursor));
  }
  const first=rows.find(r=>!r[0].origin)[0];
  parts.push(interactive?'<g data-fields="" pointer-events="none" aria-hidden="true"></g>':
    '<g opacity=".38">'+closures.map(c=>contourSVG(view,c)).join('')+'</g>');
  parts.push(`<path d="M66 ${first.y+16}V${y-56}" stroke="#92a3a9" stroke-width="1.35" fill="none"/>`);
  for(const row of rows) {
    const a=row[0], cy=a.y+a.height/2;
    if (a.origin) parts.push(text(58,cy+5,'已备',15,'#4c6070',true,'end'));
    else parts.push(text(58,cy+(measured?-3:5),'#'+a.tick,15,'#445e6a',false,'end'),
      measured?text(59,cy+15,timeText(clock.get(a.id).duration),12,'#854516',true,'end'):'',
      `<path d="M62 ${cy}h11" stroke="#83969c" stroke-width="1.6"/>`);
  }
  for (const wire of wires) {
    const {from,to}=wire;
    const hit=!interactive && (from===selected || to===selected);
    parts.push(drawWire(wire,nodes,uid,interactive,escape(nodes.get(from).label+' → '+nodes.get(to).label),hit));
  }
  for (const n of nodes.values()) {
    const kind=profile(n.kind),[ink,tint]=inks[kind];
    const ref=n.ref;
    const label=n.action;
    const width=[...label].reduce((sum,c)=>sum+(c===' ' ? .3 : c.codePointAt(0)<128 ? .62 : 1),0)*16;
    const fit=width>n.width-22?'textLength="'+(n.width-22)+'" lengthAdjust="spacingAndGlyphs" ':'';
    const tag=(n.conditional?'按需 · ':'')+actionKinds[n.kind]+(ref?'   /   L'+ref.a+(ref.b===ref.a?'':'–'+ref.b):'');
    const title=n.label+' · '+label+' '+n.value+' · '+(ref?ref.name+' '+tag:'进入前已就绪');
    const props=interactive?`role="button" tabindex="0" aria-label="${escape(title)}" aria-pressed="false"`:'';
    const hit=cursor===n&&!interactive;
    parts.push(`<g transform="translate(${n.x} ${n.y})" data-instruction="${n.id}" data-at="${n.tick}" data-kind="${n.kind}" data-profile="${kind}" color="${ink}" ${props}><title>${escape(title+'。'+n.detail)}</title>`);
    if (ref&&!interactive) parts.push(`<a href="${escape(ref.href)}" target="_blank" rel="noreferrer">`);
    parts.push(`<path data-body="" d="${outline(kind,n.width,n.height)}" stroke="${ink}" stroke-width="${hit?3:1.55}" fill="${hit?ink:tint}" ${n.conditional?'stroke-dasharray="6 3"':''}/>`);
    if(ref) parts.push(text(0,19,tag,13.5,hit?'#fff':ink));
    parts.push(text(0,ref?(measured?40:43):27,label,16,hit?'#fff':ink,true)
      .replace('<text ','<text data-action="" '+fit),text(0,ref?(measured?60:65):49,n.value,15,hit?'#fff':'#384d56'));
    if (ref&&!interactive) parts.push('</a>');
    parts.push('</g>');
  }
  for (const p of contacts) {
    const title=escape(p.spec.label+(p.size.unit?' · 每齿 '+p.size.unit+' 维':' · 结构或控制值'));
    parts.push(drawFinger(p,title,interactive));
  }
  return parts.join('')+'</svg>';
}
