import { timeText } from './atlas-durations.js';
import { signals } from './atlas-wires.js';

// Keep a linear ruler even when shape clearance determines most of a
// drawing's height. A lens changes the time domain, never the time law.
function windowOf(total,focus,lens) {
  if (!focus||!lens) return [0,total];
  const middle=(focus.start+focus.end)/2;
  const length=focus.end-focus.start;
  const context=Math.min(length*2,(total-length)/4);
  const width=Math.min(total, Math.max(total*1e-6,length+context));
  const lo=Math.max(0,Math.min(total-width,middle-width/2));
  return [lo,lo+width];
}

export function eventKind(event) {
  const branch=event.ops[0].match(/^(?:cross)?([qkv])(?:$|norm|heads|rope|Packed)/)?.[1];
  return event.ops.length===1 && branch || 'value';
}

export function drawTimeScale(timing,{focus,lens=false,width=116,height=360,interactive=false}={}) {
  const {events,total}=timing;
  const [lo,hi]=windowOf(total,focus,lens);
  const span=hi-lo;
  const [unit,factor]=span>=1e6?['s',1e6]:span>=1000?['ms',1000]:span>=1?['µs',1]:['ns',.001];
  const top=26, bottom=height-12;
  const project=t=>top+(bottom-top)*(t-lo)/span;
  const a=Math.round(width*.41), band=width-a-8;
  const qkv=timing.site==='qkv';
  const tracks=[...new Set(events.map(e=>e.tid))];
  const focused=new Set(focus?.indices);
  const many=tracks.length>1;
  const lanes=many?tracks.length:qkv?3:1;
  const pitch=band/lanes;
  const ink='#425867', line='#9baeb1';
  const text=(x,y,s,anchor='end',color=ink)=>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="11" font-weight="550" fill="${color}">${s}</text>`;
  const parts=[
    `<svg xmlns="http://www.w3.org/2000/svg" data-time-strip="" data-low="${lo}" data-high="${hi}" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-family="system-ui, sans-serif" role="img" aria-label="${timing.label}，纵向线性时标，全段 ${timeText(total)}">`,
    text(a-6,14,(lo?'Δ ':'')+unit),`<path d="M${a} ${top}V${bottom}" stroke="${line}"/>`
  ];
  if (many && lanes<=4) for(let i=0;i<lanes;i++) parts.push(text(a+(i+.5)*pitch,14,i+1,'middle'));
  else if(qkv&&!many) for(const [i,k] of ['q','k','v'].entries()) parts.push(text(a+(i+.5)*pitch,14,k.toUpperCase(),'middle',signals[k][0]));
  else parts.push(text(a+band/2,14,'↓','middle'));
  const count=Math.max(1,Math.min(9,Math.floor((bottom-top)/32)));
  const raw=span/count, exp=10**Math.floor(Math.log10(raw));
  const step=([1,2,2.5,5,10].find(k=>k*exp>=raw)||10)*exp;
  const marks=[0];
  for(let v=step;v<span && marks.length<12;v+=step) if (project(hi)-project(lo+v)>17) marks.push(v);
  marks.push(span);
  for(const v of marks) {
    const y=project(lo+v);
    parts.push(`<path d="M${a-4} ${y}H${width-5}" stroke="${line}" stroke-width=".8" stroke-dasharray="3 2"/>`,
      text(a-6,y+3.5,Number((v/factor).toPrecision(3))));
  }
  if(focus) for(const bar of focus.spans) {
    const start=Math.max(lo,bar.start),end=Math.min(hi,bar.end);
    if (start>end) continue;
    parts.push(`<rect x="${a}" y="${project(start)}" width="${band}" height="${(end-start)*(bottom-top)/span}" fill="#f1c15c" opacity=".3"/>`);
  }
  for(const [i,e] of events.entries()) {
    const start=Math.max(lo,e.start),end=Math.min(hi,e.end);
    if (end<start) continue;
    const kind=eventKind(e);
    const full=qkv && !many && kind==='value';
    const lane=many ? tracks.indexOf(e.tid) : qkv ? Math.max(0,'qkv'.indexOf(kind)) : 0;
    const x=a+lane*pitch, w=full?band:pitch;
    const y=project(start), h=project(end)-y;
    const color=signals[kind][0];
    const t=focused.has(i);
    const label=(e.tick?'#'+e.tick+' · ':'')+e.label+' · '+timeText(e.end-e.start,5);
    const inset=Math.min(2,w*.12);
    // An event shorter than a device pixel gets a centre tick. Its interval
    // still has its exact height, including zero-length point events.
    parts.push(`<g data-time-event="${i}" data-start="${e.start}" data-end="${e.end}"${t?' data-time-focus=""':''}${interactive?' style="cursor:pointer"':''}><title>${label.replaceAll('&','&amp;').replaceAll('<','&lt;')}</title>`,
      `<rect x="${x+inset}" y="${y}" width="${w-2*inset}" height="${h}" fill="${color}" opacity="${t?1:.75}"/>`);
    if(h<1) parts.push(`<path d="M${x+inset} ${y+h/2}h${w-2*inset}" stroke="${color}" stroke-width="1"/>`);
    if(t) parts.push(`<path d="M${x} ${y}h${w}M${x} ${y+h}h${w}" stroke="#9d4518" stroke-width="1.7"/>`);
    parts.push('</g>');
  }
  return parts.join('')+'</svg>';
}

export function printScale(timing,focus,y) {
  const x=-132;
  const text=(s,dy)=>`<text x="${x+58}" y="${y+dy}" font-size="13" text-anchor="middle" fill="#284758">${s}</text>`;
  return text(timing.label,0)+text('全段 '+timeText(timing.total,5),20)+
    drawTimeScale(timing,{focus,height:338}).replace('<svg ',`<svg x="${x}" y="${y+28}" `)+
    (focus?text('选中 '+timeText(focus.duration,5),389):'');
}
