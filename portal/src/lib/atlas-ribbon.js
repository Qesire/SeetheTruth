import { domainEssays, mathByStage, overviewAlpha } from './atlas-math.js';

// Labels have fixed SVG metrics. On zoom only their position, scale, fade
// and interaction state change. Nothing here measures a text bounding box.
export function createMathRibbon(svg, byId, rectOf) {
  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, content) => {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (content) node.textContent = content;
    return node;
  };
  const layer = el('svg', { class: 'rt-math-layer', 'aria-label': '跨模型的数学结构' });
  const footprints = el('svg', { class: 'rt-footprints', 'aria-hidden':true });
  svg.before(footprints);
  const switches = svg.closest('[data-rt]').querySelector('[data-footprints]');
  let mode = 'layers';
  const models = ['wan','h3'].map((model,i) => {
    const group = el('g',{ role:'button', tabindex:-1, 'data-math-model':model });
    const name = el('text',{ y:5, 'text-anchor':'middle','font-weight':640, 'font-size':15 });
    const tag = el('rect',{ x:-61, y:-13,width:122,height:26, rx:13, 'stroke-width':1.3 });
    const hint = el('title',{});
    group.append(hint,tag,name);
    layer.append(group);
    const frames = Array.from({length:4},()=>el('rect',{ rx:18, 'fill-opacity':.037, 'stroke-opacity':.72 }));
    footprints.append(...frames);
    return { group, tag, name, frames, hint, i, root:byId.get('model-'+model),
      stages: ['encode','entry','attention','write','loop','decode'].map(key=>byId.get('stage-'+model+'-'+key)) };
  });
  const rows = [];
  for (const [key, items] of mathByStage) {
    const models = ['wan', 'h3'].map(id => byId.get('stage-' + id + '-' + key));
    const center = byId.get('shared-' + key);
    if (!center || models.some(n => !n)) continue;
    const badges = [];
    for (let i = 0; i < items.length; i++) for (let side = 0; side < 2; side++) {
      const item = items[i];
      const model = models[side].model;
      const title = (side ? 'H3' : 'Wan') + ' · ' + item.name + ' · ' + item.prompt;
      const group = el('g', { role: 'button', 'aria-label': title, tabindex: -1, 'data-rt-structure': item.id,
        'data-math-model': model, color: item.color });
      const a = el('text', { x: 10, y: 5, 'font-size': 15, 'text-anchor': 'middle', 'font-weight': 620,
        fill: item.color }, side ? item.formula : item.name);
      const keyId='ribbon/'+model+'/'+key+'/'+item.id;
      const link = el('g', {'data-ribbon-wire':keyId,
        'data-endpoints':[models[side].id,center.id].join(' '),'aria-hidden':'true'});
      const line = el('path', { fill: 'none', stroke: item.color, 'stroke-width': 1.6, opacity: .56, 'data-shaft':'' });
      const hit = el('path',{fill:'none',stroke:'transparent','stroke-width':11,'vector-effect':'non-scaling-stroke'});
      link.append(line,hit);
      group.dataset.via=keyId;
      const c = el('g', {});
      const base = el('rect', { x: -65, y: -18, width: 130, height: 36, rx: 18, fill: item.tint,
        stroke: item.color, 'stroke-opacity': .34, 'stroke-width': 1.2 });
      const glyph = el('path', { d: item.icon, transform: 'translate(-54 -11) scale(.92)',
        fill: 'none', stroke: item.color, 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
      const short = el('text', { y: 6, 'font-size': 18.5, 'text-anchor': 'middle', 'font-weight': 620,
        fill: item.color });
      c.append(base, glyph, a, short);
      group.append(el('title', {}, title), c);
      layer.append(link, group);
      badges.push({ group, c, base, glyph, a, short, line, hit, link, side, i, item });
    }
    rows.push({ center, models, items, badges });
  }
  svg.after(layer);
  let lastState;
  function setMode(next) {
    mode = next === mode ? '' : next;
    lastState = null;
    for (const button of switches.querySelectorAll('[data-cover]'))
      button.setAttribute('aria-pressed',String(button.dataset.cover === mode));
  }
  function update(camera, minimum, view, obscured) {
    const { x, y, z } = camera;
    const alpha = obscured ? 0 : overviewAlpha(z, minimum);
    const key = alpha ? [x, y, z, minimum, view.width, view.height].join('/') : 'off';
    if (lastState === key) return;
    lastState = key;
    layer.style.opacity = alpha.toFixed(3);
    footprints.style.opacity = alpha.toFixed(3);
    const enabled = alpha >= .58;
    if (switches) {
      switches.inert = !enabled;
      switches.style.opacity = alpha.toFixed(3);
      switches.style.pointerEvents = enabled ? '' : 'none';
    }
    layer.setAttribute('aria-hidden', String(!enabled));
    layer.dataset.enabled = String(enabled);
    for (const {root,stages,i,group,tag,name,frames,hint} of models) {
      const item = domainEssays.find(n=>n.id===mode);
      const show = !!item && alpha>0;
      group.style.display = show ? '' : 'none';
      frames.forEach(f=>f.style.display = 'none');
      if (!show) { group.setAttribute('tabindex','-1'); continue; }
      const r=rectOf(root), list=stages.map(rectOf);
      const cx=r.x+r.width/2, gap=list[0].y-r.y-r.height, cy=r.y+r.height+gap/2;
      const factor=Math.min(1.04,(gap*z-4)/26,(r.width*z+4)/122);
      const key = mode === 'layers' ? (i?'50 层':'40 层') :
        mode === 'modules' ? (i?'联合注意力':'视频自注意力') : (i?'音画互读':'文字到视频');
      if (group.dataset.rtStructure!==mode) {
        group.dataset.rtStructure=mode;
        hint.textContent=(i?'H3':'Wan')+' · '+item.name+' · '+item.prompt;
        group.setAttribute('aria-label',hint.textContent);
      }
      group.setAttribute('tabindex',enabled && x+z*cx>0 && x+z*cx<view.width && y+z*cy>0 && y+z*cy<view.height?'0':'-1');
      group.setAttribute('transform',`translate(${cx} ${cy}) scale(${Math.max(.18,factor)/z})`);
      tag.setAttribute('fill',item.tint);
      tag.setAttribute('stroke',item.color);
      if (name.textContent!==key) name.textContent=key;
      name.setAttribute('fill',item.color);
      // Stage coverage is coarser than the exact leaf cut in the workbench.
      const spans = mode==='layers' ? [[2,3,item.color]] : mode==='modules' ?
        [[2,2,item.color],[3,3,item.color]] : [
          [1,5,'#086950'],[0,i?4:2,'#a73d70'],[0,i?4:1,'#0d6179'],...(i?[[1,5,'#7948aa']]:[]),
        ];
      spans.forEach(([a,b,color],j)=>{
        const f=frames[j], u=list[a], v=list[b];
        const pad=(mode==='modalities'?3+j*2.6:6)/z;
        const attrs={x:u.x-pad,y:u.y-pad,width:u.width+2*pad,height:v.y+v.height-u.y+2*pad,
          fill:color,stroke:color,'stroke-width':1.35/z,'stroke-dasharray':(mode==='modules'||j%2)?(5/z)+' '+(3/z):'none'};
        for(const [k,value] of Object.entries(attrs)) f.setAttribute(k,value);
        f.style.display='';
      });
    }
    for (const { center, models, items, badges } of rows) {
      const m = rectOf(center);
      const mid = m.y + m.height / 2;
      const left = rectOf(models[0]);
      const right = rectOf(models[1]);
      const start = [left.x + left.width, m.x + m.width];
      const end = [m.x, right.x];
      const space = Math.min(end[0] - start[0], end[1] - start[1]) * z;
      const portrait = !!view.portrait;
      const tiny = space < 102 || portrait;
      const factor = portrait ? Math.min(.81, (view.width - 34) / 394)
        : tiny ? Math.min(.81, (space - 6) / 94) : Math.min(1.07, (space - 13) / 130);
      for (const { group, c, base, glyph, a, short, line, hit, link, side, i, item } of badges) {
        const show = alpha > 0 && (portrait || space > 34);
        const cx = portrait ? m.x + m.width / 2 + ((side ? 1 : -1) * Math.min(87, view.width / 4) +
          (i - (items.length - 1) / 2) * 99 * factor) / z : (start[side] + end[side]) / 2;
        const dy = (i - (items.length - 1) / 2) * (tiny ? 32 : 41) * factor / z;
        const cy = portrait ? m.y + m.height + (17 * factor + 4) / z : mid + dy;
        const onScreen = enabled && show && x + z * cx > 0 && x + z * cx < view.width &&
          y + z * cy > 0 && y + z * cy < view.height;
        group.setAttribute('tabindex', onScreen ? '0' : '-1');
        group.style.display = link.style.display = show ? '' : 'none';
        if (!show) continue;
        const size = factor / z;
        c.setAttribute('transform', `translate(${cx} ${cy}) scale(${size})`);
        const prev = start[side];
        const next = end[side];
        const gap = next - prev;
        const path=portrait ? `M${cx} ${m.y + m.height} V${cy}` :
          `M${prev} ${mid} C${prev + gap * .15} ${mid} ${prev + gap * .12} ${cy} ${cx} ${cy} S${next - gap * .15} ${mid} ${next} ${mid}`;
        line.setAttribute('d',path);
        hit.setAttribute('d',path);
        line.setAttribute('stroke-width', 1.25 / z);
        const mode = portrait ? 'portrait' : tiny ? 'small' : 'normal';
        if (group.dataset.small !== mode) {
          group.dataset.small = mode;
          short.textContent = !side ? item.name : item.formula.replaceAll(' ', '');
          short.style.display = tiny ? '' : 'none';
          glyph.style.display = a.style.display = tiny ? 'none' : '';
          base.setAttribute('width', tiny ? 94 : 130);
          base.setAttribute('x', tiny ? -47 : -65);
          const h = portrait ? 34 : tiny ? (items.length>1 ? 28 : 36) : 36;
          base.setAttribute('height', h);
          base.setAttribute('y', -h/2);
        }
      }
    }
  }
  return { update, setMode, destroy() { layer.remove(); footprints.remove(); } };
}
