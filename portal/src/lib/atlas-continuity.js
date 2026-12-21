import { inks } from './atlas-closures.js';
import { escape } from './atlas-figure.js';
import { sourceScope } from './atlas-sources.js';
import { spineMarks, strand } from './atlas-wires.js';
import { lifeBand } from './atlas-lifespan.js';

// A wider window of the SAME clock. The horizontal bus is a shared read of
// the previous version. A vertical column preserves row identity, not value.
export function continuityWindow(tree, { interactive = true, closures = [], experiment, selected:operation } = {}) {
  const { layer, step, spec, clock } = tree;
  const wan = tree.model === 'wan';
  const last = step+1 === spec.calls;
  const start = Math.min(Math.max(0, layer-1), spec.layers-3);
  const end = start+2;
  const columns = wan ? ['text','video'] : ['text','reference','audio','video'];
  const key = { text:'C', reference:'R', audio:'A', video:'V' };
  const titles = { text: wan ? '文字' : '图文', reference:'关键帧', audio:'音频', video:'视频' };
  const width = wan ? 494 : 582;
  const gutter = 163, unit = 7, contextUnit=9;
  const sections=[];
  const stamps = [];
  const pitch = (width-106) / columns.length;
  const x = r => 98 + (columns.indexOf(r)+.5)*pitch;
  const w = Math.min(148,pitch-24);
  const selected = new Set(closures.map(c => c.axis === 'role' ? c.key : c.axis));
  const nodes = new Map(), index = new Map();
  const fields = [], paths = [], labels = [], links=[];
  const text = (x,y,s,color='#33484c',size=16,bold=500) =>
    `<text x="${x}" y="${y}" text-anchor="middle" fill="${color}" font-size="${size}" font-weight="${bold}">${escape(s)}</text>`;
  const line = (d,color='#809490',thickness=1.65) => paths.push(
    `<path d="${d}" fill="none" stroke="${color}" stroke-width="${thickness}" stroke-linecap="round" stroke-linejoin="round"/>`);
  function region(kind,x,y,b,h,focus=false,scope=kind) {
    if (!interactive && !selected.has(kind)) return;
    const ink = inks[kind];
    fields.push(`<rect data-band="${kind}" data-scope-key="${scope}" x="${x}" y="${y}" width="${b}" height="${h}" rx="${kind==='module'?14:19}"
      fill="${ink.color}" fill-opacity="${focus?.073:.031}" stroke="${ink.color}" stroke-opacity="${focus?.95:.64}" stroke-width="${focus?2.7:1.45}" stroke-dasharray="${ink.dash||'none'}"/>`);
  }
  function mark(row, role, label, op, y, l=layer, k=step, field=role, customX, customWidth) {
    const id = row+'-'+role;
    const ink=inks[role];
    const px=customX ?? x(role), pw=customWidth ?? w;
    const small = role === 'module' || role === 'layer';
    const h = small ? 26 : 32;
    const n = { id, role, op, step:k, layer:l, field, index:clock.indexOf(op,k,l), tick:clock.tickOf(op,k,l),
      row, x:px+gutter, y:y-h/2, height:h, width:pw };
    if (n.index < 0 || nodes.has(id)) throw Error('跨层图缺少操作 ' + id);
    nodes.set(id,n);
    if (!index.has(row)) index.set(row,[]);
    index.get(row).push(n);
    const record = tree.records.get(op);
    const stamp = record.zone === 'request' ? '请求条件' : record.zone === 'decode' ? '末步后' :
      '预测 '+(k+1)+(record.zone === 'block' ? ' · 第 '+(l+1)+' 层' : '');
    n.at=n.tick+record.offset;
    // A lane carries a value version. Keep the identifier beside its verb
    // so the same row can be followed through a write and the next read.
    const action=label+'。';
    n.action=action;
    const name = stamp+' · '+(titles[role] || ink.name)+' · '+action+record.label+' · 序号 '+(n.index+1);
    const attrs = interactive ? `tabindex="0" role="button" aria-pressed="false" aria-label="${escape(name)}"` : '';
    const snapshot = stamps.at(-1);
    if (snapshot?.y === y) n.snapshotTick = snapshot.at;
    labels.push(`<g data-journey="${id}" data-index="${n.index}" data-at="${n.at}" ${n.snapshotTick == null ? '' : `data-tick="${n.snapshotTick}"`} color="${ink.color}" ${attrs}><title>${escape(name)}</title>` +
      `<rect x="${px-pw/2}" y="${n.y}" width="${pw}" height="${h}" rx="${small ? 10 : 14}" fill="#fffefa" stroke="${ink.color}" stroke-width="1.45"/>` +
      text(px,y+5,action,ink.color,small?13:15,630).replace('<text ','<text data-action="" ') + '</g>');
  }
  function connect(from,to,role,path,{rail,attrs='',tail=true,...opts}={}) {
    links.push({from,to,role});
    const color=inks[role].color;
    let marks='';
    if(rail && rail.end-rail.start>=82) {
      attrs+=` data-rail="${rail.x} ${rail.start} ${rail.end}"`;
      if(tail) marks=spineMarks(rail,role,color);
    }
    paths.push(strand({from,to,kind:role,color,dash:'',path,interactive,marks,attrs,...opts}));
  }
  function arrow(r,y,to,from,id) {
    if (to-y<5) return;
    connect(from,id,r,`M${x(r)} ${y}V${to}m-3.4 -4.5 3.4 4.5 3.4 -4.5`,
      {rail:{x:x(r),start:y,end:to}});
  }
  const flow = new Map(), previous = new Map();
  function descend(role,to,row) {
    const id=row+'-'+role;
    if (flow.has(role)) arrow(role,flow.get(role),to-18,previous.get(role),id);
    flow.set(role,to+16);
    previous.set(role,id);
  }
  const title = (wan ? 'Wan2.2' : 'H3')+' · 预测 '+(step+1)+' / '+spec.calls+' · '+(wan ? '视频与文字' : '音画联合');
  labels.push(text((width-gutter)/2,23,title,'#243d46',19,650));
  labels.push(text((width-gutter)/2,46,'主干按 τ 等距 · 两端各组内按源码顺序错开 · 同列保留行地址','#47595f',15));
  const join = (a, ay, b, by, role, from='origin-'+role, to='input-video') =>
    connect(from,to,role,`M${a} ${ay}v6H${b}V${by-2}m-3.4 -4.5 3.4 4.5 3.4 -4.5`,
      {rail:{x:b,start:ay+6,end:by-2}});
  const originY = 103;
  let y = originY + 54;
  // The context bands deliberately use the individual instruction order,
  // not the coarser writeback axis. Each band has its own baseline: no
  // elapsed distance is implied across the gaps separating these sections.
  function context(name,ops,k=step) {
    const indices=ops.map(id=>clock.indexOf(id,k,0));
    const lo=Math.min(...indices), hi=Math.max(...indices), baseline=y;
    const at=id=>baseline+(clock.indexOf(id,k,0)-lo)*contextUnit;
    const bottom=baseline+(hi-lo)*contextUnit;
    sections.push({name,lo,hi,baseline,bottom,unit:contextUnit});
    const sx=-11;
    line(`M${sx} ${baseline-14}V${bottom+14}`,'#899ba0',1.35);
    for (let i=lo;i<=hi;i++) {
      const big=indices.includes(i);
      line(`M${sx-(big?5:2)} ${baseline+(i-lo)*contextUnit}h${big?10:4}`,big?'#435863':'#93a4ab',big?1.8:1);
    }
    const caption=lo===hi?'#'+(lo+1):'#'+(lo+1)+'–'+(hi+1);
    labels.push(text(-84,(baseline+bottom)/2+5,caption,'#445a68',14));
    return {at,bottom};
  }
  // Keep the stored conditioning value distinct from the transformed row
  // that enters this block. Only the former can feed the next call.
  const inputOps = { text:wan?'text':'refined',video:wan?'patch':'video',audio:'audio',reference:'video' };
  const saved = { text:wan?'t526':'condition',reference:wan?'conditioning':'reference' };
  const incoming = (role, initial) => step ? (role === 'audio'?'nextA':'nextV') : initial;
  const initialStep = Math.max(0,step-1);
  const initialLayer = step ? spec.layers-1 : 0;
  const split = r => x('video') + (r === 'video' ? 46 : -46);
  const fixedX = r => wan && r === 'reference' ? split(r) : x(r);
  const fixedWidth = r => wan && r === 'reference' ? 78 : w;
  const storage = ['text','reference'];
  const entryBand=context('entry',[...columns.map(r=>inputOps[r]),'patch']);
  for (const r of storage) {
    mark('origin',r,r==='text'?(wan?'留存有效文字':'取 h[50]'):(wan?'存首帧':'存参考行'),saved[r],originY,layer,step,r,fixedX(r),fixedWidth(r));
    if (wan && r==='reference') region(r,split(r)-44,originY-21,88,42);
  }
  for (const role of columns) {
    labels.push(text(x(role),73,titles[role]+' '+key[role],inks[role].color,16,650));
    const audio = role === 'audio';
    const splitVideo = wan && role === 'video';
    const target = role === 'video' || audio;
    if (target) {
      const initial = wan ? 'noise' : audio ? 'arows' : 'vrows';
      const op = incoming(role,initial);
      const state = (audio?'xₐ':'xᵥ')+'['+step+']';
      mark('origin',role,'取'+state,op,originY,initialLayer,initialStep,role,splitVideo?split(role):x(role),splitVideo?78:w);
    }
    const ry=entryBand.at(inputOps[role]);
    if (splitVideo) {
      join(split('reference'), originY+16, x(role)-17, ry-16, 'reference');
      join(split(role), originY+16, x(role)+17, ry-16, role);
    } else arrow(role,originY+16,ry-16,'origin-'+role,'input-'+role);
    const entry = role==='text' ? (wan ? '映射文字行' : '精炼图文') : splitVideo ? '拼接再卷积' : '投影各行';
    mark('input',role,entry,inputOps[role],ry);
    flow.set(role,ry+16);
    previous.set(role,'input-'+role);
  }
  labels.push(text(50,originY+5,'已备',inks.layer.color,15));
  region('module',98,y-21,width-113,entryBand.bottom-y+42,false,'pack');
  mark('entry','module','装配各行','patch',entryBand.at('patch'),layer,step,'pack',51,78);
  y=entryBand.bottom+60;
  const textRail = x('text')-w/2-11;
  function distributeText(ry,row) {
    const to = x('text')-w/2-1;
    connect('input-text',row+'-text','text',`M${x('text')} ${flow.get('text')}v7H${textRail}V${ry}H${to}m-4-3 4 3-4 3`,
      {rail:{x:textRail,start:flow.get('text')+7,end:ry},tail:row===(end+1<spec.layers?'tail':'block'+end+'-cross')});
  }
  // A summary interval can be entered at either end through the operation
  // clock. Its role lanes do not assert an all-to-all read inside each row.
  function compact(a,b) {
    if (a>b) return;
    const before = b<start;
    const row = before ? 'before' : 'tail';
    const l = before ? b : a;
    labels.push(text(50,y-2,'主干层',inks.layer.color,14),text(50,y+15,a===b?String(a+1):(a+1)+'–'+(b+1),inks.layer.color,14));
    region('layer',9,y-23,width-18,46);
    for (const role of columns) {
      const isText=wan && role==='text';
      if (isText) distributeText(y,row);
      else descend(role,y,row);
      mark(row,role,isText?'读取原文字':'写'+key[role]+'['+(b+1)+']',isText?'crossk':'afterFFN',y,isText?l:b);
    }
    y += 60;
  }
  compact(0,start-1);
  const baseY = y, baseTick = clock.tickOf('residual',step,start);
  const rowAt = tick => baseY + (tick-baseTick)*unit;
  const eventY=(op,l)=>rowAt(clock.tickOf(op,step,l)+tree.records.get(op).offset);
  for(let l=start;l<=end;l++) {
    const name = 'block'+l;
    const firstY = rowAt(clock.tickOf('afterSelf',step,l));
    y = rowAt(clock.tickOf('afterFFN',step,l));
    region('layer',6,firstY-54,width-12,y-firstY+81,l===layer,l===layer?'main':'neighbor');
    const top=eventY('residual',l);
    mark(name,'layer','进'+(l+1)+'层','residual',top,l,step,'main',-116,81);
    line(`M-73 ${top}h5V${y}h-5`,l===layer?inks.layer.color:'#95a9b6',l===layer?2.2:1.3);
    const bands = wan ? ['attention','cross','ffn'] : ['attention','ffn'];
    for (const mod of bands) {
      const self = mod==='attention', joint = !wan && self, cross = mod==='cross';
      const event = cross ? 'afterCross' : self ? 'afterSelf' : 'afterFFN';
      const at = clock.tickOf(event,step,l), ry = rowAt(at);
      stamps.push({ at, y:ry });
      const label = cross?'读取文字':self?(wan?'分配权重':'联合读取'):'调节增量';
      const left = wan ? x('video') - pitch/2 + 3 : 98;
      const action=cross?'crosscontext':self?'prob':'ffgate';
      const actionY=eventY(action,l);
      const topY=joint?actionY-7:ry-21;
      region('module',left,topY,width-15-left,ry+21-topY,false,mod);
      if (cross) region('module',98,eventY('crossv',l)-21,pitch-8,42,false,mod);
      mark(name+'-'+mod,'module',label,action,actionY,l,step,mod,51,78);
      if (joint) {
        const lineY = actionY;
        // The common read fans out to each write. No order between columns.
        for(const role of columns) connect(name+'-'+mod+'-module',name+'-'+mod+'-'+role,'module',
          `M90 ${lineY}H${x(role)}V${ry-18}m-3.4 -4.5 3.4 4.5 3.4 -4.5`,{thickness:2.1});
        for(const role of columns) paths.push(`<circle cx="${x(role)}" cy="${lineY}" r="3.2" fill="${inks.module.color}"/>`);
      }
      for (const role of columns) {
        if (wan && role==='text' && !cross) continue;
        const inputText = wan && role==='text';
        const op = inputText ? 'crossv' : event;
        const value = inputText ? '取 Kₜ, Vₜ' : '写'+key[role]+(self?'′':cross?'″':'['+(l+1)+']');
        const roleY=eventY(op,l);
        if (inputText) distributeText(roleY,name+'-'+mod);
        else descend(role,ry,name+'-'+mod);
        mark(name+'-'+mod,role,value,op,roleY,l);
      }
      if (cross) {
        const a = x('text')+w/2, b = x('video')-w/2-2;
        const valueY=eventY('crossv',l);
        connect(name+'-cross-text',name+'-cross-video','text',`M${a} ${valueY}C${a+19} ${valueY} ${b-19} ${ry} ${b} ${ry}m-6-4 6 4-6 4`);
      }
    }
  }
  // Only the three enlarged layers share this metric. The rows beyond the
  // slashes are context (saved inputs, folded ranges and handoff), not ticks.
  const stem = -11;
  labels.push('<g data-clock-axis="">');
  paths.push('<g data-clock-axis="">');
  labels.push(text(-33,baseY-45,'τ ↓','#465d68',15,650));
  line(`M${stem} ${baseY-19}V${y+19}`,'#899ba0',1.35);
  for (const cut of [baseY-28,y+28]) line(`M${stem-6} ${cut}l12-9m-12 18 12-9`,'#435863',2.25);
  for (let tick=baseTick;tick<=stamps.at(-1).at;tick++) {
    const major = stamps.some(s=>s.at===tick);
    line(`M${stem-(major?5:2)} ${rowAt(tick)}h${major?10:4}`,major?'#435863':'#93a4ab',major?1.8:1);
    if (major) labels.push(text(-39,rowAt(tick)+5,tick+1,'#405862',14));
  }
  labels.push('</g>');
  paths.push('</g>');
  y += 63;
  compact(end+1,spec.layers-1);
  const headBand=context('head',wan?['final','vout']:['final','vout','aout','targetV']);
  region('module',wan?x('video')-pitch/2+3:98,y-21,wan?pitch-10:width-113,headBand.bottom-y+42,false,'head');
  mark('head','module','读出速度','final',y,spec.layers-1,step,'head',51,78);
  for (const role of columns) {
    const condition = storage.includes(role);
    if (wan && condition) {
      labels.push(text(x(role),y+5,'文字只读',inks.text.color,16));
      continue;
    }
    const op = role==='text' ? 'final' : role==='reference'?'targetV':role==='audio'?'aout':'vout';
    const finish = condition ? '停止写回' : '读出速度';
    const ry=headBand.at(op);
    descend(role,ry,'head');
    mark('head',role,finish,op,ry,spec.layers-1);
    if (condition) line(`M${x(role)} ${ry+16}v7m-5 0h10`,inks[role].color);
  }
  y=headBand.bottom+54;
  const updateBand=context('update',wan?['nextV']:['nextV','nextA']);
  const samplerX = x(wan?'video':'audio')-pitch/2+4;
  region('module',samplerX,y-21,width-15-samplerX,updateBand.bottom-y+42,false,'sampler');
  mark('update','module','更新目标','nextV',y,spec.layers-1,step,'sampler',51,78);
  for (const role of columns) {
    const target = !storage.includes(role);
    const op=role==='audio'?'nextA':'nextV';
    const ry=target?updateBand.at(op):y;
    if (target) {
      descend(role,ry,'update');
      mark('update',role,'写'+(role==='audio'?'xₐ':'xᵥ')+'['+(step+1)+']',op,ry,spec.layers-1);
      const rail=x(role)+pitch/2-6;
      const startX=wan?split(role)+39:x(role)+w/2;
      const endX=x(role)+w/2+1;
      connect('origin-'+role,'update-'+role,role,`M${startX} ${originY}H${rail}V${ry}H${endX}m4 -3-4 3 4 3`,
        {rail:{x:rail,start:originY,end:ry},attrs:`data-carry="${role}"`,hint:titles[role]+'原值绕过主干，与速度一起用于本轮更新'});
    } else {
      labels.push(text(x(role),y+5,last?'到此结束':'另取原值',inks[role].color,15));
    }
    region(role,x(role)-pitch/2+4,originY-22,pitch-8,ry-originY+(target?44:-6));
  }
  y=updateBand.bottom+59;
  const nextStep=last?step:step+1;
  const nextOps=last?(wan?['decode0']:['unpack','mono']):(wan?['concat','padText']:['video','audio','embed']);
  const nextBand=context(last?'decode':'next',nextOps,nextStep);
  labels.push(text(50,y+5,last?'解码':'下一轮',inks.layer.color,15));
  for (const role of columns) {
    if (storage.includes(role)) continue;
    const op = last ? role==='video'?(wan?'decode0':'unpack'):'mono' : wan?'concat':inputOps[role];
    const px = wan && !last ? split(role) : x(role);
    const ry=nextBand.at(op);
    if (px===x(role)) descend(role,ry,'continue');
    else join(x(role),flow.get(role),px,ry-16,role,'update-'+role,'continue-'+role);
    mark('continue',role,last?(role==='audio'?'拆声道':'还原网格'):'读新值',op,ry,
      last?spec.layers-1:0,last?step:step+1,role,px,wan&&!last?78:w);
  }
  if (!last) for (const role of storage) {
    const px = fixedX(role), pw = fixedWidth(role);
    const rail = x(wan && role === 'reference' ? 'video' : role) - pitch/2 + 7;
    const enter = px - pw/2 - 1;
    const op = role==='text' ? (wan?'padText':'embed') : (wan?'concat':'video');
    const ry=nextBand.at(op);
    // A dashed line goes around the trunk. The filled row at its side can
    // change in every block without overwriting this saved input.
    connect('origin-'+role,'continue-'+role,role,`M${enter} ${originY}H${rail}V${ry}H${enter}m-4-3 4 3-4 3`,
      {rail:{x:rail,start:originY,end:ry},attrs:`data-reuse="${role}"`,dash:'5 4'});
    mark('continue',role,role==='text'?'重读条件':wan?'读首帧':'重读条件',op,ry,0,step+1,role,px,pw);
  }
  y=nextBand.bottom;
  const note = last ? '速度与旧值汇合 · 末次更新后直接解码' :
    wan ? '虚线复用文字和首帧 · 右侧实线保留旧值' : '虚线复用条件 · 目标列右侧的实线把旧值送到更新口';
  labels.push(text((width-gutter)/2,y+51,note,'#526364',15));
  const height = y+70;
  const metadata = interactive ? '' : '<metadata>'+escape(JSON.stringify({
    projection:'continuity', model:tree.model, step, layer, start, end, logicalLength:clock.total,
    timeline:{ unit, ticks:stamps, tickCount:clock.tickCount, sections },reference:sourceScope(tree),
    experiment:experiment && { id:experiment.edit.id, scope:experiment.scope, evidence:experiment.current.evidence, shape:experiment.shape },
    operations:[...nodes.values()].map(n=>({...n,lecture:tree.records.get(n.op).lecture.href})),
    closures:closures.map(c=>({...c,members:[...c.members]})),
  }))+'</metadata>';
  // # bands use individual call indices. Only the central three layers
  // have a continuous tick scale. Keep other endpoints hollow at the
  // folded interval, without extrapolating either ruler across a break.
  const low=clock.indexOf('residual',step,start),high=clock.indexOf('afterFFN',step,end);
  const visible=new Set([...nodes.values()].map(n=>n.index));
  const life={x:gutter,until:sections.at(-1).hi,breaks:[{y:baseY-28},{y:stamps.at(-1).y+28}],locate(p) {
    const i=p.index,hidden=!visible.has(i);
    if(i>=low && i<=high) return {y:rowAt(clock.tickAt(i)+tree.records.get(p.id).offset),hidden};
    const band=sections.find(s=>i>=s.lo && i<=s.hi);
    if(band) return {y:band.baseline+(i-band.lo)*band.unit,hidden};
    if(i<sections[0].lo) return {y:originY,hidden};
    if(i<low) return {y:baseY-(start?60:31),hidden:true};
    if(i<sections[1].lo) return {y:stamps.at(-1).y+(end+1<spec.layers?63:32),hidden:true};
    const next=sections.findIndex(s=>s.lo>i);
    return {y:next<0?sections.at(-1).bottom+12:(sections[next-1].bottom+sections[next].baseline)/2,hidden:true};
  }};
  const view={kind:'continuity',nodes,links,gutter,locate,start,end,life,scale:{unit,ticks:stamps,sections}};
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" data-tick-unit="${unit}" data-sequence-unit="${contextUnit}" data-figure="continuity" viewBox="0 0 ${width+gutter} ${height}" width="${width+gutter}" height="${height}" font-family="system-ui, sans-serif" role="group" aria-label="跨层、跨模块和跨模态的状态延续">
    <title>${escape(title)}</title><desc>已备项在该轮开始前存在。主干按 τ 等距。标 # 的各段内，序号按执行顺序等距排列，各段间距不代表耗时。箭头指向接收者。C 是文字或图文条件，R 是参考，A 是音频，V 是视频。方括号表示完成的层数或预测数。</desc>${metadata}${interactive?'':`<rect width="100%" height="100%" fill="#faf9f3"/>`}
    <g transform="translate(${gutter} 0)">${fields.join('')}${paths.join('')}${labels.join('')}</g>
    ${!interactive && operation?lifeBand(tree,view,tree.records.get(operation)):''}</svg>`;
  function locate(n, preferred) {
    const op = n.group ? tree.records.get(n.children[0]) : n;
    const target = op.id;
    if (target === 'residual') return index.get('block'+layer)[0];
    if (target === 'patch' && (!wan || preferred === 'pack')) return nodes.get('entry-module');
    let row = 'input';
    if (op.jump) {
      const i = op.jump.index;
      if (op.jump.unit === 'step') row = i < step ? 'origin' : 'continue';
      else row = i < start ? 'before' : i > end ? 'tail' : 'block'+i+'-ffn';
    } else if (op.zone === 'request') row = 'origin';
    else if (op.zone === 'block') row = 'block'+layer+'-'+(op.parents.includes('write')?'ffn':op.parents.includes('cross')?'cross':'attention');
    else if (op.zone === 'output') row = target.startsWith('next')?'update':'head';
    else if (op.zone === 'decode') row = 'continue';
    const items = index.get(row);
    const exact = items.filter(i=>i.op===target);
    const options = exact.length?exact:items;
    const has = (...ids) => ids.some(id => target===id || op.parents.includes(id));
    const primary = has('sound','anoise','arows','ahead','nextA','stereo','sampleRate')?'audio'
      : has('prompt','language','visionPatch','vision','merge','t5','condition','padText','textUp','text','embed','refine','refined','crossk','crossv')?'text'
      : has('mask','vae','image','pad','reference','refNoise')?'reference'
      : preferred || 'video';
    return options.find(i=>i.role===primary) || options.find(i=>i.role==='video') || options[0];
  }
  return { ...view,svg };
}
