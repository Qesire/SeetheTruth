import { escape } from './atlas-figure.js';
import { inks } from './atlas-closures.js';
import { sourceScope } from './atlas-sources.js';
import { strand, wireMarkers } from './atlas-wires.js';
import { moduleAddress } from './atlas-location.js';
import { units } from './atlas-repeats.js';
import { lifeBand } from './atlas-lifespan.js';
import { steps } from './wan-information-flow.js';

// The overview is a projection of one execution tree. Only the central
// chain is a data path. Its arrows have read witnesses in that very tree.
// A bookmark addresses a call (possibly in another layer or prediction).
// Its leader terminates in a dot and never creates a read or a new clock.
const width=808, centre=width/2, box=228, tag=216, height=52, pitch=66;
const base=264, x0=126, right=width-x0;
const ink='#203d50', paper='#faf9f4';
const text=(x,y,s,size=15,color=ink,bold=500,align='middle') =>
  `<text x="${x}" y="${y}" text-anchor="${align}" font-size="${size}" font-weight="${bold}" fill="${color}">${escape(s)}</text>`;
const at=(id,y)=>({id:'stack-'+id,y});
const cy=n=>n.y+n.height/2;

function stages(t) {
  const {leaves,step,layer,spec}=t, wan=t.model==='wan';
  const rows=[],owner=new Map(),nodes=new Map();
  let i=0;
  function row(key,last,op,label,value,kind) {
    const members=[];
    do {
      if (!leaves[i]) throw Error('总览分段越界 '+key);
      members.push(leaves[i++].id);
    } while (members.at(-1)!==last);
    const j=rows.length;
    const y=j<3?52+j*pitch:base+(j-3)*pitch+(j>=(wan?7:6)?14:0);
    const n={...at(key,y),op,label,value,kind,x:centre,width:box,height,members};
    for (const id of members) owner.set(id,n.id);
    nodes.set(n.id,n);
    rows.push(n);
  }
  if (wan) {
    row('input','noise','image','首帧与提示词','确定画幅并采样视频噪声。','reference');
    row('encode','conditioning','conditioning','条件编码','分别编码提示词和首帧。','text');
  } else {
    row('vision','merge','visionPatch','视觉编码 × '+units(t,'vision').length,'把 1152 维图块合为 5120 维。','reference');
    row('language','condition','tokens','图文编码 × '+units(t,'language').length,'填入视觉行后更新图文序列。','text');
  }
  row('entry',wan?'mod':'adaIndex','patch','第 '+(step+1)+' 次预测 · 装配',
    wan?t.expert+'装配 5120 维输入。':'把条件与音画装入同一序列。','reference');
  row('read','params','residual','第 '+(layer+1)+' 层 · N × '+spec.hidden,'读入 r['+layer+'] 与调制量。','layer');
  row('self','afterSelf','prob',(wan?'自注意力':'联合注意力')+' · '+spec.heads+' × '+spec.headDim,
    '合并各头读出后经门控写回。','module');
  if (wan) row('cross','afterCross','crossprob','交叉注意力','让视频读取文字后直接相加。','text');
  row('write','afterFFN','afterFFN',wan?'GELU 前馈':'SwiGLU 前馈','把门控增量写入 r['+(layer+1)+']。','layer');
  const end=leaves.findIndex(n=>n.zone==='decode');
  row('update',leaves[end-1].id,'nextV','读出与采样 × '+spec.calls,
    wan?'用视频速度更新潜变量。':'分别用各自的速度更新音画。','video');
  row('decode',leaves.at(-1).id,wan?'rgb':'delivery',wan?'视频解码':'音画解码',
    wan?'从 16 个潜通道还原 RGB 帧。':'还原 RGB 帧与立体声波形。','video');
  return {rows,owner,nodes};
}

// One selector for the repeated body. Its only state is the clock's layer.
// Ten cells per row give a larger hit area than fifty thin strips.
const dx=18, dy=22, xStart=58;
export function depthIndex(x,y,count) {
  const col=Math.max(0,Math.min(9,Math.round((x-xStart)/dx)));
  const row=Math.max(0,Math.min(Math.ceil(count/10)-1,Math.round(y/dy)));
  return Math.min(count-1,row*10+col);
}

export function bindDepth(drawing,signal,choose) {
  const track=e=>e.target.closest('[data-stack-depth]');
  const count=el=>Number(el.getAttribute('aria-valuemax'));
  const value=el=>Number(el.getAttribute('aria-valuenow'))-1;
  function index(el,event) {
    const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(el.getScreenCTM().inverse());
    return depthIndex(p.x,p.y,count(el));
  }
  function preview(el,i) {
    if (el.dataset.hover===String(i)) return;
    el.dataset.hover=i;
    const svg=el.ownerSVGElement;
    svg.querySelector('[data-depth-caption]').textContent='第 '+(i+1)+' 层';
    const ring=el.querySelector('[data-depth-preview]');
    ring.setAttribute('cx',xStart+i%10*dx);
    ring.setAttribute('cy',Math.floor(i/10)*dy);
    ring.style.visibility=i===value(el)?'hidden':'visible';
  }
  drawing.addEventListener('pointermove',event=>{
    const el=track(event);
    if (el && event.pointerType==='mouse') preview(el,index(el,event));
  },{signal});
  drawing.addEventListener('pointerout',event=>{
    const el=track(event);
    if (el && !el.contains(event.relatedTarget)) preview(el,value(el));
  },{signal});
  drawing.addEventListener('click',event=>{
    const el=track(event);
    if (!el) return;
    const i=index(el,event);
    if (i!==value(el)) choose(i);
  },{signal});
  drawing.addEventListener('keydown',event=>{
    const el=track(event);
    if (!el) return;
    const start=value(el), last=count(el)-1;
    const to={Home:0,End:last,ArrowLeft:start-1,ArrowRight:start+1,
      ArrowDown:start+10,ArrowUp:start-10,PageDown:start+10,PageUp:start-10}[event.key];
    if (to==null) return;
    event.preventDefault();
    const i=Math.min(last,Math.max(0,to));
    if (i!==start) choose(i);
    drawing.querySelector('[data-stack-depth]').focus({preventScroll:true});
  },{signal});
}

function depthDial(t,bottom,interactive) {
  const count=t.spec.layers, {layer}=t, rows=Math.ceil(count/10);
  const y=base+64+(bottom-base-184)/2-(rows-5)*dy/2;
  const xx=i=>xStart+i%10*dx, yy=i=>Math.floor(i/10)*dy;
  const attrs=interactive ? `role="slider" tabindex="0" aria-label="选择主干层" aria-valuemin="1" aria-valuemax="${count}" aria-valuenow="${layer+1}"`:'';
  const ticks=Array.from({length:count},(_,i)=>`M${xx(i)-3.5} ${yy(i)}h7`);
  return `<g data-stack-index="">
    <rect x="18" y="${base-8}" width="216" height="${bottom-base+16}" rx="15" fill="#edf2f7" stroke="#b0c4d8"/>
    ${text(32,base+19,'主干 × '+count,18,ink,700,'start')}
    ${text(220,base+19,'第 '+(layer+1)+' 层',16,inks.layer.color,700,'end').replace('<text ','<text data-depth-caption="" ')}
    ${text(x0,base+41,'结构相同 · 各层参数独立',14,'#435e76')}
    <g data-stack-depth="" transform="translate(0 ${y})" ${attrs}>
      <rect x="24" y="-11" width="204" height="${dy*rows}" rx="8" fill="transparent"/>
      ${Array.from({length:rows},(_,i)=>text(43,i*dy+4,i*10+1,13,'#496078',600,'end')).join('')}
      <path d="${ticks.join('')}" stroke="#aebfcf" stroke-width="8" stroke-linecap="round"/>
      ${layer?`<path d="${ticks.slice(0,layer).join('')}" stroke="#4375a1" stroke-width="8" stroke-linecap="round"/>`:''}
      <circle data-depth-marker="" cx="${xx(layer)}" cy="${yy(layer)}" r="7.5" stroke="#fff" stroke-width="2" fill="#a94e0b"/>
      ${interactive?'<circle data-depth-preview="" r="8" stroke="#994816" stroke-width="1.8" fill="none" visibility="hidden" pointer-events="none"/>':''}
    </g>
    ${text(x0,bottom-7,interactive?'点选刻度定位层号':'已选主干第 '+(layer+1)+' 层',14,'#405c73',550)}
  </g>`;
}

function renderNode(n,interactive,chosen) {
  const {width:w,height:h,label,value,kind,side}=n;
  const {color,tint}=inks[kind], active=chosen?.id===n.id;
  const name=escape(label+' · '+value+' · '+n.location.context+' · '+n.location.area);
  const attrs=interactive ? `role="button" tabindex="0" aria-label="${name}" aria-pressed="false"`:'';
  const shape=side ?
    `M${-w/2} 0H${w/2-11}L${w/2} ${h/2} ${w/2-11} ${h}H${-w/2}l8 ${-h/2}Z` :
    `M${14-w/2} 0h${w-28}q14 0 14 14v${h-28}q0 14 -14 14h${28-w}q-14 0 -14 -14v${28-h}q0 -14 14 -14Z`;
  return `<g data-stack-node="${n.id}" data-at="${n.index}" ${side?'data-bookmark="'+n.parent+'"':''} transform="translate(${n.x} ${n.y})" color="${color}" ${attrs}>
    <title>${name}</title>
    <path data-body="" d="${shape}" ${side===1?'transform="scale(-1 1)"':''} stroke="${color}" stroke-width="${side?1.25:1.7}" fill="${active?color:side?'#fffefa':tint}"/>
    ${text(0,22,label,side?16:18,active?'white':color,700).replace('<text ',label.endsWith('。')?'<text data-action="" ':'<text ')}
    ${text(0,41,value,n.small?12.5:14,active?'white':'#344d57',500).replace('<text ',value.endsWith('。')?'<text data-action="" ':'<text ')}
  </g>`;
}

export function stackMap(tree,{interactive=true,selected,uid='atlas-stack',closures=[],experiment}={}) {
  const {step,layer,clock,spec,records}=tree, wan=tree.model==='wan';
  const {nodes,owner,rows}=stages(tree);
  const anchors=new Map(), paths=[], links=[], bookmarks=[];
  const bottom=nodes.get('stack-write').y+height, H=rows.at(-1).y+height+46;
  const title=(wan?'Wan2.2 · D4':'H3 · FL2VA')+'　执行总览';
  function address(n,k=step,l=layer) {
    const index=clock.indexOf(n.op,k,l), p=clock.at(index);
    if (!p) throw Error('书签缺少执行位置 '+n.op);
    Object.assign(n,{index,step:p.step,layer:p.layer,tick:clock.tickAt(index),row:'stack'});
    n.location=moduleAddress(tree,null,n);
  }
  for (const n of rows) address(n);
  for (let i=1;i<rows.length;i++) {
    const a=rows[i-1],b=rows[i],reads=[];
    for (const id of b.members) for (const from of records.get(id).reads) {
      if (owner.get(from)===a.id) reads.push([from,id]);
    }
    if (!reads.length) throw Error('没有对应读取 '+a.id+' → '+b.id);
    links.push({from:a.id,to:b.id,reads});
    paths.push(strand({from:a.id,to:b.id,path:`M${a.x} ${a.y+a.height+1}V${b.y-1}`,
      attrs:`data-stack-read="${a.id}/${b.id}"`,arrow:` marker-end="url(#${uid}-value)"`,
      interactive,hint:escape(reads.map(r=>r.join(' → ')).join('，'))}));
  }
  function tagAt(key,parent,side,y,op,label,value,kind,options={}) {
    const p=nodes.get('stack-'+parent);
    const n={...at(key,y),x:side<0?x0:right,width:tag,height,kind,op,label,value,
      parent:p.id,side,small:options.small};
    address(n,options.step,options.layer);
    nodes.set(n.id,n);
    const calls=options.calls||[op];
    for (const id of calls) if (n.index===clock.indexOf(op) && records.has(id)) anchors.set(id,n.id);
    bookmarks.push({id:n.id,parent:p.id,op,step:n.step,layer:n.layer,index:n.index,calls});
    const x=centre+side*box/2, start=cy(p)+(options.offset||0);
    const end=n.x-side*n.width/2;
    const path=`M${x} ${start}C${x+side*28} ${start} ${end-side*28} ${cy(n)} ${end} ${cy(n)}`;
    const color=inks[kind].color;
    paths.push(strand({from:p.id,to:n.id,path,kind:'control',color,interactive,dash:'2 4',
      attrs:`data-leader="${n.id}"`,thickness:1.65,hint:escape('位置书签 · '+label),
      marks:`<circle cx="${x}" cy="${start}" r="3.6" fill="${color}" stroke="white" stroke-width="1"/>`}));
  }
  if (wan) {
    const t5=units(tree,'t5');
    tagAt('t5','encode',-1,52,t5[0].id,'UMT5 × '+t5.length,'截取 4096 维有效文字行。','text',{offset:-13});
    tagAt('mask','encode',-1,118,'mask','首帧掩码','用 4 个通道标记已知帧。','reference',{offset:0});
    tagAt('vae','encode',-1,184,'vae0','首帧 VAE','把 16 个潜通道接到掩码后。','reference',{offset:13});
    const split=steps.findIndex(s=>s.expert==='L');
    tagAt('high','entry',1,52,'clock','预测 1–'+split+' · 高噪声','启用第一套主干参数。','module',
      {step:step<split?step:0,offset:-16});
    tagAt('low','entry',1,118,'clock','预测 '+(split+1)+'–'+steps.length+' · 低噪声','切换主干与文字映射。','layer',
      {step:step>=split?step:split,offset:-2});
    tagAt('valid','entry',1,184,'validLength','保留有效行数 M','只读取有效行的键和值。','video',{offset:13});
  } else {
    const taps=tree.leaves.filter(n=>n.parents.includes('language') && n.reads.some(r=>records.get(r).unit?.stack==='vision'));
    for (const [i,tap] of taps.entries()) {
      const from=records.get(tap.reads.find(r=>records.get(r).unit?.stack==='vision'));
      const depth=records.get(tap.reads[0]).unit.index+1;
      tagAt(tap.id,'language',-1,52+pitch*i,tap.id,'视觉 '+(from.unit.index+1)+' → 图文 '+depth,
        '在第 '+depth+' 层后加到视觉行。','reference',{offset:(i-1)*16,calls:[tap.id,from.id]});
    }
    const take=records.get('condition').reads[0], depth=records.get(take).unit.index+1;
    const textLayers=units(tree,'language'),tail=textLayers.slice(depth);
    tagAt('take','language',1,52,take,'图文第 '+depth+' 层 · 读出','把 h['+depth+'] 投影成条件。','text',{offset:-13,calls:['condition',take]});
    if (tail.length) tagAt('tail','language',1,118,tail[0].id,'图文 '+(depth+1)+'–'+textLayers.length+' 层 · 继续','继续计算，条件仍取第 '+depth+' 层。','module',
      {offset:9,calls:[...tail.map(n=>n.id),'finalText']});
    tagAt('prefix','entry',1,184,'reference','关键帧 VAE','把参考行放在视频序列前。','reference');
  }
  tagAt('first','read',1,base,'residual','第 1 层 · 接收输入','用装配结果初始化 r[0]。','layer',{layer:0,offset:-6});
  tagAt('parameters','read',1,(base+bottom-height)/2,'params','读取第 '+(layer+1)+' 层参数。',
    tree.floor.parameterScope,'module',{small:wan,offset:13});
  tagAt('last','write',1,bottom-height,'afterFFN','主干第 '+spec.layers+' 层 · 读出',
    '对 r['+spec.layers+'] 做 '+(wan?'LayerNorm。':'RMSNorm。'),'layer',{layer:spec.layers-1});
  const update=rows.at(-2).y,decode=rows.at(-1).y;
  tagAt('grid','update',-1,update,'grid',wan?'D4 · 5 个网格点':'音画各 50 个网格点',
    wan?'执行 4 次无 CFG 更新。':'设视频偏移为 12，音频为 3。','module');
  tagAt('speed','update',1,update,wan?'vhead':'ahead',wan?'视频速度':'音画速度分头投影',
    wan?'投到 64 维后还原分块。':'读出 96 维视频和 32 维音频。','video');
  tagAt('pixels','decode',-1,decode,wan?'decode0':'decoder0',wan?'视频 VAE':'视频解码 × '+units(tree,'decoder').length,
    wan?'对潜变量做反归一化。':'从 2048 维特征还原像素。','video');
  if (!wan) tagAt('sound','decode',1,decode,'amp0','音频上采样 × '+units(tree,'amp').length+' 级','以 '+records.get('amp').value+' 还原波形。','audio');
  else tagAt('rgb','decode',1,decode,'decode24','还原画面','交付解码后的 RGB 帧。','video');
  function locate(n) {
    const id=n.group?n.children[0]:n.id;
    return nodes.get(anchors.get(id) || owner.get(id));
  }
  const chosen=selected && locate(records.get(selected));
  // Put compressed endpoints beside the central stages, never on a
  // bookmark. The stage interval includes hidden layers and predictions.
  const bands=rows.map(n=>({n,lo:Math.min(...n.members.map(k=>records.get(k).first)),
    hi:Math.max(...n.members.map(k=>records.get(k).last))}));
  const life={x:centre+box/2+14,breaks:[],locate(p) {
    const {n,lo,hi}=bands.find(b=>b.hi>=p.index);
    const r=hi===lo ? .5 : Math.max(0,(p.index-lo)/(hi-lo));
    return {y:cy(n)+(r-.5)*(n.height-16),hidden:true};
  }};
  const view={kind:'stack',rows,nodes,owner,links,bookmarks,locate,life};
  const desc='中间自上而下显示主要数据通路，箭头表示实际读取。侧边虚线连接位置书签，不表示读取或耗时。主干只画一次，每层独立执行并写回残差。';
  const meta=interactive?'':'<metadata>'+escape(JSON.stringify({
    projection:'stack',model:tree.model,step,layer,selected,fusedQKV:tree.fused,reference:sourceScope(tree),
    parameterScope:tree.floor.parameterScope,layers:spec.layers,predictions:spec.calls,logicalLength:clock.total,
    stages:rows,links,bookmarks,closures:closures.map(c=>c.key),experiment:experiment?.edit.id,
  }))+'</metadata>';
  view.svg=`<svg xmlns="http://www.w3.org/2000/svg" data-figure="stack" role="group" aria-label="${title}" viewBox="0 0 ${width} ${H}" width="${width}" height="${H}" font-family="system-ui, 'Microsoft YaHei', sans-serif">
    <title>${title}</title><desc>${desc}</desc>${meta}<defs>${wireMarkers(uid)}</defs>
    ${interactive?'':`<rect width="100%" height="100%" fill="${paper}"/>`}
    ${text(18,30,title,20,ink,700,'start')}
    ${text(width-18,29,'预测 '+(step+1)+' / '+spec.calls+'　·　主干 '+(layer+1)+' / '+spec.layers,16,ink,600,'end')}
    <rect x="258" y="${base-13}" width="292" height="${bottom-base+26}" rx="23" fill="#eaf1f9" fill-opacity=".6" stroke="#789bbd" stroke-width="1.4" stroke-dasharray="8 4"/>
    <path d="M234 ${(base+bottom)/2}h24" fill="none" stroke="#658eb5" stroke-width="1.7" stroke-dasharray="3 3"/>
    ${depthDial(tree,bottom,interactive)}
    <g data-fields="">${closures.map(c=>stackField(view,c)).join('')}</g>
    ${paths.join('')}
    ${Array.from(nodes.values(),n=>renderNode(n,interactive,chosen)).join('')}
    ${!interactive && selected?lifeBand(tree,view,records.get(selected)):''}
    ${text(centre,H-15,interactive?'↓ 数据读取　　 ··· 位置书签　　 点书签查看原操作':'↓ 数据读取　　 ··· 位置书签　　 同构主干按层依次执行',14,'#405864',550)}
  </svg>`;
  return view;
}

// At this scale retain a tick for every intersected stage. The detailed
// boundary and port-level cuts reappear on the next zoom levels.
export function stackField(view,c) {
  const key=c.axis==='role'?c.key:c.axis;
  const slot=c.secondary?6:['layer','module','text','reference','audio','video'].indexOf(key);
  const x=centre-box/2-6-slot*3.4;
  const path=view.rows.filter(n=>n.members.some(id=>c.members.has(id))).map(n=>`M${x} ${n.y+6}v${n.height-12}`).join('');
  return path?`<path d="${path}" fill="none" stroke="${c.color}" stroke-width="2.4" stroke-linecap="round" stroke-dasharray="${c.dash||'none'}"/>`:'';
}
