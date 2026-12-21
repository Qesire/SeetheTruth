// Standalone vector in both inspector and publication. Quantitative spans
// are linear inside one gauge. Symbolic axes are labelled, never assigned a
// made-up number of patches, frames or tokens.
const ink='#233f4d', muted='#455e69', gold='#f3c256', edge='#8b560c', teal='#126456', bad='#9b3726';
const text=(x,y,s,color=ink,size=14,anchor='start',weight=540) =>
  `<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}">${s}</text>`;
const rect=(x,y,w,h,c,r=0,attrs='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}" ${attrs}/>`;
const path=(d,c=muted,w=1.3)=>`<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linejoin="round"/>`;
const frame=(h,title,s,kind,at) => `<svg xmlns="http://www.w3.org/2000/svg" class="af-gauge" data-gauge="${kind}" role="img" aria-label="${title}" ${at} viewBox="0 0 320 ${h}" width="320" height="${h}" font-family="system-ui, 'Microsoft YaHei', sans-serif"><title>${title}</title>${s}</svg>`;
const inline = spec => spec.kind==='bundle' ? '组合端口' : spec.label;

function seam(fit,at) {
  const {to,result}=fit;
  const dot=to.endsWith('scores');
  const h=result.axes[dot?0:1][1];
  const k=dot ? result.axes[2][1] : fit.expected.axes[fit.expected.kind==='pairs'?2:0][1];
  const a=dot?'Q':'P', b=dot?'Kᵀ':'V';
  const inner=dot?'128':k;
  const last=dot?k:'128';
  const key=dot?'头内':'键';
  let s=text(10,17,'逐头读取  ·  '+h+' 个头',ink,14,'start',650)+text(310,17,'对齐'+key+'轴 '+inner,edge,14,'end',650);
  // The matching edges are parallel. Their ticks are symbolic, so that
  // variable N never masquerades as a measured token count.
  s+=rect(10,28,139,49,'#dcece9',5)+rect(171,28,139,49,'#e0e9f5',5);
  s+=text(75,48,a,teal,16,'middle',700)+text(75,68,'N × '+inner,ink,15,'middle');
  s+=text(245,48,b,'#24598b',16,'middle',700)+text(245,68,inner+' × '+last,ink,15,'middle');
  for(let j=0;j<4;j++) {
    const y=31+j*11;
    s+=rect(145,y,13,9,gold,1.6,`stroke="${edge}"`)+rect(162,y,13,9,'#ffefc9',1.6,`stroke="${edge}"`);
  }
  s+=path('M76 80v7H244v-7M160 87v7l-3-3m3 3 3-3');
  s+=text(160,113,a+' '+b+'  →  N × '+last+'   /   头',ink,16,'middle',650);
  return frame(122,a+' 与 '+b+' 沿'+key+'轴 '+inner+' 对齐',s,'contract',at);
}

function channels(at) {
  let s=text(10,16,'共享网格 T × H × W',ink,14,'start',650)+text(310,16,'每格 4 通道',muted,13,'end');
  const names=['目标 16','4','首帧 16'], colors=['#176451','#804f0c','#12627b'];
  for(let i=0;i<9;i++) {
    const x=16+i*32, j=i<4?0:i===4?1:2;
    s+=rect(x,29,31,24,colors[j],3)+rect(x+2,54,27,8,gold,1,`stroke="${edge}"`);
    s+=rect(x+2,65,27,8,'#faedcb',1,`stroke="${edge}"`);
  }
  for (const [i,x] of [80,160,240].entries()) s+=text(x,46,names[i],'#fff',14,'middle',630);
  s+=rect(16,75,287,25,ink,5)+text(160,93,'16 + 4 + 16 = 36 通道','#fff',15,'middle',650);
  return frame(109,'目标、掩码、首帧条件在同一网格拼合 36 个通道',s,'concat',at);
}

function banks(a,b,c,trial,status,at) {
  const compares=!!trial;
  const showOut=!compares && c.width!=null;
  const max=Math.max(a.width,b.width,showOut?c.width:0);
  const step=2**Math.max(0,Math.ceil(Math.log2(max/56)));
  const cell=288*step/max;
  const span=d=>288*d/max;
  const good=status==='same';
  let s='';
  function bar(d,y,mode) {
    const w=span(d), x=16, h=mode==='result'?12:10;
    const open=mode==='socket';
    const color=mode==='result'?teal:open?'#fff2d1':gold;
    const base=mode==='result'?'#dcebe7':open?'#d4c198':good?ink:bad;
    let line=rect(x,y,w,h,base,0,`data-span="${mode}" data-features="${d}"`);
    for(let i=0;i<d/step;i++) {
      const dx=Math.min(cell,w-i*cell);
      const pad=Math.min(.68,.12*dx);
      const gap=i%4===0 && i && cell<9 ? 1.12:pad;
      if (dx>gap+pad) line+=rect(x+i*cell+gap,y+(open?0:1),dx-gap-pad,h-1,color,.65);
    }
    return line;
  }
  s+=text(16,17,compares?'试接':'送出',!good?bad:ink,14,'start',650)+text(304,17,inline(a),ink,15,'end',610);
  s+=bar(a.width,26,'source')+bar(b.width,39,'socket');
  s+=text(16,67,'输入槽',muted,14,'start',650)+text(304,67,inline(b),muted,15,'end',610);
  if (a.width!==b.width) {
    const x=16+span(Math.min(a.width,b.width)), end=16+span(Math.max(a.width,b.width));
    s+=path(`M${x} 22v31M${end} 22v31`,bad,1.8);
  }
  if (showOut) {
    s+=bar(c.width,77,'result')+text(16,107,'运算后',teal,14,'start',650)+text(304,107,inline(c),teal,15,'end',610);
  }
  const y=showOut?129:90;
  s+=text(16,y,'每格 '+step+' 维',muted,13)+text(304,y,
    compares? (good?'几何匹配':'规格不同') : '同尺 · 每行或每位置',good?muted:bad,13,'end');
  return frame(y+7,'送出 '+a.label+'，输入要求 '+b.label+(showOut?'，结果 '+c.label:''),s,'width',at);
}

function axes(fit,at) {
  const {trial,actual,expected,result,match}=fit;
  const other=trial?expected:result;
  const items=spec=>spec.axes.length?spec.axes.map(([key,d])=>key+' '+d):[inline(spec)];
  let s='';
  const show=(spec,y,name,color,bg)=>{
    const list=items(spec);
    s+=text(8,y+20,name,color,14,'start',650);
    const w=250/list.length;
    list.forEach((word,i)=>{
      s+=rect(60+i*w,y,w-3,31,bg,4)+text(60+(i+.5)*w-1,y+20,word,color,word.length>6?12:13,'middle',620);
    });
  };
  show(actual,6,trial?'试接':'输入',ink,'#e0eaef');
  const good=match.status==='same';
  show(other,48,trial?'要求':'输出',good?teal:bad,good?'#e0efe9':'#fae6e1');
  return frame(86,actual.label+' → '+other.label,s,'axes',at);
}

export function drawAlignment(fit) {
  const {to,from,trial,actual,expected,result,match}=fit;
  const at=`data-from="${from}" data-to="${to}" data-match="${match.status}"`;
  if (!trial && actual.kind!=='control' && ['scores','crossscores','context','crosscontext'].includes(to)) return seam(fit,at);
  if (!trial && to==='concat') return channels(at);
  if (actual.width && expected.width && (trial || result.width))
    return banks(actual,expected,result,trial,match.status,at);
  return axes(fit,at);
}

// Measure all numeric operands in one scale. A narrower result in a split
// does not imply truncation: the other children read the very same parent.
function splitGauge(view,n) {
  if (!n.slice) return '';
  const peers=view.rows[n.rank];
  const a=view.nodes.get(n.inputs[0]), total=a.spec?.width;
  const unit=2**Math.max(0,Math.ceil(Math.log2(total/56)));
  let s=text(16,15,'#'+a.tick+'   '+total+' 维',ink,14,'start',650)+text(304,15,'每格 '+unit+' 维',muted,13,'end');
  s+=rect(16,24,288,14,ink,0,`data-width-of="${a.id}" data-features="${total}"`);
  let x=16;
  for(const b of peers) {
    const d=b.spec.width, w=288*d/total, selected=b===n;
    const fill=selected?teal:'#d9e7e7', color=selected?'#fff':ink;
    s+=rect(x,44,w,44,fill,0,`data-width-of="${b.id}" data-features="${d}"`);
    s+=text(x+w/2,73,b.label.replace(/^(取出|取|拆出)\s*/,''),color,14,'middle',650);
    s+=text(x+w/2,105,d,selected?teal:ink,14,'middle',650);
    s+=path(`M${x} 21v68`,ink,1.1);
    for(let i=0;i<d/unit;i++) {
      const span=Math.min(unit,d-i*unit)*288/total;
      const left=x+i*unit*288/total, pad=Math.min(.5,span*.1);
      s+=rect(left+pad,25,span-2*pad,12,gold)+rect(left+pad,45,span-2*pad,10,selected?'#91dec9':'#fff2d1');
    }
    x+=w;
  }
  s+=path('M304 21v68',ink,1.1);
  return frame(112,total+' 维沿特征轴拆为 '+peers.map(b=>b.spec.width).join('、'),s,'split','');
}

export function microWidths(view,n) {
  const split=splitGauge(view,n);
  if (split) return split;
  const inputs=n.inputs.map(id=>view.nodes.get(id)).filter(a=>a.spec?.width);
  const outputs=n.spec?.width?[n]:[];
  if (!outputs.length || !inputs.length) return '';
  const list=[...inputs,...outputs];
  const max=Math.max(...list.map(a=>a.spec.width));
  const unit=2**Math.max(0,Math.ceil(Math.log2(max/36)));
  const cell=186*unit/max;
  let s='';
  list.forEach((a,i)=>{
    const y=5+i*22,w=186*a.spec.width/max, out=a===n;
    const name=out?'送出':a.origin?'输入 '+(i+1):'#'+a.tick;
    s+=text(4,y+12,name,muted,13)+text(316,y+12,String(a.spec.width),out?teal:ink,13,'end',650);
    s+=rect(68,y+2,w,11,out?teal:ink,0,`data-width-of="${a.id}" data-features="${a.spec.width}"`);
    for(let j=0;j<a.spec.width/unit;j++) {
      const span=Math.min(cell,w-j*cell);
      const inset=Math.min(.55,span*.12);
      s+=rect(68+j*cell+inset,y+(out?3:4),span-inset*2,8,out?'#97dfcb':gold);
    }
  });
  s+=text(5,list.length*22+19,'同尺比较 · 每格 '+unit+' 维',muted,13);
  return frame(list.length*22+26,'按特征宽度比较 '+inputs.map(a=>a.spec.width).join('、')+' 和 '+n.spec.width,s,'micro','');
}
