import { inks } from './atlas-closures.js';

// Geometric views of verified experiment records. The toy H3 query contains
// three source groups (no reference row). A Wan cell reduces only the final
// feature axis of that row, never across heads, layers or different runs.
const stages = [
  ['residual','入口','attention_input'],
  ['norm','归一化','norm1'],
  ['afterSelf','自注意力后','after_self'],
  ['afterCross','文字写回后','after_cross'],
  ['afterFFN','前馈写回后','after_ffn'],
];
const vertices = [[84,22],[17,138],[151,138]];
const roles = ['context','audio','video'];

export function experimentShape(result) {
  if (result.padding) return result.padding;
  if (result.demo) {
    const point = ({ shares }) => {
      const p = roles.map(m=>shares[m]);
      if (p.some(v=>!Number.isFinite(v) || v<0) || Math.abs(p.reduce((a,b)=>a+b)-1)>1e-10)
        throw Error('份额不在概率单纯形上');
      return { p, xy: [0,1].map(j => p.reduce((s,v,i) => s+v*vertices[i][j],0)) };
    };
    return { kind:'simplex', roles, before:point(result.demo.dense), after:point(result.demo.current) };
  }
  const rows = stages.map(([id,label,key])=>{
    const probe=result.probes.get(key);
    if (!probe || probe.shape.join('/')!=='1/1/8/6' || probe.deltas.length!==48) throw Error('教学块行维度不符 '+key);
    const values=Array.from({length:8},(_,i)=>Math.max(...probe.deltas.slice(i*6,i*6+6).map(Math.abs)));
    return { id, label, key, values };
  });
  return { kind:'rows', rows };
}

const muted='#465959';
const text = (x,y,label,fill=muted,size=12,anchor='middle') =>
  `<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" text-anchor="${anchor}">${label}</text>`;
const line = (d, stroke, width=1.3) => `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${width}"/>`;
const percent = p => (100*p).toFixed(1)+'%';

function simplex(shape) {
  const [x,y]=shape.before.xy, [u,v]=shape.after.xy;
  const colors=[inks.text.color,inks.audio.color,inks.video.color];
  let body=`<path d="M84 22L17 138H151Z" fill="#f2f4ee" stroke="#93a79f"/>`;
  for (const t of [.25,.5,.75]) {
    const interp = (a,b)=>a.map((n,j)=>n+(b[j]-n)*t).join(' ');
    for (let i=0;i<3;i++) {
      const a=vertices[i];
      body+=line('M'+interp(a,vertices[(i+1)%3])+'L'+interp(a,vertices[(i+2)%3]),'#c7d6d0',.75);
    }
  }
  body+=text(84,15,'图文',colors[0])+text(18,156,'音频',colors[1])+text(150,156,'视频',colors[2]);
  body+=line(`M${x} ${y}L${u} ${v}`,'#334845',2);
  const marks = (a,b,c,d) => `<circle cx="${a}" cy="${b}" r="4.3" fill="#fff" stroke="#23443c" stroke-width="2.2"/>
    <rect x="${c-4.5}" y="${d-4.5}" width="9" height="9" fill="#b34a19" stroke="white"/>`;
  body+=marks(x,y,u,v) + marks(188,20,248,20)+text(209,24,'原值')+text(270,24,'删键');
  for (const [i,title] of ['图文','音频','视频'].entries()) {
    const y=47+i*39;
    body+=text(182,y,title,colors[i],12,'start') +
      text(204,y+17,percent(shape.before.p[i])) + text(232,y+17,'→') + text(264,y+17,percent(shape.after.p[i]),colors[i]);
  }
  return body;
}
const palette=['#f5f5ee','#c3e3dc','#72baae','#247e73','#124a4a'];
const bin = v => v<=1e-12?0:v<.01?1:v<.1?2:v<1?3:4;
function rowMap(shape, selected) {
  let body=text(34,14,'视频行');
  for(let i=0;i<8;i++) body+=text(85+i*26,14,i+1);
  for (const [i,row] of shape.rows.entries()) {
    const y=21+21*i;
    const active = row.id===selected;
    if (active) body+=`<rect x="1" y="${y-1.5}" width="281" height="21" rx="4" fill="none" stroke="#8e4b10" stroke-width="1.7"/>`;
    body+=text(66,y+13,row.label,active?'#9d481a':muted,12,'end');
    for (const [j,v] of row.values.entries()) body+=`<rect x="${74+j*26}" y="${y}" width="23" height="18" rx="3"
      fill="${palette[bin(v)]}" stroke="#a8c3ba" stroke-width=".5"><title>${row.label} · 第 ${j+1} 行 · ${v.toPrecision(5)}</title></rect>`;
  }
  ['≤10⁻¹²','&lt;0.01','&lt;0.1','&lt;1','≥1'].forEach((s,i)=>{
    const x=12+i*57;
    body+=`<rect x="${x}" y="135" width="36" height="8" fill="${palette[i]}" stroke="#a8c3ba" stroke-width=".5"/>`+text(x+18,157,s,muted,11);
  });
  return body;
}

function paddingMap({m,n,rows}) {
  const dark='#126456', ochre='#924317';
  const digits=x=>String(Number(x.toFixed(3)));
  let s=text(7,13,'Q')+text(80,13,'K 与 V · '+m+' 行有效',dark)+
    text(178,13,'原读出')+text(255,13,'补零后',ochre);
  for(let i=0;i<n;i++) {
    const y=19+i*15;
    s+=text(7,y+11,i+1);
    for(let j=0;j<n;j++){
      const x=21+j*15, valid=j<m;
      const weight=(valid?(i%2?1:2):1)/rows[i].total;
      const fill=valid?dark:ochre;
      s+=`<rect data-cell="${valid?'valid':'padding'}" x="${x}" y="${y}" width="13" height="13" rx="1.5" stroke="${fill}" stroke-width=".7" fill="${fill}" fill-opacity="${.1+.85*weight*n/2}"><title>查询 ${i+1} · ${valid?'有效键':'补位'} ${j+1} · ${percent(weight)}</title></rect>`;
      if(!valid) s+=line(`M${x+2} ${y+11}l9-9`,ochre);
    }
    s+=text(178,y+11,digits(rows[i].before))+text(217,y+11,'→')+text(255,y+11,digits(rows[i].after),ochre);
  }
  return s+text(145,156,m===n?'有效行占满容量，两个读出一致':'斜线为补位 · 色深表示补零后每个键的权重',muted,11);
}

export function drawObservation(shape, selected, offset) {
  const joint = shape.kind==='simplex';
  const padding=shape.kind==='padding';
  const title = padding?'8 行查询读取有效键值，与另外纳入补零键值的读出比较':
    joint ? '图文、音频和视频的权重份额，三个坐标之和为 1' : '节点输出的逐行最大绝对差，每行沿 6 个特征取最大值';
  const placement = offset ? `x="${offset}" y="111" width="290" height="164"` : 'class="af-measurement"';
  return `<svg ${placement} data-observation-figure="${shape.kind}" viewBox="0 0 290 164" font-family="system-ui, sans-serif"
      role="img" aria-label="${title}"><title>${title}</title>${padding?paddingMap(shape):joint?simplex(shape):rowMap(shape,selected)}</svg>`;
}
