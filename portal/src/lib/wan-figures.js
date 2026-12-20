// Plot labels are fixed lesson text. Only checked numeric data are interpolated.
export const fixed = (x, digits = 4) => (Math.abs(x) < .5 * 10 ** -digits ? 0 : x).toFixed(digits);
const signed = (x, digits = 5) => (x >= .5 * 10 ** -digits ? '+' : '') + fixed(x, digits);
export const pct = p => fixed(100 * p, 2) + '%';
const sum = xs => xs.reduce((a,b) => a+b, 0);
const maxAbs = xs => Math.max(1e-12, ...xs.map(Math.abs));
const delta = (x, y) => y.map((value,k) => value - x[k]);
const report = html => `<div class="wa-report">${html}</div>`;
const caption = html => `<p class="wa-caption">${html}</p>`;
const badge = (label, value, attr='') => `<div><span>${label}</span><strong ${attr}>${value}</strong></div>`;
const terms = (...items) => `<div class="wa-terms">${items.join('')}</div>`;
const table = (labels, rows) => `<table><thead><tr>${labels.map(k=>`<th scope="col">${k}</th>`).join('')}</tr></thead>
  <tbody>${rows.map(([key,...row]) => `<tr><th scope="row">${key}</th>${row.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table>`;

function tone(value, max) {
  const t = Math.abs(value) / max;
  if (Math.abs(value) < 1e-10) return 'background:var(--paper-2)';
  const color = value > 0 ? '47,93,140' : '173,61,42';
  return `background:rgba(${color},${.16+.84*Math.sqrt(t)});color:${t>.35?'white':'#24201a'}`;
}
function vectors(rows, d) {
  const bound = maxAbs(rows.flatMap(([,v]) => v));
  return `<div class="wa-vectors"><div><b>通道</b>${rows[0][1].map((_,c)=>`<span>${c}</span>`).join('')}</div>` +
    rows.map(([key,data])=>`<div><b>${key}</b>${data.map((x,c) =>
      `<span style="${tone(x,bound)}" class="${c===d?'wa-focus':''}" title="${key} · ${c}　${fixed(x,6)}">${fixed(x,2)}</span>`).join('')}</div>`).join('') + '</div>';
}
const key = () => caption('蓝色为正，朱色为负，颜色深浅表示绝对值。方框标出所选通道 d。');
function bars(labels, xs, mark=-1, bound=maxAbs(xs), digits=5) {
  return `<div class="wa-signed">${xs.map((x,k)=>{
    const w = Math.abs(x)/bound*50;
    return `<div class="${k===mark?'wa-mark':''}"><span>${labels[k]}</span>
      <span class="wa-track"><i style="width:${w}%;left:${x<0?50-w:50}%;background:var(--pen-${x<0?'red':'blue'})"></i></span>
      <b>${signed(x,digits)}</b></div>`;
  }).join('')}</div>`;
}
const labels = (n,unit) => Array.from({length:n},(_,k)=>unit+' '+k);

export function inputFigure({old:a, next:b, d, j}) {
  return vectors([['原 r',a.r],['新 r',b.r],['Δr',delta(a.r,b.r)],['Δn',delta(a.n,b.n)],['Δu',delta(a.u,b.u)]],d)
    + key() + table(['位置 '+j, '原值', '新值', '变化'],[
      ['均值',a.mu,b.mu],['标准差¹',a.sigma,b.sigma],['归一化 n',a.n[d],b.n[d]],['调制 u',a.u[d],b.u[d]]
    ].map(([label,x,y])=>[label,fixed(x),fixed(y),signed(y-x,4)]))
    + report(`新行通道 ${d}　(${fixed(b.r[d])} − ${fixed(b.mu)}) ÷ ${fixed(b.sigma)} = <b>${fixed(b.n[d])}</b>。
      乘 ${fixed(b.scale)}，再加 ${fixed(b.shift)}，得到 <b>${fixed(b.u[d])}</b>。`)
    + caption('¹ 分母在方差上加 10⁻⁶ 再开方。等式按完整精度计算，显示值经过舍入。');
}

export function projectionFigure({old:a, next:b, d, i, j}, l, c) {
  const x=a.projections[l], y=b.projections[l];
  const role = l.toUpperCase();
  const changes = Object.keys(b.projections).map(k => ['Δ'+k.toUpperCase(),
    delta(a.projections[k].vector, b.projections[k].vector)]);
  return vectors([['Δu',delta(a.u,b.u)],...changes],d) + key()
    + caption(`位置 ${j} 的 ${role} 投影 · 每个输入通道对输出 ${d} 的贡献变化，偏置固定。`)
    + bars(labels(6,'c'),delta(x.products,y.products),c)
    + report(`输入 ${c} 的变化 ${signed(b.u[c]-a.u[c])} × 权重 ${fixed(y.weights[c],5)}
      = ${signed(y.products[c]-x.products[c])}。六项之和为 <b>${signed(y.vector[d]-x.vector[d])}</b>。`)
    + terms(badge('新行乘积和',fixed(sum(y.products))),badge('加偏置 '+signed(y.bias,3),fixed(y.vector[d])),
      badge(l==='v'?'直接拆头':'归一化后',fixed(y.head[d])))
    + caption(l==='v'?'V 保留线性投影结果，稍后按权重求和。':
      `${role} 的通道 ${d}　${fixed(y.vector[d])} ÷ ${fixed(y.rms)} × ${fixed(y.gamma)} = ${fixed(y.head[d])}。分母取自该行全部六个分量。`)
    + caption(i===j?'当前行同时产生查询和键。':'图中三行投影都属于被改位置。位置 '+i+' 的查询仍取自它自己的输入。');
}

export function headFigure(probe) {
  const {full,local,rms,all}=probe;
  return caption('左侧两格为第一头，右侧两格为第二头。蓝条按同一尺度表示分量大小。') +
    `<div class="wa-heads">${[['投影值',all],['全宽归一化',full],['分头归一化',local]].map(([label,xs])=>
      `<div><span>${label}</span>${xs.map(x=>`<b style="--amount:${x/5*100}%">${fixed(x,2)}</b>`).join('')}</div>`).join('')}</div>`
    + terms(badge('共用分母',fixed(rms)),badge('第一头 · 全宽',fixed(full[0]),'data-full'),badge('第一头 · 分头',fixed(local[0]),'data-local'))
    + report(Math.abs(all[2]-1)<1e-10 ? '两头能量相同，两种规则恰好重合。移动滑块即可区分。' :
      '第一头输入始终为 (1, 1)。第二头改变了全宽分母，第一头的分头分母保持原值。');
}

const coord = pos => [pos>>2,(pos>>1)&1,pos&1];
const axes = ['时间','高度','宽度'];
function compass(q,k,max,label) {
  function arrow([x,y], ink, end) {
    const X = 90 + 68*x/max, Y = 90 - 68*y/max;
    const theta = Math.atan2(-y,x)*180/Math.PI;
    return `<g stroke="var(--pen-${ink})" fill="var(--pen-${ink})">
      <line x1="90" y1="90" x2="${X}" y2="${Y}" stroke-width="2.6"/>
      <path transform="translate(${X},${Y}) rotate(${theta})" d="M1 0L-7 -3L-7 3Z"/>
      <text x="${X+(x>0?5:-13)}" y="${Y+(y>0?-4:13)}" stroke="none" font-size="12">${end}</text></g>`;
  }
  return `<div><svg role="img" aria-label="${label}，点积 ${fixed(q[0]*k[0]+q[1]*k[1])}" viewBox="0 0 180 180">
    <circle cx="90" cy="90" r="68" stroke="var(--rule)" fill="none"/>
    <path d="M10 90h160 M90 10v160" stroke="var(--ink-3)" stroke-dasharray="3 4"/>
    ${arrow(q,'blue','Q')}${arrow(k,'red','K')}</svg><b>${label}</b></div>`;
}
export function rotationFigure({next:b, i, j, diff}, axis, rotate) {
  const pair=b.axes[axis], max=Math.max(Math.hypot(...pair.q),Math.hypot(...pair.k),1e-12);
  const qi=coord(i), kj=coord(j);
  return caption(`改动后　Q${i} 在 (${qi.join(', ')})，K${j} 在 (${kj.join(', ')})。${axes[axis]}轴坐标差 ${kj[axis]-qi[axis]}，实际相对转角 ${rotate?kj[axis]-qi[axis]:0} 弧度。`)
    + `<div class="wa-compass">${compass(pair.q,pair.k,max,'旋转前 · '+fixed(pair.raw))}${compass(pair.qr,pair.kr,max,(rotate?'旋转后':'关闭旋转')+' · '+fixed(pair.rotated))}</div>`
    + caption('蓝色为 Q，朱色为 K。两幅图共用尺度，图下是这一对通道的点积。')
    + bars(axes,b.axes.map(p=>p.rotated),axis)
    + report(`三轴点积之和 ${fixed(sum(b.axes.map(p=>p.rotated)))} ÷ √6 = <b>${fixed(diff.b.logits[j],5)}</b>。原输入在相同设置下为 ${fixed(diff.a.logits[j],5)}。`);
}

function matrix(view, field, mode, title) {
  const {old, next, i, j} = view;
  const rows = next.t[field].map((row, idx) => {
    const original = old.t[field][idx];
    return mode==='before' ? original : mode==='after' ? row : delta(original,row);
  });
  const bound = maxAbs(rows.flat());
  const val = x => field==='prob' ? signed(x*100,2)+'%' : signed(x,4);
  return `<div class="wa-matrix"><strong>${title}</strong>
    <div><span>i</span>${rows.map((_,k)=>`<span class="${k===j?'wa-col':''}">${k}</span>`).join('')}</div>
    ${rows.map((row,r) => `<button type="button" data-row="${r}" aria-pressed="${r===i}"
      aria-label="观察位置 ${r}，${title}，第 ${j} 列 ${val(row[j])}"><b>${r}</b>${row.map((x,k) =>
        `<i style="${tone(x,bound)}" title="${r} → ${k}　${val(x)}" class="${k===j?'wa-col':''}">${Math.abs(x)<1e-10?'':x>0?'+':'−'}</i>`).join('')}</button>`).join('')}
    <small>最大绝对值 ${field==='prob'?pct(bound):fixed(bound)}</small></div>`;
}
export function routeFigure(view, mode) {
  const {i,j,old,next,diff,denominatorRatio:Z}=view;
  return `<div class="wa-matrices">${matrix(view,'scaled',mode,'匹配分数 s')}${matrix(view,'prob',mode,'归一化权重 p')}</div>`
    + caption('行是查询 i，列是键。点任一行切换观察位置，竖框标出 j。每幅图按本图最大绝对值着色，空格的绝对值不超过 10⁻¹⁰。')
    + terms(badge('原分母',fixed(old.denominator,3)),badge('新分母',fixed(next.denominator,3)),badge('分母比 Z',fixed(Z,5),'data-ratio'))
    + report(`第 ${i} 行的第 ${j} 项　${fixed(next.mass[j])} ÷ ${fixed(next.denominator)} = <b>${pct(diff.b.prob[j])}</b>。` +
      (i===j ? '观察点落在被改行，先检查查询是否改变，再判断能否共用一个倍率。' :
      `其余七个指数项保持原值，权重都乘 ${fixed(1/Z,5)}。`));
}

export function rowNumbers({old,next,diff}) {
  const {a,b}=diff;
  return table(['键','原分数','新分数','新指数','原权重','新权重'], a.prob.map((p,k)=>
    [k,fixed(a.logits[k],2),fixed(b.logits[k],2),fixed(next.mass[k],2),pct(p),pct(b.prob[k])]))
    + caption(`八个旧指数之和 ${fixed(old.denominator)}，八个新指数之和 ${fixed(next.denominator)}。`);
}

export function readoutFigure({diff,weights,values,i,d}, focus, order) {
  const {a,b}=diff;
  const interaction=a.prob.map((p,k)=>(b.prob[k]-p)*(b.value[k]-a.value[k]));
  const reverse=order==='values';
  const w=weights.map((x,k)=>x+(reverse?interaction[k]:0));
  const v=values.map((x,k)=>x-(reverse?interaction[k]:0));
  const limit=maxAbs(w.concat(v));
  const weightLabel=reverse?'新内容重分配':'旧内容重分配';
  const valueLabel=reverse?'原权重读入':'新权重读入';
  const column = (label,xs) => `<div><strong>${label}</strong>${bars(labels(8,''),xs,focus,limit,4)}</div>`;
  const panels = [column(weightLabel,w),column(valueLabel,v)];
  const totals = [badge(weightLabel,signed(sum(w)),'data-term="0"'),badge(valueLabel,signed(sum(v)),'data-term="1"')];
  if (reverse) { panels.reverse(); totals.reverse(); }
  return caption(`第 ${i} 行 · 通道 ${d}，每个键贡献多少变化？左右两列共用同一尺度。`)
    + `<div class="wa-breakdown">${panels.join('')}</div>`
    + terms(...totals,badge('读出总变化',signed(diff.contextDelta),'data-term="2"'))
    + table(['位置 '+focus,'原值','新值'],[
      ['权重 p',pct(a.prob[focus]),pct(b.prob[focus])],
      ['内容 v',fixed(a.value[focus]),fixed(b.value[focus])],
      ['乘积 pv',fixed(a.prob[focus]*a.value[focus],5),fixed(b.prob[focus]*b.value[focus],5)]])
    + report(`八个乘积相加，读出由 ${fixed(a.context,5)} 变为 <b>${fixed(b.context,5)}</b>。
      交互项合计 ${signed(sum(interaction))}，当前计入${reverse?'重分配':'内容变化'}。`);
}

export function writeFigure({old,next,contributions,projected,bypass,diff,i,d},src) {
  const {a,b}=diff;
  const changes=delta(old.t.context[i],next.t.context[i]);
  const positive=sum(contributions.filter(x=>x>0)), negative=sum(contributions.filter(x=>x<0));
  return caption(`位置 ${i} 的六个读出通道分别对输出通道 ${d} 贡献多少变化？向左为负，向右为正。`)
    + bars(labels(6,'来源'), contributions,src,maxAbs(contributions),6)
    + caption(`来源 ${src}　Δo = ${signed(changes[src],6)}，乘权重 ${fixed(next.t.w_o[src][d],6)}，得到 ${signed(contributions[src],6)}。`)
    + terms(badge('正项合计',signed(positive)),badge('负项合计',signed(negative)),badge('投影 Δy',signed(projected),'data-projected'))
    + `<div class="wa-equation"><div><small>投影变化</small><b>${signed(projected)}</b></div><span>×</span>
      <div><small>门控 g</small><b data-g-value>${fixed(b.gate,5)}</b></div><span>=</span>
      <div><small>分支写入</small><b>${signed(diff.write)}</b></div></div>
      <div class="wa-equation"><div><small>分支写入</small><b>${signed(diff.write)}</b></div><span>+</span>
      <div><small>旁路 Δr</small><b>${signed(bypass)}</b></div><span>=</span>
      <div><small>残差变化</small><b data-residual>${signed(diff.residualDelta)}</b></div></div>`
    + report(`<span data-write>位置 ${i} 的通道 ${d} 从 ${fixed(a.residual,5)} 到 ${fixed(b.residual,5)}，残差总变化为 ${signed(diff.residualDelta)}。</span>` +
      (Math.abs(b.gate)<1e-10?'门控关闭，只有旁路可以传递偏移。':
        Math.abs(projected)<1e-10?'投影差为零，门控分支没有写入差异。':b.gate<0?'负门控翻转了投影差的符号。':'正门控保留了投影差的符号。'));
}

export function mergeFigure(m) {
  const {
    a,b,ma,mb,va,vb,mass,numerator,avg,exact,naive,counted,corrected,restored
  }=m;
  const readouts=[naive,counted,corrected,restored];
  return `<div class="wa-mass"><span style="flex:${ma}"></span><span style="flex:${mb}"></span></div>`
    + caption(`组内指数占比　蓝色为键 ${a}，占 ${pct(ma/mass)}。朱色为键 ${b}，占 ${pct(mb/mass)}。`)
    + table(['组内键','指数质量','值','带权分子'],[
      [a,fixed(ma,3),fixed(va,3),fixed(ma*va,3)],[b,fixed(mb,3),fixed(vb,3),fixed(mb*vb,3)]])
    + terms(badge('组质量 Z',fixed(mass)),badge('组分子 U',fixed(numerator)),badge('应取 U / Z',fixed(numerator/mass)))
    + caption(`完整读出 ${fixed(exact,5)}。前面三种合并都用简单平均值 ${fixed(avg,5)}。下图显示各方案相对完整读出的有符号误差。`)
    + bars(['均分数','补 log 2','保留 Z','保留 Z、U'],readouts.map(x=>x-exact))
    + report(`仅保留质量，读出为 <b data-mass-only>${fixed(corrected,5)}</b>。再保留分子，读出为 <b data-restored>${fixed(restored,5)}</b>。`);
}

export function tensorFigure(tensor, mode) {
  const {shape,dependencies,coordinate,a,b,index,changes} = tensor;
  const data = mode==='delta'?changes:mode==='before'?a:b;
  const bound = maxAbs(data);
  const width = shape.at(-1);
  const palette = data.map((x,k)=>`<button data-index="${k}" type="button" aria-pressed="${k===index}"
    aria-label="第 ${Math.floor(k/width)} 行第 ${k%width} 列，${fixed(x,7)}"
    style="${tone(x,bound)}">${fixed(x,2)}</button>`);
  return caption(`形状 [${shape.join(', ')}]　${changes.filter(x=>Math.abs(x)>1e-10).length} / ${data.length} 个元素改变。末轴排成列，前面的轴依序展成行。点格子查看原始坐标。`)
    + `<div class="wa-tensor" style="--columns:${width}">${palette.join('')}</div>`
    + caption(`坐标 [${coordinate.join(', ')}]　${dependencies.length?'输入来自 '+dependencies.map(dep=>dep.from).join('、'):'输入源节点'}`)
    + terms(badge('原值',fixed(a[index],5)),badge('新值',fixed(b[index],5)),
      badge('变化',signed(changes[index]),'data-tensor-delta'));
}

export function spreadFigure(rows, i, j, rotate) {
  const first=rows.find(row=>row.counts.some((count,k)=>k!==j && count));
  const tr=rows.map(({id,name,anchor,counts,width})=>{
    const label = !rotate && id.endsWith('_rope') ? name.replace('旋转','直通') : name;
    const cells=counts.map((count,k)=>`<span class="${i===k?'wa-picked':''}" title="位置 ${k} 的 ${count} / ${width} 项发生变化"
      style="--fill:${count/width}">${count||'·'}</span>`).join('');
    return `<div data-phase="${id}" class="${first?.id===id?'wa-first':''}">
      <a href="#${anchor}">${label}</a>${cells}<small>/ ${width}</small></div>`;
  });
  return `<div class="wa-spread"><div><b>位置</b>${rows[0].counts.map((_,k)=>
    `<span class="${i===k?'wa-picked':''}">${k}</span>`).join('')}<small>总数</small></div>${tr.join('')}</div>` +
    report(first ? `最早在<b>${first.name}</b>看到位置 ${j} 以外的变化。对照上方的查询行，检查哪些位置自己的 Q 也变了。` :
      rows.at(-1).counts.some(Boolean) ? `变化仅出现在位置 ${j} 的残差里。上方的门控分支保持原值。` : '没有元素超过变化阈值。');
}
