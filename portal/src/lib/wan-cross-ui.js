import { original, paired, examine, repeatProbe, budget, diff } from './wan-cross-attention.js';
import { editableSnapshot, tensorSlice } from './wan-self-attention.js';
import { fixed, pct, tensorFigure } from './wan-figures.js';

const num = (x,n=8) => (x>=.5*10**-n?'+':'')+fixed(x,n);
const max = xs => Math.max(...xs.map(Math.abs),1e-12);
const line = text => `<p class="xc-note">${text}</p>`;
const stats = rows => `<div class="xc-stats">${rows.map(([label,value,id])=>
  `<div><small>${label}</small><strong ${id?'data-'+id:''}>${value}</strong></div>`).join('')}</div>`;
function bars(labels,values,digits=8) {
  const peak = max(values);
  return `<div class="xc-bars">${values.map((x,k)=>`<div>
    <span>${labels[k]}</span><div class="xc-axis"><i class="${x<0?'neg':'pos'}" style="width:${50*Math.abs(x)/peak}%"></i></div>
    <b>${num(x,digits)}</b></div>`).join('')}</div>`;
}
const tags = (prefix,n) => Array.from({length:n},(_,k)=>prefix+k);
const labels = {
  after_self:'视频残差 r',cross_norm3_ln:'归一化 n',cross_norm3:'仿射变换 u',
  cross_q_bias:'查询投影',cross_q_heads:'归一化后 Q',text_context:'文本上下文 C',
  cross_k_heads:'键 K',cross_v_heads:'值 V',
};
function rowView(name,a,b,column,select) {
  const change = diff(a,b);
  const peak = max(change);
  return `<div class="xc-strip"><span title="${name}">${labels[name]}</span>${b.map((x,d)=>
    `<button type="button" data-${select}="${d}" aria-pressed="${d===column}"
      aria-label="${name} 通道 ${d}，新值 ${fixed(x,7)}，变化 ${num(change[d])}"
      style="--level:${Math.abs(change[d])/peak};--tone:var(--pen-${change[d]<0?'red':'blue'})">${d}</button>`).join('')}</div>
      <div class="xc-numbers">${fixed(a[column],6)} → ${fixed(b[column],6)}　${num(change[column],6)}</div>`;
}

function map(pair,i,t,mode) {
  const a=pair.a.cross_probabilities, b=pair.b.cross_probabilities;
  const matrix = mode==='delta'?a.map((row,j)=>diff(row,b[j])):mode==='before'?a:b;
  const peak=max(matrix.flat());
  const level = x=>Math.abs(x)<1e-10?0:.18+.82*Math.pow(Math.abs(x)/peak,.35);
  return `<div class="xc-grid"><span>i</span>${tags('文 ',4).map(x=>'<span>'+x+'</span>').join('')}${matrix.map((row,j)=>
    `<span>${j}</span>${row.map((x,k)=>`<button type="button" data-cell="${j},${k}" aria-pressed="${j===i && k===t}"
      aria-label="视频 ${j} 对文本 ${k}，原权重 ${pct(a[j][k])}，新权重 ${pct(b[j][k])}"
      style="--tone:var(--pen-${x<0?'red':'blue'});--level:${level(x)}">${mode==='delta'?num(100*x,2):pct(x)}</button>`).join('')}`
    ).join('')}</div>`;
}

export function mountCross(root,runtime,signal) {
  const {core,graphLayout,snapshots} = runtime;
  const one = sel=>root.querySelector(sel);
  const field = name=>one('[data-field="'+name+'"]');
  const read = name=>Number(field(name).value);
  const output=(name,markup)=>one('[data-out="'+name+'"]').innerHTML=markup;
  const set=(name,v)=>field(name).value=String(v);
  const base=original(core);
  let pair, key, mode='delta', selected=2;
  const node=one('[data-node-id]');
  for (const step of base.session.trace.steps) node.add(new Option(step.id,step.id));
  node.value='after_cross';

  function inspect() {
    if (!pair || !one('[data-inspect]').open) return;
    const proof=tensorSlice(core,base,pair.after,node.value,selected);
    one('[data-tensor]').innerHTML=tensorFigure(proof,one('[data-tensor-mode]').value);
  }

  function duplicates() {
    const m=Number(one('[data-multiple]').value), t=read('token');
    const probe=repeatProbe(pair,read('i'),read('d'),t,m);
    one('[data-m-count]').value=m;
    output('padding',line(`独立对照 · 给新图中的文本行 ${t} 保留 ${m} 份，其他三行各一份。它们合占 ${pct(probe.mass)}。`)
      + stats([['逐行算 '+(m+3)+' 项',fixed(probe.exact,7)],['合并后加 log m',fixed(probe.folded,7),'folded']])
      + bars(['直接删','只留一份','加 log m'],[probe.deleted-probe.exact,probe.plain-probe.exact,probe.folded-probe.exact])
      + line('横条表示读出误差，参照值为所有重复行都参与的完整计算。'));
  }
  function costs() {
    const active=Number(one('[data-length]').value), v=budget(active);
    one('[data-l-count]').value=active;
    output('cost',line(`512 行中，${512-active} 行按相同且可见的填充处理。折叠后共 ${v.width} 行。`)
      + stats([['每专家 K/V',fixed(v.mb,2)+' MiB','memory'],['只复用 K/V',fixed(v.reuse,4)+'%'],
        ['只折叠',fixed(v.fold,4)+'%'],['折叠并复用',fixed(v.both,4)+'%','budget']])
      + line('百分比为相对四步全长基线的主矩阵乘加减量。假设核支持精确重数偏置，尚未扣除额外开销。'));
  }

  function draw() {
    const modeEdit=field('mode').value, i=read('i'), j=read('j'), d=read('d'), t=read('token');
    const args={mode:modeEdit,j,token:t,amount:read('amount')};
    const sig=JSON.stringify(args);
    if (key!==sig) {
      pair=paired(core,base,args);
      key=sig;
    }
    const {a,b,changed,fixed:staticTable}=pair;
    const v=examine(pair,i,d,t);
    const cell=(id,r)=>rowView(id,a[id][r],b[id][r],d,'channel');
    const dims=tags('通道 ',6);
    field('j').disabled=modeEdit==='text';
    output('overview',stats([['G15 旁路',num(v.r),'residual'],['交叉写入',num(v.y),'write'],['G17 合计',num(v.g),'final']])
      +line(`当前观察视频 ${i} 的通道 ${d}。${staticTable?'两次计算的文本 K/V 相同。':'文本表已经变化，旧表会漏掉文本干预。'}`));
    output('g15',line('点选视频位置，查看该处的六个残差通道。上排为第一帧，下排为第二帧。')
      + `<div class="xc-frames">${b.after_self.map((row,k)=>`<button type="button" data-row="${k}" aria-pressed="${i===k}">
      ${k}${modeEdit!=='text' && j===k?' · 源':''}<b>${num(row[d]-a.after_self[k][d],5)}</b></button>`).join('')}</div>`
      + cell('after_self',i) + line('通道色块按本行最大绝对变化着色。蓝色增加，朱色减少。点通道看原值、新值与差分。'));
    output('ask',cell('cross_norm3_ln',i)+cell('cross_norm3',i)+cell('cross_q_bias',i)+cell('cross_q_heads',i)
      + line(`视频 ${i} 的投影经过 RMSNorm 得到 Q。八个位置合计有 ${changed('cross_q_heads')} / 48 项查询分量改变。`));
    output('table',line('选择文本行。改动来源含文本时，此处同时指定被干预的行。')
      + `<div class="xc-frames">${tags('文 ',4).map((label,k)=>`<button type="button" data-text="${k}" aria-pressed="${t===k}">${label}</button>`).join('')}</div>`
      +cell('text_context',t)+cell('cross_k_heads',t)+cell('cross_v_heads',t)
      +stats([['K 改动项',changed('cross_k_heads')+' / 24'],['V 改动项',changed('cross_v_heads')+' / 24']]));
    output('share',line(mode==='delta'?'单位为百分点。蓝色表示权重上升，朱色下降。色阶放大小变化，数字保留两位小数。':'每行的四个权重之和为 100%，显示值有舍入。')
      +map(pair,i,t,mode)+line(`点格子选择视频和文本。当前为视频 ${i} 读文本 ${t}，新分数的六项为 q × k / √6。`)
      +bars(dims,v.terms,6)+stats([['原分数 → 新分数',fixed(v.so[t],5)+' → '+fixed(v.sn[t],5)],['权重',pct(v.old[t])+' → '+pct(v.next[t])]])
      +line('四个文本位置的分数增量')+bars(tags('文 ',4),v.ds,6)
      +stats([['本行分界值 τ',num(v.threshold),'threshold'],['文本 '+t+' 的增量减 τ',num(v.margin[t]),'margin']])
      +line(`从每项增量中减去 τ，正值表示份额增加。${v.ds.filter(x=>x>1e-10).length} 个分数上升，${v.dp.filter(x=>x>1e-10).length} 个权重上升。`)
      +bars(tags('文 ',4),v.margin,6));
    output('writeback',line(`第一步 · 每个文本位置改变了多少 p × V？观察读出通道 ${d}。`)
      +bars(tags('文 ',4),v.readTerms)+stats([['读出变化 Δz',num(v.z),'context']])
      +line(`第二步 · 六个读出通道各向投影后的通道 ${d} 写入多少变化？`)+bars(dims,v.projection)
      +line('第三步 · 直接加回 G15，核对 G17。每组横条单独缩放，中心为零。')
      +bars(['旁路','写入','合计'],[v.r,v.y,v.g])
      +line(`把视野放宽到视频 ${i} 的整行。每个通道对距离平方的贡献如何变化？横条显示 Δg² − Δr²，蓝色使差距扩大，朱色使它缩小。`)
      +bars(dims,v.row.squared,9)
      +stats([['G15 行距离',fixed(v.row.before,8),'before-norm'],['G17 行距离',fixed(v.row.after,8),'after-norm']]));
    output('reuse',line('先换 Q，再换 K，最后换 V。横条以输出投影后的通道为单位。')
      +bars(['换 Q','换 K','换 V'],v.paths)
      +stats([['沿用 K/V 的误差',num(v.staleKV),'old-kv'],['沿用旧输出的误差',num(-v.y),'old-y']])
      +line('两种候选都加回当前旁路，误差取候选值减完整重算。')
      +'<div class="xc-switch"><button type="button" data-case="video">只改视频</button><button type="button" data-case="text">只改文本</button><button type="button" data-case="both">同时改</button></div>');
    output('risk',staticTable ? line(`分数增量极差 ${fixed(v.range,7)}，投影值极差 ${fixed(v.valueRange,7)}。沿用旧输出时，这一坐标的绝对误差应落在两条界以内。`)
      +bars(['实际误差','TV 界','分数界'],[Math.abs(v.y),v.bound,v.logitBound])
      +line(`总变差 TV = ${fixed(v.tv,8)}。上界针对固定表的投影差分。`)
      :line('本次文本表也变了。当前误差包含值与键的变化，切换到“视频通道 0”可检验固定表的误差界。'));
    duplicates(); costs(); inspect();
    one('[data-edit]').disabled=false;
    one('[data-status]').hidden=true;
    one('[data-transfer]').textContent='';
    root.querySelectorAll('[data-ready]').forEach(el=>el.hidden=false);
    root.dataset.loaded='true';
  }
  function refresh() {
    try { draw(); } catch (error) {
      pair=null;key=null;
      one('[data-edit]').disabled=true;
      one('[data-status]').hidden=false;
      one('[data-status]').textContent='这次计算未通过复核，请复位后重试。';
      root.querySelectorAll('[data-out], [data-tensor]').forEach(el=>el.replaceChildren());
      console.error(error);
    }
  }
  root.addEventListener('change',e=>{
    if (e.target===node) selected=0;
    if (e.target.matches('select')) refresh();
  },{signal});
  root.addEventListener('input',e=>{
    if (e.target.hasAttribute('data-multiple') && pair) duplicates();
    if (e.target.hasAttribute('data-length')) costs();
  },{signal});
  one('[data-inspect]').addEventListener('toggle',inspect,{signal});
  root.addEventListener('click',e=>{
    const el=e.target.closest('button');
    if (!el) return;
    const data=el.dataset;
    if ('reset' in data) {
      root.querySelectorAll('select').forEach(s=>s.value=([...s.options].find(o=>o.defaultSelected)||s.options[0]).value);
      node.value='after_cross'; selected=2;
      for(const slider of root.querySelectorAll('input')) slider.value=slider.defaultValue;
      mode='delta';
    } else if ('map' in data) mode=data.map;
    else if ('row' in data) set('i',data.row);
    else if ('text' in data) set('token',data.text);
    else if ('channel' in data) set('d',data.channel);
    else if ('case' in data) set('mode',data.case);
    else if ('cell' in data) {
      const [i,a]=data.cell.split(',');set('i',i);set('token',a);
    } else if ('index' in data) {
      selected=Number(data.index);inspect();
      one('[data-tensor] [aria-pressed="true"]').focus({preventScroll:true});return;
    } else if ('edit' in data && pair) {
      try {
        const snap=editableSnapshot(core,snapshots,graphLayout,pair.after,'Wan 文本交叉注意力');
        const route=snapshots.route(core,snap);
        if (!snapshots.restore(core,snap).restored || route!=='learn.html') throw Error();
        sessionStorage.setItem(snapshots.HANDOFF_KEY,JSON.stringify(snap));
        location.assign('/'+route+'?portal=edit-graph');
      } catch { one('[data-transfer]').textContent='工作台交接失败，请复位后重试。'; }
      return;
    } else return;
    root.querySelectorAll('[data-map]').forEach(b=>b.setAttribute('aria-pressed',String(mode===b.dataset.map)));
    const parent=el.closest('[data-out]');
    const selector=Object.keys(data)[0];
    refresh();
    if (parent) parent.querySelector('[data-'+selector+'="'+data[selector]+'"]')?.focus({preventScroll:true});
  },{signal});
  refresh();
}
