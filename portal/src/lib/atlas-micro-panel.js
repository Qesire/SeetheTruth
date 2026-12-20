import { escape } from './atlas-figure.js';
import { actionKinds,historyHops } from './atlas-instructions.js';
import { variants } from './atlas-micro-figure.js';
import { microWidths } from './atlas-gauges.js';
import { sourceScope } from './atlas-sources.js';

export function microStamp(n) {
  return (n.origin?'已备':'#'+n.tick)+' · '+n.label;
}
function explanation(n) {
  if (n.detail) return n.detail;
  switch(n.kind) {
    case 'view':return '调整轴的顺序或分组。视图可以共用底层存储，reshape 是否复制取决于原布局。';
    case 'move':return n.label.includes('连续')?'布局已连续时直接复用，否则重新排布元素。':'这里列出实现请求的传递。实际复制取决于设备、数据类型和布局。';
    case 'cast':return '按目标精度或设备转换，类型和设备已匹配时可能沿用原值。';
    case 'state':return '这里标记程序保留的状态。保存引用不要求复制整份张量。';
    default:return '';
  }
}
export function renderInstruction(tree,view,n) {
  const {site,rows,nodes,variant,options}=view;
  const names=variants(view);
  const title=site.label+' · '+rows.at(-1)[0].tick+' 个时刻';
  const path=options.length>1?options.map((v,i)=>
    `<button type="button" data-variant="${v}" aria-pressed="${variant===v}">${names[i]}</button>`).join(''):'';
  return `<section class="af-micro" data-now="${n.id}">
    <div class="af-micro-top"><b>${escape(title)}</b>${path}</div>
    <select data-local-index aria-label="定位源码步骤">${[...nodes.values()].map(a=>
      `<option value="${a.id}" ${n.id===a.id?'selected':''}>${escape(microStamp(a))}</option>`).join('')}</select>
    <div data-instruction-body>${instructionBody(tree,view,n)}</div>
  </section>`;
}

// Keep the native select (including keyboard focus and the option list)
// for the whole call. Playback changes only the cursor and its readers.
export function createInstructionPanel(box) {
  let source, cursor;
  return (tree,view,n)=>{
    box.hidden=!view;
    if (!view) {
      if (source) box.replaceChildren();
    } else if (view!==source) {
      box.innerHTML=renderInstruction(tree,view,n);
    } else if (n!==cursor) {
      box.firstElementChild.dataset.now=n.id;
      box.querySelector('[data-local-index]').value=n.id;
      box.querySelector('[data-instruction-body]').innerHTML=instructionBody(tree,view,n);
    }
    source=view;
    cursor=n;
  };
}

function instructionBody(tree,view,n) {
  const {nodes}=view;
  const {ref}=n;
  const jump=(key,id,title)=>`<button type="button" data-${key}="${id}">${escape(title)}</button>`;
  const go=id=>jump('local-step',id,microStamp(nodes.get(id)));
  const target=(point,tag='')=>{
    const op=tree.records.get(point.id);
    const where=point.zone==='block'?' · 预测 '+(point.step+1)+' 层 '+(point.layer+1):
      ['entry','output'].includes(point.zone)?' · 预测 '+(point.step+1):'';
    return jump('value-at',point.index,tag+op.label+where);
  };
  const out=n.receivers?.map(g=>g.count===1?target(g.first):target(g.first,'首读 · ')+target(g.last,'末读 · ')).join('');
  const number=n.tick?'#'+n.tick:'已备';
  const end=nodes.get(n.last);
  const line=ref&&('L'+ref.a+(ref.a===ref.b?'':'–'+ref.b));
  const value=n.spec?.width?`<span>宽 ${n.spec.width}</span>`:'';
  const details=explanation(n);
  const scope=sourceScope(tree);
  const history=historyHops(view,n).map((hop,i)=>jump('cache-hop',i,hop.title)).join('');
  return `
    <div class="af-micro-heading"><strong>${number}　${escape(n.label)}</strong><small>${n.conditional?'按需 · ':''}${actionKinds[n.kind]}</small></div>
    <p class="af-micro-value">${escape(n.value)}${value}</p>
    ${ref?`<a data-code-line href="${escape(ref.href)}" target="_blank" rel="noreferrer">${escape(ref.name)} · ${line} ↗</a>`:''}
    ${n.param?`<code>${escape(n.param)}</code>`:''}
    ${microWidths(view,n)}
    ${n.slice?`<p>取 [${n.slice.start}, ${n.slice.end})，从 0 编号，右端不含。共 ${n.spec.width} 维。</p>`:''}
    ${details?`<p>${escape(details)}</p>`:''}
    ${n.note?`<p class="af-micro-note">${escape(n.note)}</p>`:''}
    ${history?`<div class="af-trace"><b>跨片 · 本段槽 ${n.slot+1}</b>${history}</div>
      <p>按同一卷积的缓存槽追踪。后续片共用一份模板，只有存在下一片时才延续。</p>`:''}
    ${n.point?`<div class="af-trace"><b>上游</b>${target(n.point)}</div>`:''}
    ${n.inputs.length?`<div class="af-trace"><b>读入</b>${n.inputs.map(go).join('')}</div>`:''}
    ${end?`<div class="af-trace"><b>至 #${end.tick}</b>${n.outputs.map(go).join('')}</div>`:''}
    ${out?`<div class="af-trace"><b>交给</b>${out}</div>`:''}
    ${n.results?.length?`<div class="af-trace"><b>操作层</b>${n.results.map(id=>jump('out-to',id,tree.records.get(id).label)).join('')}</div>`:''}
    <details><summary>${scope.name} · 核对路径</summary>
      <p>${scope.description}</p>
      <div class="af-trace">${scope.refs.map(s=>`<a href="${escape(s.href)}" target="_blank" rel="noreferrer">${s.label} ↗</a>`).join('')}</div>
    </details>
    <details><summary>如何读这条时间轴</summary>
      <p>已备项在本段开始前就存在。# 按源码求值先后编号，同步拆出的结果同高。外层 τ 按操作或数学分解编号。点“时标”后，小尺按实际时间等距，图中仍给每个操作留出固定高度。</p>
      <p>蓝色圆点、橙色菱形和绿色方块沿 Q、K、V 的长线重复。把指针移到线上，橙色虚框标出起点，青色实框标出终点。点线锁定，再点屏外缩略图定位。用方括号键换线，Esc 取消锁定。</p>
      ${view.pinUnit?`<p>本段所有接点每齿 ${view.pinUnit} 维。不足一齿的部分按比例缩短。右侧放大比较时另标单位，拆头按各头的总宽计。</p>`:''}
      <p>橙线标出所选值在本段内的直接读取，虚箭头表示传出本段。图中不推断显存释放、后端融合或跨设备重叠。循环展示一次迭代，分支按上方选项区分。</p>
    </details>`;
}
