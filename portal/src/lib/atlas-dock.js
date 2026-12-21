// The inspector uses the graph's real, directed leaf reads, even when
// launched from a folded module or a mathematical projection.
import { alignmentFor, inputPairs } from './atlas-alignment.js';
import { drawAlignment } from './atlas-gauges.js';
import { outputPort } from './atlas-tensors.js';
import { escape } from './atlas-figure.js';

export function renderDock(tree,n,pair,trial='') {
  const pairs=inputPairs(tree,n);
  if (!pairs.length) return '';
  const index=Math.max(0,pairs.findIndex(([a,b])=>pair?.[0]===a && pair?.[1]===b));
  const [from,to]=pairs[index];
  const fit=alignmentFor(tree,from,to,trial);
  const label=id=>escape(tree.records.get(id).label);
  const source=pairs.map(([a,b],i)=>`<option value="${a}/${b}" ${i===index?'selected':''}>${label(a)}${n.group?' → '+label(b):''}</option>`).join('');
  const menu=pairs.length>1?`<select data-slot aria-label="选择张量接口">${source}</select>`:
    `<span>${label(from)} → ${label(to)}</span>`;
  const defaults=['mask','concat','padText','text','condition','reference','refined','video','audio','patch','time','mod',
    'params','residual','q','qheads','qnorm','qrope','vheads','qPacked','kPacked','vPacked','prob','context','out','gate','afterSelf',
    'crossk','crossv','crossprob','up','glu','down','afterFFN','vhead','ahead','targetV','aout'];
  const tests=[...new Set([...tree.records.get(to).reads,...defaults])].filter(key=>tree.records.has(key) && key!==from);
  const substitutes=tests.map(key=>`<option value="${key}" ${trial===key?'selected':''}>${label(key)} · ${escape(outputPort(tree,key).label)}</option>`).join('');
  const guide=`<p>上沿接收，下沿送出。操作层按每齿 8、64、512 或 2048 维分档，悬停可查单位。单张源码图内的金齿共用一把尺，分头时长度按各头总宽计算。灰色接点表示索引、组合或未定宽度。</p>`;
  return `<section class="af-dock" data-dock="${from}/${to}" aria-label="张量接口">
    <div class="af-dock-top"><b>张量接口</b>${menu}</div>
    ${drawAlignment(fit)}
    <p data-fit-note role="status">${escape(fit.description)}</p>
    <div class="af-dock-tools">
      <button type="button" data-light-wire="${from}/${to}">沿线看</button>
      <select data-trial aria-label="试换输入来源，仅比较规格">
        <option value="">${trial?'复原 · '+label(from):'试换来源…'}</option>${substitutes}
      </select>
    </div>
    ${trial?'<p class="af-test-label">仅比较规格。原图的连线和实验保持不变。</p>':''}
    <details><summary>金齿和轴怎么读</summary>${guide}
    <p>${tree.model==='wan'?'N 为视频序列位置数，L 为有效文字行数。读文字时键轴补到 512。':'N = C + R + A + V，依次为图文、关键帧、音频、目标视频。I 是不同噪声时刻的数量。'} T、H、W 分别为时间、高度、宽度。图中省去批次和并行分片。</p></details>
  </section>`;
}
