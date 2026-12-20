import samples from '../data/atlas-projection-timings.json' with { type:'json' };
import { instructions } from './atlas-instructions.js';
import { drawTimeScale } from './atlas-time-scale.js';
import { timingTemplate, readTiming, timeText } from './atlas-durations.js';

export function projectionSample(tree,clock) {
  const variant=tree.fused?'fused':'normal';
  const data=samples.find(({atlas:a})=>a.model===tree.model && a.clock===clock && a.variant===variant);
  if(!data) throw Error('本路径暂时没有这组实测。');
  return readTiming(data,tree,instructions(tree,'q',variant),{example:true});
}

export const timingMenu=`<section class="af-timing-menu" data-timing-menu hidden aria-label="缩微时标">
  <h3>缩微时标</h3>
  <p>小尺按实际时间等距。图中为气泡预留高度，在组内按完成时刻错开。源码层的额外纵距随已用时间增加。</p>
  <div><button type="button" data-sample="host">QKV · CPU 实测</button>
    <button type="button" data-sample="cuda">QKV · CUDA 流</button></div>
  <p data-sample-note></p>
  <div><button type="button" data-timing-load>导入本地记录</button>
    <button type="button" data-timing-save>下载模板</button><button type="button" data-timing-off>只看逻辑次序</button></div>
  <input type="file" data-timing-file hidden accept="application/json,.json"/>
  <p data-timing-instructions></p>
  <p role="status" data-timing-error></p>
</section>`;

export const timingStrip=`<div data-timing-strip class="af-timing" hidden>
  <div class="af-timing-head"><b data-timing-label></b><span data-timing-length></span></div>
  <div data-timing-axis></div>
  <button type="button" data-lens aria-pressed="false" title="放大当前区间，起点归零">放大此段</button>
  <div data-timing-read></div>
</div>`;

export function createTimingControl(host,{surface,signal,state,apply,visit}) {
  const get=name=>host.querySelector('[data-'+name+']');
  const menu=get('timing-menu'), opener=get('timing'), file=get('timing-file');
  const strip=get('timing-strip'), axis=get('timing-axis'), lens=get('lens');
  let enlarged=false, paintId=0, pending=0;
  const on=(el,type,fn,options)=>el.addEventListener(type,fn,{signal,...options});

  function draw() {
    paintId=0;
    const {timing}=state();
    if (!timing || strip.hidden) return;
    const focus=surface.sheet.intervals?.get(surface.cursor.id);
    const width=axis.clientWidth, height=axis.clientHeight;
    if (width<52||height<64) {axis.replaceChildren();return;}
    axis.innerHTML=drawTimeScale(timing,{focus,width,height,lens:enlarged,interactive:true});
    const offset=Number(axis.firstElementChild.dataset.low);
    get('timing-length').textContent=enlarged&&!lens.disabled?'从 '+timeText(offset,4):'全段 '+timeText(timing.total,4);
  }
  function queue() {
    if (!paintId && !strip.hidden) paintId=requestAnimationFrame(draw);
  }
  const observer=new ResizeObserver(queue);
  observer.observe(axis);
  signal.addEventListener('abort',()=>{observer.disconnect();cancelAnimationFrame(paintId);pending++;},{once:true});

  function sync() {
    const {timing}=state();
    const active=timing && surface.sheet.intervals?.size>0;
    if (!timing && strip.hidden && !axis.firstChild && opener.getAttribute('aria-pressed')==='false') {
      opener.title='打开实测缩微标尺';
      return;
    }
    strip.hidden=!active;
    get('interval').hidden=!active;
    opener.setAttribute('aria-pressed',String(!!active));
    opener.title=active?'选择计时来源或关闭缩微时标':timing?'本视图没有对应的区间':'按实测耗时读图';
    if(!active) { axis.replaceChildren(); return; }
    const focus=surface.sheet.intervals.get(surface.cursor.id);
    get('timing-label').textContent=(timing.example?'样例':'导入')+' · '+(timing.clock==='cuda'?'CUDA':timing.example?'CPU':'主机');
    const read=get('timing-read');
    read.textContent=focus?'选中 '+timeText(focus.duration,4):'此处未记录';
    read.title=focus?'从 '+timeText(focus.start,6)+' 到 '+timeText(focus.end,6)+'，区间并集 '+timeText(focus.duration,6):'本项没有完整的计时记录。';
    const axisInfo=surface.level==='source'?'# 按源码编号，竖向间距已压缩':'τ 按逻辑编号，组内按完成时刻偏移';
    get('interval-summary').textContent=focus?
      (focus.spans.length>1?focus.spans.length+' 段合计 ':'耗时 ')+timeText(focus.duration,5)+' · '+timing.label:
      '此处无完整计时 · '+timing.label;
    const from=focus?('相对起点 '+timeText(focus.start,6)+' 至 '+timeText(focus.end,6)+'。'):'';
    const details=focus?.spans.length>1?'多段合计只计区间并集，间隙留白，重叠只算一次。':'';
    const data=timing.fixture;
    const witness=data?`独立测量 QKV 与旋转编码，${data.rows} 行中 ${data.valid} 行有效，使用随机权重。取 5 次中总时长居中的第 ${data.chosen} 次。采集设备为 ${data.device}，使用 PyTorch ${data.torch}。`:'时间来自本地文件。';
    get('interval-text').textContent=from+details+axisInfo+'。'+witness+
      (timing.clock==='cuda'?'CUDA 流间隔包括可能的空等和打点开销。':'含主机调用和计时开销。');
    lens.disabled=!focus || focus.end-focus.start>=timing.total;
    lens.textContent=enlarged&&!lens.disabled?'显示全段':'放大此段';
    lens.setAttribute('aria-pressed',String(!lens.disabled&&enlarged));
    queue();
  }
  function close(focus=false) {
    menu.hidden=true;
    opener.setAttribute('aria-expanded','false');
    if (focus) opener.focus({preventScroll:true});
  }
  function open() {
    const {tree,timing}=state();
    pending++;
    menu.hidden=false;
    opener.setAttribute('aria-expanded','true');
    get('timing-error').textContent='';
    const spec=tree.model==='wan'?'40 头，12 行有效':'56 头，16 行有效';
    get('sample-note').textContent='教学输入 16 行，'+spec+'，随机权重，FP32。预热 3 次，取随后 5 次总时长居中的一次。CPU 测主机调用，CUDA 事件测同一流上的间隔，含等待和打点开销。样例仅覆盖投影至旋转编码。';
    get('timing-instructions').textContent=(surface.level==='source'?'模板对应本段全部源码时刻。':'模板对应当前预测和层的操作，可删去未测项。')+
      '填入 Trace Event 的 ts、dur（微秒）和 tid。文件只在此页读取。';
    get('timing-off').disabled=!timing;
    for (const b of menu.querySelectorAll('[data-sample]')) b.setAttribute('aria-pressed',String(!!timing?.example&&timing.clock===b.dataset.sample));
  }
  function change(timing) {
    pending++;
    enlarged=false;
    close();
    apply(timing);
  }
  on(opener,'click',()=>menu.hidden?open():close());
  on(document,'pointerdown',e=>{
    if(!menu.hidden && !menu.contains(e.target) && !opener.contains(e.target)) close();
  },{capture:true});
  on(host,'keydown',e=>{
    if(!menu.hidden&&e.key==='Escape') { e.preventDefault();e.stopPropagation();close(true); }
  },{capture:true});
  on(menu,'click',e=>{
    const b=e.target.closest('button');
    if(!b) return;
    e.stopPropagation();
    const {tree}=state();
    if(b.dataset.sample) {
      try { change(projectionSample(tree,b.dataset.sample)); }
      catch(error) { get('timing-error').textContent=error.message; }
    } else if(b===get('timing-off')) change(null);
    else if(b===get('timing-save')) {
      const payload=timingTemplate(tree,surface.level==='source'?surface.source:null);
      const a=document.createElement('a');
      a.href=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));
      a.download=tree.model+'-s'+(tree.step+1)+'-l'+(tree.layer+1)+'-'+payload.atlas.site+'-timing.json';
      a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    } else if(b===get('timing-load')) file.click();
  });
  on(file,'change',async()=>{
    const f=file.files[0];
    if(!f) return;
    file.value='';
    const id=++pending;
    const {tree}=state(), scope=surface.sheet;
    try {
      if(f.size>8*1024*1024) throw Error('请只保留这个调用的记录，文件上限为 8 MiB。');
      const data=JSON.parse(await f.text());
      if(id!==pending || signal.aborted) return;
      if(state().tree!==tree || scope!==surface.sheet) throw Error('视图已改变，请在目标位置重新导入。');
      change(readTiming(data,tree,surface.level==='source'?surface.source:null));
    } catch(error) {
      if (id===pending) get('timing-error').textContent=error instanceof SyntaxError?'无法读取 JSON 文件。':error.message;
    }
  });
  on(lens,'click',()=>{enlarged=!enlarged;sync();});
  on(axis,'click',e=>{
    const g=e.target.closest('[data-time-event]');
    if(g) visit(state().timing.events[Number(g.dataset.timeEvent)]);
  });
  return {sync,close};
}
