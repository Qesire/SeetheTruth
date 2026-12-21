import { atlasResource } from './atlas-resources.js';
import { executionSearch, mathRequest } from './atlas-math.js';
import { createConcordance, stepAt } from './atlas-concordance.js';

// Own the reading column for the lifetime of the workbench. Changing an
// operation redraws the diagram and inspector, never the open article.
export function createFolio(host, {base,model,signal,readings,point,neighbors,visit,address,swap,leave,trail=[]}) {
  host.innerHTML = `<header class="ar-header">
    <div class="ar-heading"><button type="button" data-book-close>← 操作</button>
      <button type="button" data-book-back aria-label="返回引用前的段落" hidden>↶ 前文</button>
      <span>随图精读</span>
      <button type="button" data-book-home>篇首</button>
      <button type="button" data-book-lab>实验</button>
      <button type="button" data-book-sync aria-pressed="true" title="暂停或恢复段落与图谱之间的同步">联动开</button>
    </div>
    <select aria-label="切换全文" data-volume></select>
    <div class="ar-toc"><select aria-label="跳到章节" data-chapter-index></select></div>
    <div class="ar-meter"><i></i></div>
  </header>
  <div data-book-message role="status" hidden></div>
  <div class="ar-scroll" tabindex="0" data-book-scroll aria-label="连续阅读讲义和推导">
    <article data-book-body></article>
    <div class="ar-end">全文完</div>
  </div>
  <footer>
   <div class="ar-current-path" data-book-route></div>
   <div class="ar-bottom">
    <button type="button" data-book-prev aria-label="上一段" title="上一段">↑</button>
    <button type="button" data-book-next aria-label="下一段" title="下一段">↓</button>
    <button type="button" data-book-here title="重新居中当前段落和气泡"></button>
    <a data-book-source rel="noopener noreferrer" target="_blank"></a>
   </div>
  </footer>`;
  const get=k=>host.querySelector('[data-'+k+']');
  const body=get('book-body'), scroller=get('book-scroll'), select=get('volume');
  const contents=get('chapter-index'), foot=get('book-here'), sync=get('book-sync');
  const prev=get('book-prev'), next=get('book-next'), src=get('book-source');
  const route=get('book-route'), back=get('book-back');
  const status=get('book-message'), frame=host.parentElement;
  const meter=host.querySelector('.ar-meter i');
  const cache=new Map(), history=new Map();
  let index,books,book,steps=[],items=[],positions=[],current=-1,revision=0;
  let fittedWidth;
  let enabled=true, driving=false, pinned, raf, layout, delay, last, bookmark;
  const listen=(el,type,fn)=>el.addEventListener(type,fn,{signal});
  const visible=()=>!host.hidden && !signal.aborted;
  const ready=()=>visible() && !!book && !host.hasAttribute('aria-busy');
  const centre=()=>Math.min(116,scroller.clientHeight*.25);
  const item=()=>steps[current];
  const saved=()=>book && item()?{id:book.id,line:item().line}:null;
  async function fetchBook(id, notify) {
    // Both URLs and inline script ids must come from the reviewed catalogue.
    if (!index.catalog.has(id)) throw Error('未知讲义');
    let data;
    if (location.protocol==='file:') {
      data=JSON.parse(document.getElementById('atlas-volume-'+id).textContent);
    } else {
      if (!cache.has(id)) {
        const url=new URL(base+'runtime/atlas-books/'+id+'.json',location.href);
        cache.set(id,atlasResource(url,signal,async (href,attempt)=>{
          const response=await fetch(href,{mode:'same-origin',redirect:'error',signal:attempt});
          if (!response.ok) throw Error('讲义暂时不可用');
          const data=await response.json();
          if (data.id!==id || !data.steps?.length || !data.html) throw Error('缺少讲义正文');
          return data;
        }));
      }
      data=await cache.get(id).get(notify);
    }
    return data;
  }
  function menu() {
    const groups=new Map();
    for (const volume of index.catalog.values()) {
      const label=volume.essay?'结构推导':volume.model==='shared'?'跨模型分析':model==='wan'?'Wan 讲义与分析':'H3 讲义与分析';
      if(!groups.has(label)) {
        const group=document.createElement('optgroup');
        group.label=label;
        select.append(group);
        groups.set(label,group);
      }
      groups.get(label).append(new Option(volume.title,volume.id));
    }
  }
  function remember() {
    if (!ready()) return;
    const spot=mathRequest(executionSearch(location));
    if (!spot || !item()) return;
    // A link can lead to the other model. Keep only its small address,
    // never an outgoing workbench or an article's DOM.
    trail.push({...spot,book:book.id,at:item().line,title:book.title});
    if (trail.length>24) trail.shift();
    syncUI();
  }
  function returnToText() {
    const prior=trail.pop();
    if (!prior) return;
    if (prior.model===model) {
      enabled=true;
      syncUI();
      open({id:prior.book,line:prior.at});
    } else swap(prior.model,prior.book,prior);
  }
  function syncUI() {
    back.hidden=!trail.length;
    back.title=trail.length?'回到「'+trail.at(-1).title+'」第 '+trail.at(-1).at+' 行':'';
    host.toggleAttribute('data-coupled',enabled);
    sync.setAttribute('aria-pressed',String(enabled));
    sync.textContent=enabled?'跟随阅读':'已暂停';
  }
  function measure() {
    if (!ready()) return;
    if(fittedWidth!==body.clientWidth) {
      fittedWidth=body.clientWidth;
      // Fit modest overhangs such as a final punctuation mark. Preserve a
      // legible lower bound for matrices and let their own viewport scroll.
      const displays=[...body.querySelectorAll('.ar-equation .katex-display')];
      displays.forEach(el=>el.style.removeProperty('--ar-size'));
      const scales=displays.map(el=>Math.max(.82,Math.min(1,(el.parentElement.clientWidth-2)/el.scrollWidth)));
      displays.forEach((el,i)=>{ if(scales[i]<.997) el.style.setProperty('--ar-size',scales[i]); });
    }
    const y=scroller.getBoundingClientRect().top-scroller.scrollTop+scroller.clientTop;
    positions=items.map(el=>el.getBoundingClientRect().top-y);
    host.style.setProperty('--ar-tail',Math.max(12,scroller.clientHeight-centre()-50)+'px');
  }
  function moveScroll() {
    if (!item()) return;
    scroller.scrollTop=current===0 ? 0 : Math.max(0,positions[current]-centre());
    pinned=scroller.scrollTop;
  }
  function refresh() {
    const selected=item(), here=point();
    if(!selected || !here) return;
    const chapter=book.headings.filter(h=>h.line<=selected.line).at(-1);
    contents.value=String(chapter?.line || 1);
    contents.title=chapter?.title||book.title;
    prev.disabled=current===0;
    next.disabled=current===steps.length-1;
    meter.style.transform='scaleX('+((current+1)/steps.length)+')';
    host.dataset.bookLine=selected.line;
    host.dataset.bookOp=selected.op;
    host.dataset.bookFocus=here.id;
    const {inputs,outputs}=neighbors();
    function edge(peers,key) {
      if(!peers.length) return;
      const el=document.createElement('button');
      el.type='button';
      el.dataset.readHop=peers[0].id;
      el.dataset.edgeSide=key;
      el.title=(key==='input'?'读取自 ':'交给 ')+peers.map(n=>n.label).join('、');
      el.textContent=peers[0].label;
      if(peers.length===1) return el;
      // All immediate reads are highlighted. Offer the less local ones too,
      // including a residual or long-lived conditioning value offscreen.
      const group=document.createElement('span');
      group.className='ar-hop';
      const others=document.createElement('select');
      others.dataset.edgeSide=key;
      others.dataset.moreHops='';
      others.setAttribute('aria-label',key==='input'?'选择其他输入':'选择其他下游操作');
      others.title=el.title;
      others.add(new Option('+'+(peers.length-1),''));
      others.options[0].disabled=true;
      for(const p of peers.slice(1)) others.add(new Option(p.label,p.id));
      group.append(el,others);
      return group;
    }
    const center=document.createElement('strong');
    center.textContent=here.label;
    const input=edge(inputs,'input'), output=edge(outputs,'output');
    route.replaceChildren(...(input?[input,' → ']:[]),center,...(output?[' → ',output]:[]));
    foot.textContent=(current+1)+' / '+steps.length+'　'+(enabled?'定位当前段':here.label);
    src.hidden=!book.href;
    src.textContent='原文 '+selected.line+' ↗';
    if (book.href) src.href=book.href+'#L'+selected.line+(selected.end>selected.line?'-L'+selected.end:'');
    history.set(book.id,selected.line);
    address();
  }
  function follow(i, move, drive, force=false) {
    if (!ready() || !steps[i]) return;
    clearTimeout(delay);
    if (i!==current) {
      items[current]?.removeAttribute('aria-current');
      current=i;
      items[i].setAttribute('aria-current','step');
    }
    if(move) moveScroll();
    if(drive && enabled && (force || point()?.id!==item().op)) {
      driving=true;
      try { visit(item().op); last=point()?.id; } finally { driving=false; }
    }
    refresh();
  }
  function scroll() {
    if (!ready() || raf) return;
    raf=requestAnimationFrame(()=>{
      raf=0;
      if (!ready() || !positions.length) return;
      const top=scroller.scrollTop;
      if (pinned!=null && Math.abs(top-pinned)<1) return;
      pinned=null;
      const at=top+centre()+1;
      let a=0,b=positions.length;
      while(a<b) {
        const i=(a+b)>>1;
        if (positions[i]<=at) a=i+1; else b=i;
      }
      const i=top<1?0:Math.max(0,a-1);
      clearTimeout(delay);
      if(i===current) return;
      // Never regenerate intermediate graphs during a rapid scrollbar drag.
      delay=setTimeout(()=>follow(i,false,true),66);
    });
  }
  function resize() {
    if (!ready() || layout) return;
    layout=requestAnimationFrame(()=>{
      layout=0;
      if (!ready()) return;
      const top=scroller.scrollTop;
      const offset=positions[current]-top;
      // Font settlement can race the reader's first wheel event. Only pin
      // a correction of our own scroll, never an unprocessed manual scroll.
      const scrolling=!!raf || (pinned!=null && Math.abs(top-pinned)>=1);
      measure();
      if (scrolling) { pinned=null; scroll(); return; }
      if (Number.isFinite(offset)) {
        scroller.scrollTop=positions[current]-offset;
        pinned=scroller.scrollTop;
      }
    });
  }
  function resetMotion() {
    clearTimeout(delay);
    cancelAnimationFrame(raf);
    cancelAnimationFrame(layout);
    layout=raf=0;
  }
  function paint(data) {
    fittedWidth=0;
    book=data;
    host.dataset.volumeId=data.id;
    select.value=data.id;
    select.title=data.title;
    contents.replaceChildren();
    if (data.headings[0]?.line!==1) contents.add(new Option('引言','1'));
    for (const h of data.headings)
      contents.add(new Option((h.depth>2?'　':'')+h.title,String(h.line)));
    // Static HTML comes exclusively from the pinned Markdown compiler.
    body.innerHTML=data.html;
    steps=index.bind(data);
    items=[...body.querySelectorAll('[data-paragraph]')];
    if (!steps.length || items.length!==steps.length) throw Error('讲义行号不符');
    current=-1;
    for (const a of body.querySelectorAll('[data-volume-link]')) {
      a.removeAttribute('target');
      a.title='在侧栏继续阅读';
    }
  }
  async function open(request={}) {
    const ticket=++revision;
    const live=()=>visible() && ticket===revision;
    resetMotion();
    if(!visible()) { enabled=true;syncUI(); }
    const same=ready() && request.id===book.id;
    host.hidden=false;
    frame.setAttribute('data-reading-book','');
    if (!same) {
      // The narrower drawing can trigger a complete refit before the JSON
      // arrives. Repainting the same selection must not change the book.
      last=point()?.id;
      host.setAttribute('aria-busy','true');
      status.hidden=false;
      status.textContent='正在打开讲义…';
    }
    try {
      if(!index) {
        const module=await readings.get();
        if (!live()) return;
        books=module.books;
        index=createConcordance(books,model);
        menu();
      }
      const n=point();
      // The toolbar starts from the selected bubble. A guide's own
      // button instead keeps the explicitly chosen section of that guide.
      const target=request.matchPoint?index.locate(n,request.id,1,request.range):null;
      const id=target?.id || (index.catalog.has(request.id)?request.id:index.locate(n).id);
      let line=target?.line || request.line || 0;
      if(!line && request.range) {
        const anchor=index.locate(n,id,1,request.range);
        line=anchor.id===id && inSection(anchor.line,request.range)?anchor.line:Number(request.range.split('-')[0]);
      }
      if(!line) line=history.get(id) || 1;
      if(!same) {
        const data=await fetchBook(id,message=>{if (live() && message) status.textContent=message;});
        if (!live()) return;
        paint(data);
        host.removeAttribute('aria-busy');
        status.hidden=true;
        measure();
        document.fonts?.ready.then(()=>{if(live()){fittedWidth=0;resize();}});
      }
      if (!live()) return;
      if(request.fragment) line=book.headings.find(h=>h.slug===request.fragment)?.line||line;
      const start=stepAt(steps,line);
      const anchor=index.locate(n,id,line);
      const linked=request.restore && (n.id===steps[start].op ||
        anchor.id===id && stepAt(steps,anchor.line)===start);
      follow(start,true,!request.fromGraph && !linked,true);
      last=point()?.id;
      if(request.matchPoint || !request.fromGraph ||
          !host.contains(document.activeElement) && !document.activeElement.closest('[data-drawing]')) {
        scroller.focus({preventScroll:true});
      }
    } catch (error) {
      if (!live()) return;
      status.hidden=false;
      status.textContent='讲义加载中断，图谱仍可操作。';
      const button=document.createElement('button');
      button.type='button';
      button.textContent='重试';
      button.onclick=()=>open(request);
      status.append(button);
    }
  }
  function fromGraph(n, explicit=false) {
    if (!visible() || driving || !enabled || !index) return;
    if (!explicit && n.id===last) return;
    last=n.id;
    resetMotion();
    const anchor=index.locate(n,book?.id,item()?.line);
    if (!ready() || anchor.id!==book.id) {
      open({...anchor,fromGraph:true});
      return;
    }
    const matching=[];
    for(let i=0;i<steps.length;i++) if(steps[i].op===anchor.op) matching.push(i);
    const i=matching.length?matching.reduce((a,b)=>Math.abs(b-current)<Math.abs(a-current)?b:a):stepAt(steps,anchor.line);
    follow(i,true,false);
  }
  function close(lab=false) {
    if(!visible())return;
    bookmark=saved() || bookmark;
    revision++;
    resetMotion();
    host.hidden=true;
    frame.removeAttribute('data-reading-book');
    host.removeAttribute('aria-busy');
    status.hidden=true;
    select.value=book?.id||'';
    leave(lab);
    address();
  }
  function inSection(line,range) {
    const [first,last]=range.split('-').map(Number);
    return first<=line && line<=last;
  }
  function resume(request) {
    if (bookmark && (request.matchPoint || request.id===bookmark.id) && last===point()?.id &&
        (!request.range || request.matchPoint || inSection(bookmark.line,request.range))) {
      open({...bookmark,restore:true});
      return;
    }
    open({...request,fromGraph:!!request.matchPoint});
  }
  listen(scroller,'scroll',scroll);
  listen(host,'keydown',e=>{
    if(e.key==='Escape' && !e.target.matches('select')) {
      e.stopPropagation(); e.preventDefault(); close();
    }
  });
  listen(select,'change',()=>{
    if (select.value!==book?.id) remember();
    open({id:select.value});
  });
  listen(contents,'change',()=>follow(stepAt(steps,Number(contents.value)),true,true,true));
  listen(route,'change',e=>{
    if(e.target.matches('[data-more-hops]') && e.target.value) visit(e.target.value);
  });
  listen(host,'click',e=>{
    const a=e.target.closest('a[data-volume-link]');
    if(a && !e.metaKey && !e.ctrlKey && !e.shiftKey) {
      e.preventDefault();
      const id=a.dataset.volumeLink, line=Number(a.hash.match(/^#L(\d+)/)?.[1]) || 1;
      const fragment=decodeURIComponent(a.hash.slice(1));
      remember();
      if(index.catalog.has(id)) open({id,line,fragment});
      else if(books[id]) swap(books[id].model,id,{at:line,fragment});
      return;
    }
    const button=e.target.closest('button');
    if(button) {
      const d=button.dataset;
      if(d.readHop) { visit(d.readHop);return; }
      if('bookBack' in d) { returnToText();return; }
      if('bookClose' in d || 'bookLab' in d) return close('bookLab' in d);
      if('bookSync' in d) {enabled=!enabled;syncUI();if(enabled) follow(current,false,true,true);}
      if('bookPrev' in d) follow(current-1,true,true,true);
      if('bookNext' in d) follow(current+1,true,true,true);
      if('bookHome' in d) follow(0,true,true,true);
      if('bookHere' in d) {enabled=true;syncUI();follow(current,true,true,true);}
      return;
    }
    const el=e.target.closest('[data-paragraph]');
    if(el && !e.target.closest('a') && !getSelection()?.toString()) follow(items.indexOf(el),false,true,true);
  });
  syncUI();
  const observer=new ResizeObserver(resize);
  observer.observe(body);
  observer.observe(scroller);
  signal.addEventListener('abort',()=>{ revision++;resetMotion();observer.disconnect(); },{once:true});
  return {open,resume,close,fromGraph,get active(){return visible();},get location(){return ready()?saved():null;}};
}
