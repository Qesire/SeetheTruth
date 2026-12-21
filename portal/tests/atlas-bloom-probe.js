// Loaded by the browser suite only. Sample the painted SVG paths and
// outlines in CSS pixels. This is intentionally independent of pose().
drawing=>{
  const live=()=>drawing.querySelector('[data-live=true]');
  const outline=el=>el.querySelector('[data-body],rect').getBoundingClientRect();
  function point(selector,fx,fy) {
    const r=outline(live().querySelector(selector));
    const x=Math.round(r.left+fx*r.width),y=Math.round(r.top+fy*r.height);
    return {x,y,fx:(x-r.left)/r.width,fy:(y-r.top)/r.height};
  }
  function rail(key,fraction) {
    const el=live().querySelector('[data-read="'+key+'"]');
    const [x,a,b]=el.dataset.rail.split(' ').map(Number);
    const p=new DOMPoint(x,a+(b-a)*fraction),r=drawing.getBoundingClientRect();
    drawing.scrollBy(0,p.matrixTransform(el.getScreenCTM()).y-r.top-r.height/2);
    const q=p.matrixTransform(el.getScreenCTM());
    return {x:Math.round(q.x),y:Math.round(q.y),key};
  }
  // The geometry cases specify the same scale ratios as the original
  // traces (0.003 log units per unit). Deliver the required distance as
  // individual, realistic packets, never as one enormous jump.
  function wheel({x,y},units) {
    const el=document.elementFromPoint(x,y);
    const pixels=units*3.75, count=Math.ceil(Math.abs(pixels)/110);
    for(let i=0;i<count;i++) {
      el.dispatchEvent(new WheelEvent('wheel',{clientX:x,clientY:y,deltaY:pixels/count,bubbles:true,cancelable:true}));
    }
  }
  function distance(path,{x,y}) {
    const matrix=path.getScreenCTM().inverse();
    const p=new DOMPoint(x,y).matrixTransform(matrix);
    const pen=document.createElement('canvas').getContext('2d');
    const geometry=new Path2D(path.getAttribute('d'));
    pen.lineCap=pen.lineJoin='round';
    let l=0,h=100;
    for(let i=0;i<14;i++) {
      const r=(l+h)/2;
      pen.lineWidth=2*r*matrix.a;
      if(pen.isPointInStroke(geometry,p.x,p.y)) h=r;
      else l=r;
    }
    return h;
  }
  function frame(pin) {
    const sheet=live(),overlay=drawing.querySelector('.af-bloom');
    const data={level:drawing.dataset.level,active:sheet.dataset.figure,
      moving:drawing.querySelector('.af-paper').hasAttribute('data-moving'),
      lifetime:drawing.closest('[data-rt-flow]').querySelector('[data-value-span]').parentElement.title};
    if(overlay) {
      data.pair=overlay.dataset.from+'/'+overlay.dataset.to;
      data.phase=Number(overlay.dataset.phase);
      data.branches=Array.from(overlay.querySelectorAll('[data-trunk="m-norm/m-qkv"]'),g=>g.dataset.bloomWire);
      data.birth=overlay.querySelector('[data-bloom-life]')?.dataset.bloomLife;
      data.last=overlay.querySelector('[data-bloom-life]')?.dataset.lastAt;
      if(data.pair==='ops/source' && data.phase>.4 && data.phase<.86) {
        const life=overlay.querySelector('[data-bloom-life]');
        const chosen=overlay.querySelector('[data-chosen]');
        if(life && chosen) {
          const box=outline(chosen),birth=life.querySelector('rect').getBoundingClientRect();
          data.writeError=Math.abs(birth.y+birth.height/2-box.y-box.height/2);
          const peer=overlay.querySelector('[data-bloom-node="i3"]');
          const dot=life.querySelector('circle');
          if(chosen.parentElement.dataset.bloomNode==='i0' && peer && dot) {
            const dest=outline(peer),read=dot.getBoundingClientRect();
            data.readError=Math.abs(read.y+read.height/2-dest.y-dest.height/2);
          }
        }
      }
      if(overlay.hasAttribute('data-same-life')) {
        data.opacity=1;
        for(let g=overlay.querySelector('[data-bloom-life]');g!==drawing;g=g.parentElement)
          data.opacity*=Number(getComputedStyle(g).opacity);
      }
      if(overlay.hasAttribute('data-same-clock')) {
        data.axes=[...drawing.querySelectorAll('[data-clock-axis],[data-bloom-axis]')]
          .filter(g=>getComputedStyle(g).visibility==='visible').length;
        // The viewport creates marks lazily. Compare positions, not DOM insertion order.
        data.marks=[...overlay.querySelectorAll('[data-clock-mark]')].filter(el=>el.style.display!=='none')
          .sort((a,b)=>a.getBoundingClientRect().top-b.getBoundingClientRect().top)
          .map(el=>Number(el.dataset.clockMark));
      }
    }
    if(pin.key) {
      const target=overlay?.querySelector('[data-bloom-focus]');
      if(target) data.tracked=target.dataset.bloomWire;
      const paths=overlay?
        (target?[target]:[...overlay.querySelectorAll('[data-trunk="'+pin.key+'"]')]).filter(g=>g.style.display!=='none')
          .map(g=>g.lastElementChild):
        [...sheet.querySelectorAll('[data-read="'+pin.key+'"],[data-read="entry/qrope"],[data-read="entry/krope"]')];
      data.error=Math.min(100,...paths.map(path=>distance(path,pin)));
    } else {
      const el=overlay?.querySelector('[data-chosen]')||sheet.querySelector('[aria-pressed="true"]');
      const r=outline(el);
      data.error=Math.hypot(r.left+pin.fx*r.width-pin.x,r.top+pin.fy*r.height-pin.y);
      data.parent=el.parentElement.dataset.parent;
      data.child=el.parentElement.dataset.bloomNode;
    }
    return data;
  }
  window.bloomProbe={point,rail,wheel,frame};
}
