// This is a reading aid, not a performance trace. Advance by source tick:
// a chunk producing several siblings gets a single frame. Never continue
// into an unrelated call or start replay without an explicit user action.
export function createPlayback(host,surface,choose,signal) {
  const button=host.querySelector('[data-play-source]');
  let timer;
  function paint(playing) {
    host.toggleAttribute('data-playing',playing);
    button.setAttribute('aria-pressed',String(playing));
    button.textContent=playing?'Ⅱ 暂停':'▶ 本段';
    button.title=playing?'暂停逐步播放':'从当前步骤播放到本段结束。同次拆分一起亮起，间隔不表示耗时。';
    button.setAttribute('aria-label',playing?'暂停播放':'按源码顺序播放本段');
  }
  function stop() {
    if (!timer) return;
    clearTimeout(timer);
    timer=null;
    paint(false);
  }
  function advance() {
    if (surface.level!=='source'||document.hidden||signal.aborted) return stop();
    const {instruction,source}=surface;
    const row=source.rows[instruction.rank+1];
    if (!row) return stop();
    const next=instruction.origin?source.nodes.get('i0'):row[0];
    choose(next.id);
    if (!timer) return;
    if (!source.rows[next.rank+1]) return stop();
    timer=setTimeout(advance,1050);
  }
  paint(false);
  button.addEventListener('click',()=>{
    if (timer) return stop();
    if (surface.level!=='source') return;
    const {instruction,source}=surface;
    if (!source.rows[instruction.rank+1]||instruction.origin) choose('i0');
    paint(true);
    timer=setTimeout(advance,1050);
  },{signal});
  const cancel=e=>{if (timer && !button.contains(e.target)) stop();};
  for (const key of ['click','change','input','pointerdown','wheel','keydown','touchstart'])
    host.addEventListener(key,cancel,{capture:true,passive:true,signal});
  document.addEventListener('visibilitychange',stop,{signal});
  signal.addEventListener('abort',stop,{once:true});
  return {stop};
}
