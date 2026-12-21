// One flight per resource, shared by the overview and both model views.
// A failed module can remain in the browser's module map for this document.
// Change only the retry URL, and keep the first request cacheable.
const pauses = [650, 1600, 3600];

function wait(signal, ms) {
  return new Promise((resolve, reject) => {
    let timer;
    const clear = () => {
      clearTimeout(timer);
      window.removeEventListener('online', done);
      signal.removeEventListener('abort', cancel);
    };
    function done() { clear(); resolve(); }
    function cancel() { clear(); reject(signal.reason); }
    if (signal.aborted) return cancel();
    signal.addEventListener('abort', cancel, { once: true });
    window.addEventListener('online', done, { once: true });
    if (ms != null) timer = setTimeout(done, ms);
  });
}

// Native import() cannot be cancelled. Stop awaiting an unresponsive URL
// and let only the winning request publish its value. Fetch-based readers
// additionally cancel the network request through the per-attempt signal.
async function request(url, signal, load) {
  const attempt = new AbortController();
  const cancel = () => attempt.abort();
  signal.addEventListener('abort', cancel, { once: true });
  window.addEventListener('offline', cancel, { once: true });
  const timer = setTimeout(cancel, 45000);
  try {
    const stopped = new Promise((_, reject) => {
      attempt.signal.addEventListener('abort', () => reject(attempt.signal.reason), { once: true });
    });
    return await Promise.race([load(url, attempt.signal), stopped]);
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', cancel);
    window.removeEventListener('offline', cancel);
  }
}

export function atlasResource(path, signal, load = url => import(/* @vite-ignore */ url)) {
  const url = new URL(path, document.baseURI);
  const local = url.protocol === 'blob:' && (location.protocol === 'file:' || url.origin === location.origin);
  if (!local && (!/^https?:$/.test(url.protocol) || url.origin !== location.origin)) {
    throw new Error('资源必须与图谱同源');
  }
  let flight, value, serial = 0, state = '';
  const listeners = new Set();
  function report(message) {
    state = message;
    for (const callback of listeners) callback(message);
  }
  async function fetchResource() {
    for (let attempt = 0; ; ) {
      if (!local && navigator.onLine === false) {
        report('网络已断开，恢复连接后自动继续。');
        await wait(signal);
      }
      signal.throwIfAborted();
      report(attempt ? '正在重试加载（' + attempt + '/' + pauses.length + '）…' : '正在加载…');
      const next = new URL(url);
      if (serial && !local) next.searchParams.set('atlas-retry', String(serial));
      try {
        const result = await (local ? load(next.href) : request(next.href, signal, load));
        signal.throwIfAborted();
        value = result;
        report('');
        return result;
      } catch (error) {
        serial++;
        if (signal.aborted || local) throw error;
        if (navigator.onLine === false) continue;
        if (attempt >= pauses.length) throw error;
        report('传输中断，即将自动重试…');
        await wait(signal, pauses[attempt++]);
      }
    }
  }
  function get(callback) {
    if (signal.aborted) return Promise.reject(signal.reason);
    if (value) return Promise.resolve(value);
    if (callback) listeners.add(callback);
    if (!flight) {
      flight = fetchResource().finally(() => { flight = null; listeners.clear(); });
    } else if (callback) callback(state);
    return flight;
  }
  return { get, warm: () => get().catch(() => {}), get ready() { return !!value; },
    get current() { return value; } };
}

// Keep the reading position for each node. A new selection invalidates
// any delayed render from the previous node, even if the host is reused.
export function readingSlot(resource, signal) {
  const positions = new Map();
  let ticket = 0;
  return function read(host, key, options) {
    const request = ++ticket;
    const active = () => request === ticket && !signal.aborted && host.isConnected;
    const show = mod => {
      if (active()) mod.show(host, {
        bookmark: positions.get(key), ...options,
        remember: bookmark => positions.set(key, bookmark),
      });
    };
    if (resource.ready) return show(resource.current);
    host.hidden = false;
    host.textContent = '正在读取讲义…';
    resource.get().then(show, () => {
      if (!active()) return;
      host.innerHTML = '<button type="button" data-read-retry>讲义加载中断，点此重试</button>';
      host.firstElementChild.onclick = () => read(host, key, options);
    });
  };
}

// A direct link paints the selected operation before warming the lab. At
// the root, allow the atlas a paint before competing with its critical path.
export function afterPaint(signal, fn) {
  let frame, idle;
  function cancel() {
    cancelAnimationFrame(frame);
    if (idle != null) {
      if (window.cancelIdleCallback) window.cancelIdleCallback(idle);
      else clearTimeout(idle);
    }
  }
  const run = () => {
    signal.removeEventListener('abort', cancel);
    if (!signal.aborted) fn();
  };
  signal.addEventListener('abort', cancel, { once: true });
  frame = requestAnimationFrame(() => {
    frame = requestAnimationFrame(() => {
      idle = window.requestIdleCallback ? window.requestIdleCallback(run, { timeout: 900 }) : setTimeout(run, 48);
    });
  });
}

export function atlasResources(root, signal) {
  const workbench = atlasResource(root.dataset.workbench, signal);
  const runtime = atlasResource(root.dataset.runtime, signal);
  const readings = atlasResource(root.dataset.readings, signal);
  let scheduled = false;
  function warm() {
    if (scheduled || navigator.connection?.saveData || location.protocol === 'file:') return;
    scheduled = true;
    afterPaint(signal, () => {
      runtime.warm();
      workbench.warm();
      readings.warm();
    });
  }
  return { workbench, runtime, readings, warm };
}
