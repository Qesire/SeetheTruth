const MIN_ZOOM = 0.18;
const MAX_ZOOM = 3.2;
const LOD_FAR = 0.55;
const LOD_NEAR = 0.85;
const ANCHOR_SELECTOR = '.rt-stage, .rt-block, .rt-tree-root, .rt-root';

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const lodFor = (zoom) => (zoom < LOD_FAR ? 'far' : zoom < LOD_NEAR ? 'mid' : 'near');

export function initResearchTree() {
  const root = document.querySelector('[data-rt]');
  if (!root) return;
  const viewport = root.querySelector('[data-rt-viewport]');
  const canvas = root.querySelector('[data-rt-canvas]');
  if (!viewport || !canvas) return;

  const mini = root.querySelector('[data-rt-mini]');
  const readout = root.querySelector('[data-rt-zoom]');
  const crumb = root.querySelector('[data-rt-crumb]');
  const frame = root.querySelector('[data-rt-frame]');
  const hud = root.querySelector('.rt-hud');
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const wide = window.matchMedia('(min-width: 1081px)');
  const columns = Array.from(root.querySelectorAll('.rt-tree, .rt-band'));

  const state = { x: 0, y: 0, z: 1 };
  const natural = { w: canvas.offsetWidth, h: canvas.offsetHeight };
  let blocks = [];
  let miniMap = { scale: 1, ox: 0, oy: 0 };
  let lodTimer = 0;
  let focused = null;

  const measure = () => {
    natural.w = canvas.offsetWidth;
    natural.h = canvas.offsetHeight;
    const base = canvas.getBoundingClientRect();
    blocks = Array.from(canvas.querySelectorAll(ANCHOR_SELECTOR)).map((el) => {
      const box = el.getBoundingClientRect();
      const tone = el.closest('.rt-tree-h3') ? 'h3' : el.closest('.rt-tree-wan') ? 'wan' : el.classList.contains('rt-root') ? 'root' : 'band';
      return {
        tone,
        x: (box.left - base.left) / state.z,
        y: (box.top - base.top) / state.z,
        w: box.width / state.z,
        h: box.height / state.z,
      };
    });
  };

  let frameTop = 0;

  const fitHeight = () => {
    if (!wide.matches) {
      if (frame) frame.style.top = '';
      viewport.style.height = '';
      return;
    }
    const masthead = document.querySelector('.masthead');
    frameTop = Math.round((masthead ? masthead.getBoundingClientRect().height : 0) + 10);
    if (frame) frame.style.top = `${frameTop}px`;
    const hudH = hud ? hud.getBoundingClientRect().height : 0;
    const flowTop = frame ? frame.getBoundingClientRect().top : frameTop;
    const full = Math.max(420, Math.round(window.innerHeight - frameTop - hudH - 14));
    const visible = Math.max(420, Math.round(window.innerHeight - flowTop - hudH - 14));
    viewport.style.height = `${Math.min(full, visible)}px`;
  };

  let docked = false;
  const dock = () => {
    if (docked || !wide.matches || !frame) return;
    docked = true;
    const flowTop = frame.getBoundingClientRect().top;
    if (flowTop <= frameTop + 1) return;
    const hudH = hud ? hud.getBoundingClientRect().height : 0;
    viewport.style.height = `${Math.max(420, Math.round(window.innerHeight - frameTop - hudH - 14))}px`;
    window.scrollTo({ top: window.scrollY + flowTop - frameTop, behavior: reduced.matches ? 'auto' : 'smooth' });
  };

  const clampPan = () => {
    const vw = viewport.clientWidth;
    const vh = viewport.clientHeight;
    const w = natural.w * state.z;
    const h = natural.h * state.z;
    const pad = 24;
    state.x = clamp(state.x, Math.min(0, vw - w) - pad, Math.max(0, vw - w) + pad);
    state.y = clamp(state.y, Math.min(0, vh - h) - pad, Math.max(0, vh - h) + pad);
  };

  const apply = (animate = false) => {
    clampPan();
    canvas.classList.toggle('is-animating', animate && !reduced.matches);
    canvas.style.transform = `translate3d(${state.x.toFixed(2)}px, ${state.y.toFixed(2)}px, 0) scale(${state.z.toFixed(4)})`;
    if (readout) readout.textContent = `${Math.round(state.z * 100)}%`;
    drawMini();
    window.clearTimeout(lodTimer);
    lodTimer = window.setTimeout(syncLod, 160);
  };

  const syncLod = () => {
    const next = lodFor(state.z);
    if (root.dataset.lod === next) return;
    const box = viewport.getBoundingClientRect();
    const cx = box.left + box.width / 2;
    const cy = box.top + box.height / 2;
    const hit = document.elementFromPoint(cx, cy);
    const anchor = (hit && !hit.closest('.rt-minimap') ? hit.closest(ANCHOR_SELECTOR) : null) ?? canvas;
    const before = anchor.getBoundingClientRect();
    const offsetX = before.left + before.width / 2 - cx;
    const offsetY = before.top + before.height / 2 - cy;

    root.dataset.lod = next;
    measure();

    const after = anchor.getBoundingClientRect();
    state.x += offsetX - (after.left + after.width / 2 - cx);
    state.y += offsetY - (after.top + after.height / 2 - cy);
    apply(false);
  };

  const zoomAt = (px, py, nextZoom, animate = false) => {
    const zoom = clamp(nextZoom, MIN_ZOOM, MAX_ZOOM);
    const ratio = zoom / state.z;
    state.x = px - (px - state.x) * ratio;
    state.y = py - (py - state.y) * ratio;
    state.z = zoom;
    apply(animate);
  };

  const labelOf = (el) => {
    const tree = el.closest('.rt-tree');
    const head = el.querySelector('h3, h2');
    const treeTitle = tree?.querySelector('.rt-tree-root h2')?.textContent.trim() ?? '';
    return [treeTitle, head ? head.textContent.trim() : ''].filter(Boolean).join(' · ') || '全图';
  };

  const setFocus = (el) => {
    if (focused) focused.classList.remove('is-focus');
    focused = el ?? null;
    root.classList.toggle('has-focus', Boolean(focused));
    if (focused) focused.classList.add('is-focus');
    columns.forEach((column) => column.classList.toggle('is-dim', Boolean(focused) && !column.contains(focused)));
    if (crumb) crumb.textContent = focused ? labelOf(focused) : '全图';
  };

  const focusOn = (el, pad = 56) => {
    if (!el) return;
    const base = canvas.getBoundingClientRect();
    const box = el.getBoundingClientRect();
    const lx = (box.left - base.left) / state.z;
    const ly = (box.top - base.top) / state.z;
    const lw = box.width / state.z;
    const lh = box.height / state.z;
    const vw = viewport.clientWidth;
    const vh = viewport.clientHeight;
    state.z = clamp(Math.min(vw / (lw + pad * 2), vh / (lh + pad * 2)), MIN_ZOOM, MAX_ZOOM);
    state.x = vw / 2 - (lx + lw / 2) * state.z;
    state.y = vh / 2 - (ly + lh / 2) * state.z;
    setFocus(el);
    apply(true);
  };

  const fitWidth = (animate = true) => {
    measure();
    state.z = clamp(viewport.clientWidth / natural.w, MIN_ZOOM, 1);
    state.x = Math.max(0, (viewport.clientWidth - natural.w * state.z) / 2);
    state.y = 0;
    setFocus(null);
    apply(animate);
  };

  const fitAll = (animate = true) => {
    root.dataset.lod = 'far';
    measure();
    const vw = viewport.clientWidth;
    const vh = viewport.clientHeight;
    state.z = clamp(Math.min(vw / natural.w, vh / natural.h), MIN_ZOOM, 1);
    state.x = (vw - natural.w * state.z) / 2;
    state.y = (vh - natural.h * state.z) / 2;
    setFocus(null);
    apply(animate);
  };

  const resetZoom = (animate = true) => {
    measure();
    const centerX = (viewport.clientWidth / 2 - state.x) / state.z;
    const centerY = (viewport.clientHeight / 2 - state.y) / state.z;
    state.z = 1;
    state.x = viewport.clientWidth / 2 - centerX;
    state.y = viewport.clientHeight / 2 - centerY;
    setFocus(null);
    apply(animate);
  };

  const drawMini = () => {
    if (!mini) return;
    const width = mini.clientWidth;
    const height = mini.clientHeight;
    if (!width || !height) return;
    const dpr = window.devicePixelRatio || 1;
    if (mini.width !== Math.round(width * dpr)) {
      mini.width = Math.round(width * dpr);
      mini.height = Math.round(height * dpr);
    }
    const ctx = mini.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const scale = Math.min(width / natural.w, height / natural.h);
    const ox = (width - natural.w * scale) / 2;
    const oy = (height - natural.h * scale) / 2;
    miniMap = { scale, ox, oy };

    const tone = { wan: '#2f5d8c', h3: '#6b5b95', band: '#b9782b', root: '#3a342b' };
    blocks.forEach((block) => {
      ctx.fillStyle = tone[block.tone] ?? '#3a342b';
      ctx.globalAlpha = block.tone === 'root' ? 0.85 : 0.5;
      ctx.fillRect(ox + block.x * scale, oy + block.y * scale, Math.max(1, block.w * scale), Math.max(1, block.h * scale));
    });
    ctx.globalAlpha = 1;
    const vx = ox + (-state.x / state.z) * scale;
    const vy = oy + (-state.y / state.z) * scale;
    const vw = (viewport.clientWidth / state.z) * scale;
    const vh = (viewport.clientHeight / state.z) * scale;
    ctx.fillStyle = 'rgba(179, 64, 47, .14)';
    ctx.fillRect(vx, vy, vw, vh);
    ctx.strokeStyle = '#b3402f';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(vx, vy, vw, vh);
  };

  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-rt-act]');
    if (button) {
      dock();
      const act = button.dataset.rtAct;
      const vw = viewport.clientWidth;
      const vh = viewport.clientHeight;
      if (act === 'in') zoomAt(vw / 2, vh / 2, state.z * 1.35, true);
      else if (act === 'out') zoomAt(vw / 2, vh / 2, state.z / 1.35, true);
      else if (act === 'width') fitWidth();
      else if (act === 'all') fitAll();
      else if (act === 'reset') resetZoom();
      return;
    }

    const focusButton = event.target.closest('[data-rt-focus]');
    if (focusButton) {
      dock();
      focusOn(focusButton.closest(ANCHOR_SELECTOR));
      return;
    }

    const jump = event.target.closest('.rt-jump a[href^="#"]');
    if (jump) {
      const target = canvas.querySelector(jump.getAttribute('href'));
      if (target) {
        event.preventDefault();
        dock();
        focusOn(target.closest('.rt-tree, .rt-band') ?? target, 72);
      }
    }
  });

  viewport.addEventListener(
    'wheel',
    (event) => {
      dock();
      if (event.ctrlKey || event.metaKey) {
        event.preventDefault();
        const box = viewport.getBoundingClientRect();
        zoomAt(event.clientX - box.left, event.clientY - box.top, state.z * Math.exp(-event.deltaY * 0.0022));
        return;
      }
      const beforeX = state.x;
      const beforeY = state.y;
      if (event.shiftKey) state.x -= event.deltaY;
      else {
        state.x -= event.deltaX;
        state.y -= event.deltaY;
      }
      clampPan();
      if (state.x !== beforeX || state.y !== beforeY) {
        event.preventDefault();
        apply(false);
      } else {
        state.x = beforeX;
        state.y = beforeY;
      }
    },
    { passive: false },
  );

  const pointers = new Map();
  let drag = null;
  let pinch = 0;

  viewport.addEventListener('pointerdown', (event) => {
    dock();
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.size === 2) {
      const [a, b] = Array.from(pointers.values());
      pinch = Math.hypot(a.x - b.x, a.y - b.y);
      drag = null;
      return;
    }
    if (event.button !== 0 || event.target.closest('a, button, summary, details, .rt-minimap')) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, originX: state.x, originY: state.y, moved: false };
    viewport.setPointerCapture(event.pointerId);
    viewport.classList.add('is-dragging');
  });

  viewport.addEventListener('pointermove', (event) => {
    if (!pointers.has(event.pointerId)) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });

    if (pointers.size === 2) {
      const [a, b] = Array.from(pointers.values());
      const distance = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinch > 0 && distance > 0) {
        const box = viewport.getBoundingClientRect();
        zoomAt((a.x + b.x) / 2 - box.left, (a.y + b.y) / 2 - box.top, state.z * (distance / pinch));
      }
      pinch = distance;
      return;
    }

    if (!drag || event.pointerId !== drag.id) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    state.x = drag.originX + dx;
    state.y = drag.originY + dy;
    apply(false);
  });

  const release = (event) => {
    pointers.delete(event.pointerId);
    if (pointers.size < 2) pinch = 0;
    if (drag && event.pointerId === drag.id) {
      drag = null;
      viewport.classList.remove('is-dragging');
    }
  };
  viewport.addEventListener('pointerup', release);
  viewport.addEventListener('pointercancel', release);

  viewport.addEventListener('dblclick', (event) => {
    if (event.target.closest('a, button, summary, details, .rt-minimap')) return;
    dock();
    const box = viewport.getBoundingClientRect();
    zoomAt(event.clientX - box.left, event.clientY - box.top, event.shiftKey ? state.z / 1.6 : state.z * 1.6, true);
  });

  viewport.addEventListener('keydown', (event) => {
    if (event.target.closest('a, button, summary, input, select, textarea')) return;
    dock();
    const vw = viewport.clientWidth;
    const vh = viewport.clientHeight;
    const step = 140 / state.z;
    switch (event.key) {
      case '+':
      case '=':
        zoomAt(vw / 2, vh / 2, state.z * 1.3, true);
        break;
      case '-':
      case '_':
        zoomAt(vw / 2, vh / 2, state.z / 1.3, true);
        break;
      case '0':
        resetZoom();
        break;
      case 'f':
      case 'F':
        fitAll();
        break;
      case 'Escape':
        setFocus(null);
        break;
      case 'ArrowUp':
        state.y += step;
        apply(false);
        break;
      case 'ArrowDown':
        state.y -= step;
        apply(false);
        break;
      case 'ArrowLeft':
        state.x += step;
        apply(false);
        break;
      case 'ArrowRight':
        state.x -= step;
        apply(false);
        break;
      default:
        return;
    }
    event.preventDefault();
  });

  if (mini) {
    mini.addEventListener('pointerdown', (event) => {
      dock();
      const box = mini.getBoundingClientRect();
      const px = (event.clientX - box.left - miniMap.ox) / miniMap.scale;
      const py = (event.clientY - box.top - miniMap.oy) / miniMap.scale;
      state.x = viewport.clientWidth / 2 - px * state.z;
      state.y = viewport.clientHeight / 2 - py * state.z;
      apply(true);
    });
  }

  window.addEventListener('beforeprint', () => {
    root.dataset.lod = 'near';
    canvas.style.transform = 'none';
  });
  window.addEventListener('afterprint', () => apply(false));

  new ResizeObserver(() => {
    measure();
    apply(false);
  }).observe(viewport);

  window.addEventListener('resize', () => {
    fitHeight();
    measure();
    apply(false);
  });

  let scrollTick = 0;
  window.addEventListener(
    'scroll',
    () => {
      if (scrollTick) return;
      scrollTick = window.requestAnimationFrame(() => {
        scrollTick = 0;
        fitHeight();
      });
    },
    { passive: true },
  );

  root.classList.add('is-ready');
  root.dataset.lod = 'near';
  fitHeight();
  fitWidth(false);
}
