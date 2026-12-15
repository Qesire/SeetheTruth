const MIN_ZOOM = 0.03;
const MAX_ZOOM = 3.2;
const NEAR_ZOOM = 0.65;
const MID_RADIUS = 64;
const PAD = 18;
const GAP = 16;

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

// 已放置气泡的最小包围圆（迭代逼近），用于每放一颗就重新居中。
const enclosing = (placed) => {
  let cx = 0;
  let cy = 0;
  placed.forEach((p) => {
    cx += p.x;
    cy += p.y;
  });
  cx /= placed.length || 1;
  cy /= placed.length || 1;
  let R = 0;
  for (let i = 0; i < 60; i += 1) {
    let far = placed[0];
    let farD = -1;
    for (const p of placed) {
      const d = Math.hypot(p.x - cx, p.y - cy) + p.item.r;
      if (d > farD) {
        farD = d;
        far = p;
      }
    }
    R = farD;
    const step = 1 / (i + 2);
    cx += (far.x - cx) * step;
    cy += (far.y - cy) * step;
  }
  return { cx, cy, R };
};

// 兄弟气泡定位：极坐标网格上找让包围圆最小的位置，每放一颗就整体重新居中。
const packSiblings = (items, gap) => {
  const placed = [];
  const order = [...items].sort((a, b) => b.r - a.r);
  for (const item of order) {
    if (!placed.length) {
      placed.push({ item, x: 0, y: 0 });
      continue;
    }
    const base = enclosing(placed);
    const span = base.R + item.r + gap;
    let best = null;
    const rings = 24;
    for (let ring = 0; ring <= rings; ring += 1) {
      const rho = (span * ring) / rings;
      const steps = ring === 0 ? 1 : Math.min(180, ring * 8);
      for (let k = 0; k < steps; k += 1) {
        const angle = (k / steps) * Math.PI * 2;
        const x = base.cx + Math.cos(angle) * rho;
        const y = base.cy + Math.sin(angle) * rho;
        let free = true;
        for (const q of placed) {
          if (Math.hypot(q.x - x, q.y - y) < q.item.r + item.r + gap) {
            free = false;
            break;
          }
        }
        if (!free) continue;
        let score = rho + item.r;
        for (const q of placed) score = Math.max(score, Math.hypot(q.x - x, q.y - y) + q.item.r);
        if (!best || score < best.score) best = { x, y, score };
      }
    }
    placed.push({ item, x: best ? best.x : base.cx, y: best ? best.y : base.cy });
    const next = enclosing(placed);
    placed.forEach((p) => {
      p.x -= next.cx;
      p.y -= next.cy;
    });
  }
  const R = placed.reduce((max, p) => Math.max(max, Math.hypot(p.x, p.y) + p.item.r), 0);
  return { placed, R };
};

const toneOf = (el) => {
  if (el.classList.contains('rt-b-wan')) return 'wan';
  if (el.classList.contains('rt-b-h3')) return 'h3';
  if (el.classList.contains('rt-b-root')) return 'root';
  return 'band';
};

export function initResearchTree() {
  const root = document.querySelector('[data-rt]');
  if (!root) return;
  const viewport = root.querySelector('[data-rt-viewport]');
  const canvas = root.querySelector('[data-rt-canvas]');
  const rootBubble = canvas?.querySelector('.rt-b-root');
  if (!viewport || !canvas || !rootBubble) return;

  const mini = root.querySelector('[data-rt-mini]');
  const readout = root.querySelector('[data-rt-zoom]');
  const crumb = root.querySelector('[data-rt-crumb]');
  const frame = root.querySelector('[data-rt-frame]');
  const hud = root.querySelector('.rt-hud');
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const wide = window.matchMedia('(min-width: 1081px)');
  const bubbles = Array.from(canvas.querySelectorAll('.rt-bubble'));

  const state = { x: 0, y: 0, z: 1 };
  const natural = { w: canvas.offsetWidth, h: canvas.offsetHeight };
  let blocks = [];
  const geometry = new Map();
  let miniMap = { scale: 1, ox: 0, oy: 0 };
  let focused = null;
  let dragMoved = false;

  /* ── 布局：自底向上量内容、定半径、圆堆积 ─────────────── */
  const layoutBubble = (el) => {
    const body = el.querySelector(':scope > .rt-b-body');
    const tag = el.querySelector(':scope > .rt-b-tag');
    const cap = el.querySelector(':scope > .rt-b-cap');
    const kidsBox = el.querySelector(':scope > .rt-b-kids');
    const kids = kidsBox ? Array.from(kidsBox.children).filter((child) => child.classList.contains('rt-bubble')) : [];
    const band = Math.max(tag ? tag.offsetHeight : 0, cap ? cap.offsetHeight : 0);
    const tagH = tag ? tag.offsetHeight : 0;
    const capH = cap ? cap.offsetHeight : 0;
    const childLayouts = kids.map(layoutBubble);
    let rv;
    if (childLayouts.length) {
      const packed = packSiblings(childLayouts.map((child) => ({ r: child.rf, layout: child })), GAP);
      packed.placed.forEach((spot) => {
        spot.item.layout.x = spot.x;
        spot.item.layout.y = spot.y;
      });
      rv = packed.R + PAD;
    } else {
      rv = Math.hypot(body ? body.offsetWidth : 0, body ? body.offsetHeight : 0) / 2 + PAD;
    }
    const overhang = tagH + capH;
    return { el, rv, rf: rv + overhang, band, tagH, capH, kids: childLayouts, x: 0, y: 0 };
  };

  const applyLayout = (node, cx, cy, out, ox = 0, oy = 0) => {
    const { el, rv } = node;
    el.style.width = `${rv * 2}px`;
    el.style.height = `${rv * 2}px`;
    el.style.left = `${cx - ox - rv}px`;
    el.style.top = `${cy - oy - rv}px`;
    el.style.setProperty('--band', `${node.band}px`);
    el.dataset.rv = String(Math.round(rv));
    geometry.set(el, { cx, cy, rv, tagH: node.tagH, capH: node.capH });
    out.push({ x: cx, y: cy, r: rv, tone: toneOf(el) });
    node.kids.forEach((kid) => applyLayout(kid, cx + kid.x, cy + kid.y, out, cx - rv, cy - rv));
  };

  const setLevel = (el, level) => {
    if (el.dataset.lv !== level) el.dataset.lv = level;
  };

  const layout = () => {
    root.classList.add('is-measuring');
    root.style.setProperty('--inv', '1');
    bubbles.forEach((el) => setLevel(el, 'near'));
    const tree = layoutBubble(rootBubble);
    const size = Math.ceil((tree.rf + 460) * 2);
    canvas.style.width = `${size}px`;
    canvas.style.height = `${size}px`;
    const out = [];
    applyLayout(tree, size / 2, size / 2, out);
    blocks = out;
    root.classList.remove('is-measuring');
    natural.w = size;
    natural.h = size;
  };

  /* ── 相机 ─────────────────────────────────────────────── */
  const measure = () => {
    natural.w = canvas.offsetWidth;
    natural.h = canvas.offsetHeight;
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
    // 视口中心始终落在画布内：任意气泡都能被居中，同时画布不会整块被拖出视野
    state.x = clamp(state.x, vw / 2 - w, vw / 2);
    state.y = clamp(state.y, vh / 2 - h, vh / 2);
  };

  const levelsFor = (zoom) => {
    const near = zoom >= NEAR_ZOOM;
    bubbles.forEach((el) => {
      const screen = Number(el.dataset.rv || 0) * zoom;
      setLevel(el, near ? 'near' : screen >= MID_RADIUS ? 'mid' : 'far');
    });
  };

  const updateLevels = () => levelsFor(state.z);

  const apply = (animate = false) => {
    clampPan();
    canvas.classList.toggle('is-animating', animate && !reduced.matches);
    canvas.style.transform = `translate3d(${state.x.toFixed(2)}px, ${state.y.toFixed(2)}px, 0) scale(${state.z.toFixed(4)})`;
    root.style.setProperty('--inv', (1 / state.z).toFixed(3));
    if (readout) readout.textContent = `${Math.round(state.z * 100)}%`;
    updateLevels();
    drawMini();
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
    const chain = [];
    let node = el;
    while (node && node.classList.contains('rt-bubble')) {
      const name = node.querySelector(':scope > .rt-b-tag .rt-b-name')?.textContent.trim()
        ?? node.querySelector(':scope > .rt-b-body .rt-node-title')?.textContent.trim();
      if (name) chain.unshift(name);
      node = node.parentElement?.closest('.rt-bubble') ?? null;
    }
    return chain.join(' · ') || '全图';
  };

  const setFocus = (el) => {
    if (focused) focused.classList.remove('is-focus');
    focused = el ?? null;
    root.classList.toggle('has-focus', Boolean(focused));
    if (focused) focused.classList.add('is-focus');
    bubbles.forEach((bubble) => {
      const related = !focused || bubble === focused || bubble.contains(focused) || focused.contains(bubble);
      bubble.classList.toggle('is-dim', Boolean(focused) && !related);
    });
    if (crumb) crumb.textContent = focused ? labelOf(focused) : '全图';
  };

  // 气泡连同标签在画布坐标系里的包围盒；标签高度随层级变化，所以量的是当前 DOM。
  const measureBox = (el) => {
    const base = canvas.getBoundingClientRect();
    const parts = [el, el.querySelector(':scope > .rt-b-tag'), el.querySelector(':scope > .rt-b-cap')]
      .filter(Boolean)
      .map((node) => node.getBoundingClientRect())
      .filter((box) => box.width > 0 && box.height > 0);
    if (!parts.length) return null;
    const left = Math.min(...parts.map((box) => box.left));
    const top = Math.min(...parts.map((box) => box.top));
    const right = Math.max(...parts.map((box) => box.right));
    const bottom = Math.max(...parts.map((box) => box.bottom));
    return {
      left: (left - base.left) / state.z,
      top: (top - base.top) / state.z,
      w: (right - left) / state.z,
      h: (bottom - top) / state.z,
    };
  };

  // 先按几何估一个缩放，切到该层级后再量实际包围盒，避免标签被裁掉。
  const frameFor = (el, pad, maxZoom) => {
    const vw = viewport.clientWidth;
    const vh = viewport.clientHeight;
    const geo = geometry.get(el);
    const geoBox = geo
      ? { left: geo.cx - geo.rv, top: geo.cy - geo.rv - geo.tagH, w: geo.rv * 2, h: geo.rv * 2 + geo.tagH + geo.capH }
      : { left: 0, top: 0, w: natural.w, h: natural.h };
    const fit = (box) => clamp(Math.min((vw - pad * 2) / box.w, (vh - pad * 2) / box.h), MIN_ZOOM, maxZoom);
    const z0 = fit(geoBox);
    root.style.setProperty('--inv', (1 / z0).toFixed(3));
    levelsFor(z0);
    const box = (geo ? measureBox(el) : null) ?? geoBox;
    const z = fit(box);
    return { z, x: vw / 2 - (box.left + box.w / 2) * z, y: vh / 2 - (box.top + box.h / 2) * z };
  };

  const focusOn = (el, pad = 84) => {
    const frame = frameFor(el, pad, MAX_ZOOM);
    state.z = frame.z;
    state.x = frame.x;
    state.y = frame.y;
    setFocus(el);
    apply(true);
  };

  const fitAll = (animate = true) => {
    measure();
    const frame = frameFor(rootBubble, 28, 1);
    state.z = frame.z;
    state.x = frame.x;
    state.y = frame.y;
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
      ctx.beginPath();
      ctx.arc(ox + block.x * scale, oy + block.y * scale, Math.max(1, block.r * scale), 0, Math.PI * 2);
      ctx.fillStyle = tone[block.tone] ?? '#3a342b';
      ctx.globalAlpha = block.tone === 'root' ? 0.12 : 0.35;
      ctx.fill();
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
      else if (act === 'all') fitAll();
      else if (act === 'reset') resetZoom();
      return;
    }

    const jump = event.target.closest('.rt-jump a[href^="#"]');
    if (jump) {
      const target = canvas.querySelector(jump.getAttribute('href'));
      if (target) {
        event.preventDefault();
        dock();
        focusOn(target, 96);
      }
      return;
    }

    if (dragMoved) return;
    if (event.target.closest('a, button, summary, details')) return;
    const bubble = event.target.closest('.rt-bubble');
    if (bubble && canvas.contains(bubble)) {
      dock();
      focusOn(bubble);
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
    dragMoved = false;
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
    dragMoved = true;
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
    bubbles.forEach((el) => setLevel(el, 'near'));
    const k = 700 / natural.w;
    canvas.style.transform = `scale(${k})`;
    viewport.style.height = `${Math.round(natural.h * k)}px`;
  });
  window.addEventListener('afterprint', () => {
    fitHeight();
    apply(false);
  });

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
  layout();
  fitHeight();
  fitAll(false);
}
