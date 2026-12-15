const MIN_ZOOM = 0.012;
const MAX_ZOOM = 3.2;
const NEAR_ZOOM = 0.8;
const MID_RADIUS = 64;
// 可读性底线：文字落到屏幕上不得小于 12px。气泡要等自己的最小字号够大才展开正文。
const READABLE_PX = 12;
const PAD = 14;
const GAP = 14;
// 半圆扇面：扇面面积与张角成反比，扇面越宽整张图越紧凑，层次环也读成真正的半圆环。
const SPREAD = Math.PI;
// 每一层各自排成一道环，环内留白按层给：枝干之间要留出跨枝粗链接的位置。
const RING_GAP = [0, 700, 90, 14];
const CANVAS_PAD = 320;
const SAMPLES = 14;
const ZOOM_REF = 0.04;
const MIN_LINE = 1.3;
// 叶子气泡：内容外接圆超过 RV_MAX 时整体缩到上限，避免个别长清单独占画面。
const RV_MAX = 220;
const MIN_BODY_K = 0.7;
// 逻辑链接分三级：0 级是枝干之间，1 级是阶段之间，2 级是气泡之间；线宽编码聚合条数。
const LINK_TIER = { cross: 0, compare: 0, cap: 0, shared: 0, relation: 1, internal: 2 };
const LINK_WIDTH = [2.2, 1.5, 1];
// 0 级几乎拉直：三根主枝围成三角，跨枝粗链接才不会绕到对照带气泡背后去。
const LINK_BOW = [0.12, 0.28, 0.18];
// 同一道环上的两颗气泡，弦线必然横穿这道环自己的气泡。1/2 级链接因此改走环与环之间的空带：
// 径向扎进空带 → 沿空带走一段同心弧 → 径向扎回另一颗气泡；轨道按角度区间贪心分配，互不重叠的弧共用一条。
const RAIL_MARGIN = 26;
const RAIL_SEP = 30;
const RAIL_STEP = [4, 34];
const STEM_PAD = 12;

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const ringGap = (depth) => RING_GAP[Math.min(depth, RING_GAP.length - 1)];
const smooth = (from, to, value) => {
  const t = clamp((value - from) / (to - from), 0, 1);
  return t * t * (3 - 2 * t);
};

const TONE_VAR = { wan: 'var(--pen-blue)', h3: 'var(--pen-violet)', band: 'var(--pen-amber)', root: 'var(--ink)' };
const TONE_HEX = { wan: '#2f5d8c', h3: '#6b5b95', band: '#b9782b', root: '#3a342b' };

const toneOf = (el) => {
  let node = el;
  while (node && node.classList) {
    if (node.classList.contains('rt-b-wan')) return 'wan';
    if (node.classList.contains('rt-b-h3')) return 'h3';
    if (node.classList.contains('rt-b-band')) return 'band';
    if (node.classList.contains('rt-b-root')) return 'root';
    node = node.parentElement?.closest('.rt-bubble') ?? null;
  }
  return 'root';
};

const bezier = (p0, p1, p2, p3, t) => {
  const u = 1 - t;
  return {
    x: u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x,
    y: u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y,
  };
};

// 一段由粗到细的根：沿贝塞尔取样，按法线两侧偏移成闭合形状。
const taperPath = (p0, p1, p2, p3, w0, w1) => {
  const left = [];
  const right = [];
  for (let i = 0; i <= SAMPLES; i += 1) {
    const t = i / SAMPLES;
    const point = bezier(p0, p1, p2, p3, t);
    const before = bezier(p0, p1, p2, p3, Math.max(0, t - 0.01));
    const after = bezier(p0, p1, p2, p3, Math.min(1, t + 0.01));
    const dx = after.x - before.x;
    const dy = after.y - before.y;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const half = (w0 + (w1 - w0) * t) / 2;
    left.push(`${(point.x + nx * half).toFixed(1)},${(point.y + ny * half).toFixed(1)}`);
    right.push(`${(point.x - nx * half).toFixed(1)},${(point.y - ny * half).toFixed(1)}`);
  }
  return `M${left.join('L')}L${right.reverse().join('L')}Z`;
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
  const geometry = new Map();
  let tree = null;
  let branches = [];
  let tips = [];
  let junctions = [];
  let linkLevels = [];
  let ringExtents = [];
  let crown = null;
  let svg = null;
  let canvasSize = { w: 0, h: 0 };
  let drawnZ = 0;
  let miniMap = { scale: 1, ox: 0, oy: 0 };
  let focused = null;
  let dragMoved = false;

  /* ── 量内容：叶子按正文定半径，枝干按标签定半径 ─────────── */
  // 近景下这颗气泡最小的字号（画布像素）。正文按 --body-k 整体收紧，所以要乘进去。
  const nearFontOf = (el, bodyK) => {
    let min = Infinity;
    const scan = (node, scale) => {
      if (!Array.from(node.childNodes).some((child) => child.nodeType === 3 && child.textContent.trim())) return;
      if (node.getClientRects().length === 0) return;
      min = Math.min(min, parseFloat(getComputedStyle(node).fontSize) * scale);
    };
    ['.rt-b-tag', '.rt-b-body', '.rt-b-cap'].forEach((selector) => {
      const box = el.querySelector(`:scope > ${selector}`);
      if (!box) return;
      const scale = selector === '.rt-b-body' ? bodyK : 1;
      scan(box, scale);
      box.querySelectorAll('*').forEach((child) => scan(child, scale));
    });
    return Number.isFinite(min) ? min : 0;
  };

  const measureNode = (el, depth) => {
    const body = el.querySelector(':scope > .rt-b-body');
    const tag = el.querySelector(':scope > .rt-b-tag');
    const cap = el.querySelector(':scope > .rt-b-cap');
    const kidsBox = el.querySelector(':scope > .rt-b-kids');
    const kidEls = kidsBox ? Array.from(kidsBox.children).filter((child) => child.classList.contains('rt-bubble')) : [];
    const kids = kidEls.map((kid) => measureNode(kid, depth + 1));
    const isTip = kids.length === 0;
    const bodyW = body ? body.offsetWidth : 0;
    const bodyH = body ? body.offsetHeight : 0;
    const tagW = tag ? tag.offsetWidth : 0;
    const tagH = tag ? tag.offsetHeight : 0;
    const capW = cap ? cap.offsetWidth : 0;
    const capH = cap ? cap.offsetHeight : 0;
    let rv;
    let bodyK = 1;
    if (isTip) {
      const diag = Math.hypot(bodyW, bodyH);
      rv = Math.max(Math.min(diag / 2 + PAD, RV_MAX), (diag / 2) * MIN_BODY_K + PAD);
      bodyK = diag > 0 ? Math.min(1, ((rv - PAD) * 2) / diag) : 1;
    } else {
      // 枝干也是气泡：标签与派生研究枝都装进圆里，中间才不留空。
      rv = Math.hypot(Math.max(tagW, capW), tagH + (capH > 0 ? capH + 8 : 0)) / 2 + PAD;
    }
    const span = isTip ? rv * 2 + GAP : kids.reduce((sum, kid) => sum + kid.span, 0);
    const node = {
      el,
      depth,
      isTip,
      kids,
      parent: null,
      rv,
      bodyK,
      span,
      bodyW,
      bodyH,
      tagW,
      tagH,
      capW,
      capH,
      hx: rv,
      hy: rv,
      thick: clamp(0.2 * Math.pow(span, 0.585), 6, 90),
      tone: toneOf(el),
      nearFont: nearFontOf(el, bodyK),
      x: 0,
      y: 0,
      angle: 0,
      radius: 0,
      arc: 0,
    };
    kids.forEach((kid) => {
      kid.parent = node;
    });
    return node;
  };

  /* ── 层次环：同一层的节点排在一道环上，环半径由该层自己的宽度需求决定 ── */
  const ringRadii = (nodes) => {
    const maxDepth = nodes.reduce((max, node) => Math.max(max, node.depth), 0);
    const widest = [];
    nodes.forEach((node) => {
      widest[node.depth] = Math.max(widest[node.depth] ?? 0, node.rv);
    });
    const radii = [0];
    for (let depth = 1; depth <= maxDepth; depth += 1) {
      const demand = nodes
        .filter((node) => node.depth === depth)
        .reduce((sum, node) => sum + node.rv * 2 + ringGap(depth), 0);
      const clearance = Math.max(ringGap(depth), 0.6 * Math.max(widest[depth - 1], widest[depth]));
      radii.push(Math.max(demand / SPREAD, radii[depth - 1] + widest[depth - 1] + widest[depth] + clearance));
    }
    return radii;
  };

  const placeRings = (nodes, radii) => {
    const rings = [];
    nodes.forEach((node) => {
      if (!rings[node.depth]) rings[node.depth] = [];
      rings[node.depth].push(node);
    });
    rings.forEach((list, depth) => {
      if (!list) return;
      const total = list.reduce((sum, node) => sum + node.rv * 2 + ringGap(depth), 0);
      const arc = depth === 0 ? 0 : Math.min(SPREAD, total / radii[depth]);
      let cursor = -arc / 2;
      list.forEach((node) => {
        const width = depth === 0 ? 0 : ((node.rv * 2 + ringGap(depth)) / total) * arc;
        node.angle = cursor + width / 2;
        node.radius = radii[depth];
        node.x = Math.sin(node.angle) * node.radius;
        node.y = Math.cos(node.angle) * node.radius;
        node.arc = width * node.radius;
        cursor += width;
      });
    });
  };

  const collect = (node, list) => {
    list.push(node);
    node.kids.forEach((kid) => collect(kid, list));
    return list;
  };

  const hasOverlap = (nodes) => {
    for (let i = 0; i < nodes.length; i += 1) {
      for (let j = i + 1; j < nodes.length; j += 1) {
        const a = nodes[i];
        const b = nodes[j];
        if (Math.hypot(a.x - b.x, a.y - b.y) < a.rv + b.rv + 2) return true;
      }
    }
    return false;
  };

  const boxOf = (node, boxes) => {
    if (boxes.has(node)) return boxes.get(node);
    const parts = [{ left: node.x - node.rv, top: node.y - node.rv, w: node.rv * 2, h: node.rv * 2 }];
    if (node.tagW > 0) {
      const above = node.isTip || node.depth === 0;
      const top = above ? node.y - node.rv - node.tagH : node.y - node.tagH / 2;
      parts.push({ left: node.x - node.tagW / 2, top, w: node.tagW, h: node.tagH + (above ? 0 : node.capH + 8) });
    }
    node.kids.forEach((kid) => parts.push(boxOf(kid, boxes)));
    const left = Math.min(...parts.map((part) => part.left));
    const top = Math.min(...parts.map((part) => part.top));
    const right = Math.max(...parts.map((part) => part.left + part.w));
    const bottom = Math.max(...parts.map((part) => part.top + part.h));
    const box = { left, top, w: right - left, h: bottom - top };
    boxes.set(node, box);
    return box;
  };

  const branchOf = (node) => {
    const parent = node.parent;
    const dx = node.x - parent.x;
    const dy = node.y - parent.y;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    // 根从父气泡的边缘出发，沿子气泡的径向扎进去。
    const start = { x: parent.x + ux * parent.rv, y: parent.y + uy * parent.rv };
    const end = { x: node.x - Math.sin(node.angle) * node.rv, y: node.y - Math.cos(node.angle) * node.rv };
    const reach = Math.hypot(end.x - start.x, end.y - start.y);
    return {
      p0: start,
      p1: { x: start.x + ux * reach * 0.42, y: start.y + uy * reach * 0.42 },
      p2: { x: end.x - Math.sin(node.angle) * reach * 0.42, y: end.y - Math.cos(node.angle) * reach * 0.42 },
      p3: end,
      w0: parent.thick,
      w1: node.thick,
      tone: node.tone,
    };
  };

  /* ── 逻辑链接：讲义之间的引用、对照、派生与共用，按枝干/阶段/气泡聚成三级 ── */
  const linkKindOf = (anchor) => {
    if (anchor.closest('.rt-b-cap')) return 'cap';
    if (anchor.closest('.rt-cross')) return 'cross';
    if (anchor.closest('.rt-compare')) return 'compare';
    if (anchor.closest('.rt-internal')) return 'internal';
    if (anchor.classList.contains('rt-chip') && !anchor.classList.contains('rt-chip-portal')) return 'relation';
    return null;
  };

  const depthOf = (el) => {
    let depth = 0;
    let node = el.parentElement?.closest('.rt-bubble') ?? null;
    while (node) {
      depth += 1;
      node = node.parentElement?.closest('.rt-bubble') ?? null;
    }
    return depth;
  };

  const ancestorAt = (el, depth) => {
    let node = el;
    let level = depthOf(el);
    while (node) {
      if (level === depth) return node;
      node = node.parentElement?.closest('.rt-bubble') ?? null;
      level -= 1;
    }
    return null;
  };

  const collectLinks = () => {
    const keys = new Map();
    const addKey = (href, el, kind) => {
      if (!href) return;
      if (!keys.has(href)) keys.set(href, []);
      keys.get(href).push({ el, kind });
    };
    bubbles.forEach((el) => {
      const title = el.querySelector(':scope > .rt-b-body .rt-node-title');
      if (title) addKey(title.getAttribute('href'), el, 'file');
      const portal = el.querySelector(':scope > .rt-b-body a.rt-chip-portal');
      if (portal) addKey(portal.getAttribute('href'), el, 'portal');
    });

    const raw = new Map();
    const putRaw = (a, b, kind) => {
      if (a === b || a.contains(b) || b.contains(a)) return;
      const ia = bubbles.indexOf(a);
      const ib = bubbles.indexOf(b);
      const id = ia < ib ? `${ia}-${ib}` : `${ib}-${ia}`;
      const prev = raw.get(id);
      if (!prev || LINK_TIER[kind] < LINK_TIER[prev.kind]) raw.set(id, { a, b, kind });
    };

    canvas.querySelectorAll('a[href]').forEach((anchor) => {
      const kind = linkKindOf(anchor);
      if (!kind) return;
      const owner = anchor.closest('.rt-bubble');
      const targets = keys.get(anchor.getAttribute('href'));
      if (!owner || !targets) return;
      targets.forEach((target) => putRaw(owner, target.el, kind));
    });

    keys.forEach((list) => {
      if (list.length < 2 || list[0].kind !== 'file') return;
      for (let i = 0; i < list.length; i += 1) {
        for (let j = i + 1; j < list.length; j += 1) putRaw(list[i].el, list[j].el, 'shared');
      }
    });

    // 同一对节点在不同层级各留一条，条数累加，线宽因此编码聚合后的关系密度。
    const levels = [new Map(), new Map(), new Map()];
    const put = (level, a, b, kind) => {
      if (!a || !b || a === b) return;
      const ia = bubbles.indexOf(a);
      const ib = bubbles.indexOf(b);
      const id = ia < ib ? `${ia}-${ib}` : `${ib}-${ia}`;
      const prev = levels[level].get(id);
      if (!prev) levels[level].set(id, { a, b, kind, count: 1 });
      else {
        prev.count += 1;
        if (LINK_TIER[kind] < LINK_TIER[prev.kind]) prev.kind = kind;
      }
    };
    raw.forEach((link) => {
      put(2, link.a, link.b, link.kind);
      put(1, ancestorAt(link.a, 2), ancestorAt(link.b, 2), link.kind);
      put(0, ancestorAt(link.a, 1), ancestorAt(link.b, 1), link.kind);
    });

    return levels.map((level) => Array.from(level.values()));
  };

  // 0 级与跨多道环的链接仍走弦线，只把弧线朝远离根冠的方向鼓开。
  const linkPath = (link, level) => {
    const from = geometry.get(link.a);
    const to = geometry.get(link.b);
    if (!from || !to) return null;
    const dx = to.cx - from.cx;
    const dy = to.cy - from.cy;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    const padFrom = from.rv + 12;
    const padTo = to.rv + 12;
    const span = len - padFrom - padTo;
    if (span < 40) return null;
    const sx = from.cx + ux * padFrom;
    const sy = from.cy + uy * padFrom;
    const ex = to.cx - ux * padTo;
    const ey = to.cy - uy * padTo;
    const mx = (sx + ex) / 2;
    const my = (sy + ey) / 2;
    // 弧线一律朝远离根冠的方向鼓，免得横穿中间的枝干气泡。
    const bow = len * LINK_BOW[level];
    let cxp = mx - uy * bow;
    let cyp = my + ux * bow;
    if (crown && Math.hypot(cxp - crown.cx, cyp - crown.cy) < Math.hypot(mx - crown.cx, my - crown.cy)) {
      cxp = mx + uy * bow;
      cyp = my - ux * bow;
    }
    return `M${sx.toFixed(1)},${sy.toFixed(1)}Q${cxp.toFixed(1)},${cyp.toFixed(1)} ${ex.toFixed(1)},${ey.toFixed(1)}`;
  };

  /* ── 轨道：同环或相邻环上的链接改走环间空带，按角度区间分轨道 ── */
  const planRails = () => {
    if (!crown) return;
    const at = (angle, radius) => ({
      x: crown.cx + Math.sin(angle) * radius,
      y: crown.cy + Math.cos(angle) * radius,
    });
    const fmt = (point) => `${point.x.toFixed(1)},${point.y.toFixed(1)}`;

    const bands = new Map();
    linkLevels.forEach((list, level) => {
      if (level === 0) return;
      list.forEach((link) => {
        const from = geometry.get(link.a);
        const to = geometry.get(link.b);
        if (!from || !to) return;
        const shallow = Math.min(from.depth, to.depth);
        const deep = Math.max(from.depth, to.depth);
        // 跨两道环以上，中间那道环挡在空带里，只能仍走弦线。
        if (deep - shallow > 1 || shallow < 1) return;
        const extents = ringExtents[deep];
        const inner = ringExtents[deep - 1]?.outer ?? 0;
        if (!extents || extents.inner - inner < RAIL_MARGIN * 2) return;
        if (!bands.has(deep)) bands.set(deep, { inner, outer: extents.inner, items: [] });
        bands.get(deep).items.push({
          link,
          from,
          to,
          deep,
          lo: Math.min(from.angle, to.angle),
          hi: Math.max(from.angle, to.angle),
        });
      });
    });

    bands.forEach((band) => {
      const sep = RAIL_SEP / ((band.inner + band.outer) / 2);
      band.items.sort((p, q) => p.lo - q.lo);
      const ends = [];
      band.items.forEach((item) => {
        let slot = 0;
        while (slot < ends.length && ends[slot] + sep > item.lo) slot += 1;
        ends[slot] = item.hi;
        item.slot = slot;
      });
      const room = band.outer - band.inner - RAIL_MARGIN * 2;
      const step = clamp(room / (ends.length + 1), RAIL_STEP[0], RAIL_STEP[1]);
      band.items.forEach((item) => {
        const radius = band.outer - RAIL_MARGIN - step * (item.slot + 1);
        // 外环上的端点从内侧扎进空带，内环上的端点从外侧扎进空带。
        const rim = (info) => at(info.angle, info.radius + (info.depth === item.deep ? -1 : 1) * (info.rv + STEM_PAD));
        const start = at(item.from.angle, radius);
        const end = at(item.to.angle, radius);
        const large = Math.abs(item.to.angle - item.from.angle) > Math.PI ? 1 : 0;
        const sweep = item.to.angle > item.from.angle ? 0 : 1;
        item.link.d = `M${fmt(rim(item.from))}L${fmt(start)}A${radius.toFixed(1)},${radius.toFixed(1)} 0 ${large} ${sweep} ${fmt(end)}L${fmt(rim(item.to))}`;
      });
    });
  };

  // 线宽跟着缩放走：放大时根与连线在屏幕上不变粗，整张图始终保持笔触比例。
  const thickScale = (z) => Math.pow(ZOOM_REF / z, 0.75);
  const lineWidth = (base, z) => Math.max(base * thickScale(z), MIN_LINE / z);

  const drawRoots = (size, z) => {
    if (!svg) {
      svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('class', 'rt-roots');
      svg.setAttribute('aria-hidden', 'true');
      canvas.prepend(svg);
    }
    svg.setAttribute('width', String(size.w));
    svg.setAttribute('height', String(size.h));
    svg.setAttribute('viewBox', `0 0 ${size.w} ${size.h}`);

    // 链接画在根之上：轨道横穿每一段根，压在下面会被根吃掉一截，逻辑联系就断开了。
    const parts = [];
    const hot = [];
    branches.forEach((branch) => {
      parts.push(
        `<path d="${taperPath(branch.p0, branch.p1, branch.p2, branch.p3, lineWidth(branch.w0, z), lineWidth(branch.w1, z))}" style="fill:${TONE_VAR[branch.tone]}" />`,
      );
    });
    const within = (el) => Boolean(focused) && (el === focused || focused.contains(el));
    linkLevels.forEach((list, level) => {
      list.forEach((link) => {
        const isHot = Boolean(focused) && (link.a === focused || link.b === focused);
        const d = link.d ?? linkPath(link, level);
        if (!d) return;
        const isDim = Boolean(focused) && !isHot && !within(link.a) && !within(link.b);
        const width = LINK_WIDTH[level] * Math.pow(link.count, 0.35);
        const dash = link.kind === 'shared' ? ` stroke-dasharray="${(9 / z).toFixed(1)} ${(7 / z).toFixed(1)}"` : '';
        const markup = `<path class="rt-link rt-link-l${level}${isHot ? ' is-hot' : ''}${isDim ? ' is-dim' : ''}" d="${d}" style="stroke-width:${(width / z).toFixed(2)}"${dash} />`;
        (isHot ? hot : parts).push(markup);
      });
    });

    svg.innerHTML = parts.concat(hot).join('');
  };

  const refreshRoots = (force = false) => {
    if (!tree || !svg) return;
    if (!force && drawnZ && Math.abs(state.z - drawnZ) / drawnZ < 0.06) return;
    drawnZ = state.z;
    drawRoots(canvasSize, state.z);
  };

  const layout = () => {
    root.classList.add('is-measuring');
    root.style.setProperty('--inv', '1');
    bubbles.forEach((el) => setLevel(el, 'near'));
    tree = measureNode(rootBubble, 0);

    const nodes = collect(tree, []);
    const base = ringRadii(nodes);
    let grow = 1;
    for (let pass = 0; pass < 30; pass += 1) {
      placeRings(nodes, base.map((radius) => radius * grow));
      if (!hasOverlap(nodes)) break;
      grow *= 1.04;
    }

    ringExtents = [];
    nodes.forEach((node) => {
      const extents = (ringExtents[node.depth] = ringExtents[node.depth] ?? { inner: Infinity, outer: -Infinity });
      extents.inner = Math.min(extents.inner, node.radius - node.rv);
      extents.outer = Math.max(extents.outer, node.radius + node.rv);
    });

    const boxes = new Map();
    const rootBox = boxOf(tree, boxes);
    const shiftX = CANVAS_PAD - rootBox.left;
    const shiftY = CANVAS_PAD - rootBox.top;
    const size = { w: Math.ceil(rootBox.w + CANVAS_PAD * 2), h: Math.ceil(rootBox.h + CANVAS_PAD * 2) };
    canvas.style.width = `${size.w}px`;
    canvas.style.height = `${size.h}px`;

    const place = (node, ox, oy) => {
      node.x += shiftX;
      node.y += shiftY;
      const el = node.el;
      el.classList.toggle('rt-tip', node.isTip);
      el.classList.toggle('rt-junction', !node.isTip);
      el.style.width = `${node.hx * 2}px`;
      el.style.height = `${node.hy * 2}px`;
      el.style.left = `${node.x - ox - node.hx}px`;
      el.style.top = `${node.y - oy - node.hy}px`;
      el.style.setProperty('--tag-h', `${node.tagH}px`);
      el.style.setProperty('--body-k', node.bodyK.toFixed(3));
      el.dataset.rv = String(Math.round(node.rv));
      const box = boxes.get(node);
      geometry.set(el, {
        cx: node.x,
        cy: node.y,
        rv: node.rv,
        isTip: node.isTip,
        depth: node.depth,
        angle: node.angle,
        radius: node.radius,
        arc: node.arc,
        tagW: node.tagW,
        nearFont: node.nearFont,
        box: { left: box.left + shiftX, top: box.top + shiftY, w: box.w, h: box.h },
      });
      node.kids.forEach((kid) => place(kid, node.x - node.hx, node.y - node.hy));
    };
    place(tree, 0, 0);

    branches = nodes.filter((node) => node.parent).map(branchOf);
    tips = nodes.filter((node) => node.isTip);
    junctions = nodes.filter((node) => !node.isTip);
    crown = geometry.get(rootBubble);
    linkLevels = collectLinks();
    planRails();
    canvasSize = size;
    drawnZ = 0;
    drawRoots(size, state.z);

    root.classList.remove('is-measuring');
    natural.w = size.w;
    natural.h = size.h;
  };

  const setLevel = (el, level) => {
    if (el.dataset.lv !== level) el.dataset.lv = level;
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
    // 视口中心始终落在画布内：任意一段根都能被居中，同时画布不会整块被拖出视野
    state.x = clamp(state.x, vw / 2 - w, vw / 2);
    state.y = clamp(state.y, vh / 2 - h, vh / 2);
  };

  const levelsFor = (zoom) => {
    bubbles.forEach((el) => {
      const info = geometry.get(el);
      if (!info) return;
      let level;
      // 近景按可读性底线逐颗判定：正文最小字号够 12px 才展开，否则仍停在标题级。
      const nearAt = info.nearFont > 0 ? READABLE_PX / info.nearFont : NEAR_ZOOM;
      if (zoom >= Math.max(NEAR_ZOOM, nearAt)) level = 'near';
      else level = info.rv * zoom >= MID_RADIUS ? 'mid' : 'far';
      // 根冠始终带标题；聚焦时，焦点自己与它的上级枝干也带标签，否则只看到光秃秃的一截根。
      if (level === 'far' && (info.depth === 0 || (focused && (el === focused || el.contains(focused))))) level = 'mid';
      setLevel(el, level);
    });
  };

  const updateLevels = () => levelsFor(state.z);

  const apply = (animate = false) => {
    clampPan();
    canvas.classList.toggle('is-animating', animate && !reduced.matches);
    canvas.style.transform = `translate3d(${state.x.toFixed(2)}px, ${state.y.toFixed(2)}px, 0) scale(${state.z.toFixed(4)})`;
    root.style.setProperty('--inv', (1 / state.z).toFixed(3));
    // 尺度策略：远景只留枝干之间的粗线，放大后阶段级与气泡级逐级淡入，而不是硬切。
    root.style.setProperty('--link-o0', clamp(0.3 + state.z * 0.8, 0.3, 0.75).toFixed(3));
    root.style.setProperty('--link-o1', (smooth(0.12, 0.26, state.z) * 0.7).toFixed(3));
    root.style.setProperty('--link-o2', (smooth(0.3, 0.6, state.z) * 0.55).toFixed(3));
    if (readout) readout.textContent = `${Math.round(state.z * 100)}%`;
    updateLevels();
    refreshRoots();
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
    updateLevels();
    refreshRoots(true);
  };

  // 气泡连同标签、整段枝条在画布坐标系里的包围盒；标签高度随层级变化，所以量的是当前 DOM。
  const measureBox = (el) => {
    const base = canvas.getBoundingClientRect();
    const parts = [];
    const gather = (node) => {
      [node, node.querySelector(':scope > .rt-b-tag'), node.querySelector(':scope > .rt-b-cap')].forEach((item) => {
        if (!item) return;
        const box = item.getBoundingClientRect();
        if (box.width > 0 && box.height > 0) parts.push(box);
      });
      node.querySelectorAll(':scope > .rt-b-kids > .rt-bubble').forEach(gather);
    };
    gather(el);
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
    const info = geometry.get(el);
    const geoBox = info ? info.box : { left: 0, top: 0, w: natural.w, h: natural.h };
    const fit = (box) => clamp(Math.min((vw - pad * 2) / box.w, (vh - pad * 2) / box.h), MIN_ZOOM, maxZoom);
    const z0 = fit(geoBox);
    root.style.setProperty('--inv', (1 / z0).toFixed(3));
    levelsFor(z0);
    const box = (info ? measureBox(el) : null) ?? geoBox;
    const z = fit(box);
    return { z, x: vw / 2 - (box.left + box.w / 2) * z, y: vh / 2 - (box.top + box.h / 2) * z };
  };

  const focusOn = (el, pad = 84) => {
    setFocus(el);
    const framed = frameFor(el, pad, MAX_ZOOM);
    state.z = framed.z;
    state.x = framed.x;
    state.y = framed.y;
    apply(true);
  };

  const fitAll = (animate = true) => {
    measure();
    setFocus(null);
    const framed = frameFor(rootBubble, 28, 1);
    state.z = framed.z;
    state.x = framed.x;
    state.y = framed.y;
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

    ctx.lineCap = 'round';
    branches.forEach((branch) => {
      ctx.beginPath();
      ctx.moveTo(ox + branch.p0.x * scale, oy + branch.p0.y * scale);
      ctx.lineTo(ox + branch.p3.x * scale, oy + branch.p3.y * scale);
      ctx.strokeStyle = TONE_HEX[branch.tone] ?? '#3a342b';
      ctx.lineWidth = Math.max(1, ((branch.w0 + branch.w1) / 2) * scale);
      ctx.globalAlpha = 0.45;
      ctx.stroke();
    });
    junctions.forEach((node) => {
      ctx.beginPath();
      ctx.arc(ox + node.x * scale, oy + node.y * scale, Math.max(1, node.rv * scale), 0, Math.PI * 2);
      ctx.fillStyle = TONE_HEX[node.tone] ?? '#3a342b';
      ctx.globalAlpha = 0.22;
      ctx.fill();
    });
    tips.forEach((tip) => {
      ctx.beginPath();
      ctx.arc(ox + tip.x * scale, oy + tip.y * scale, Math.max(1, tip.rv * scale), 0, Math.PI * 2);
      ctx.fillStyle = TONE_HEX[tip.tone] ?? '#3a342b';
      ctx.globalAlpha = 0.35;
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
