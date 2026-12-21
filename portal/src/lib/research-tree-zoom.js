import { samplePath } from './atlas-path.js';
import { createHighlight, indexWires } from './atlas-highlight.js';
import { createGrowthLayout, growthFor } from './atlas-growth.js';
import { createMathRibbon } from './atlas-ribbon.js';
import { atlasResources, readingSlot } from './atlas-resources.js';
import { wheelTravel } from './atlas-zoom.js';
import { essays, essayById, essayRequest, mathByStage, mathRequest, executionSearch, replaceExecution } from './atlas-math.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
// Numerical guard for layout calculations. Interactive zoom stops at the
// current viewport's overview fit, computed separately below.
const MIN_SCALE = 0.06;
const MAX_SCALE = 3.2;
const TOPIC_SCALE = 0.65;
const DETAIL_SCALE = 1.1;
// Same-role cards share a type scale and enter each tier together.
const READABLE_PX = 12;
const READABLE_EXIT_PX = 11.4;
const TIER_BLOCKS = { 1: ['title'], 2: ['title', 'summary'], 3: ['title', 'summary', 'links'] };
const FONT_STEP = 1.5 ** (1 / 21);
const BLOCK_STEPS = { title: 21, summary: 0, links: -4 };
const fontSize = (index, key) => Number((FONT_STEP ** (index + BLOCK_STEPS[key])).toFixed(2));
const NOTE_PX = 13;
const NOTE_CLEAR = 5;
const NOTE_MAX_COVER = 0.3;
const NOTE_T = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9, 0.05, 0.95];
const controllers = new WeakMap();
let instanceNumber = 0;

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const centreOf = (rect) => ({ x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 });
const finiteCamera = (camera) => camera && camera.z > 0 && ['x', 'y', 'z'].every((key) => Number.isFinite(camera[key]));
const boundsOf = (nodes) => {
  const x = Math.min(...nodes.map((node) => node.x));
  const y = Math.min(...nodes.map((node) => node.y));
  return {
    x, y,
    width: Math.max(...nodes.map((node) => node.x + node.width)) - x,
    height: Math.max(...nodes.map((node) => node.y + node.height)) - y,
  };
};

function svgElement(tag, attributes = {}) {
  const element = document.createElementNS(SVG_NS, tag);
  Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, String(value)));
  return element;
}

// Model-to-stage lines share an outer trunk and encode containment.
// Only an explicitly declared dependency receives an arrowhead.
// 几何按放大后的矩形计算：竖轨与弯曲的余量跟着框一起放大，竖轨不越过相邻列。
function edgePath(edge, source, target, rectOf, clear = Infinity) {
  const s = rectOf(source);
  const t = rectOf(target);
  const a = centreOf(s);
  const b = centreOf(t);
  const k = s.width / source.width;
  if (edge.type === 'structure' && source.kind === 'model' && target.kind === 'stage') {
    const sign = source.model === 'wan' ? -1 : 1;
    const startX = s.x + (sign > 0 ? s.width : 0);
    const endX = t.x + (sign > 0 ? t.width : 0);
    const offset = Math.min(18 * k, clear * 0.6);
    const railX = sign < 0 ? Math.min(s.x - offset, t.x - 48 * k)
      : Math.max(s.x + s.width + offset, t.x + t.width + 48 * k);
    const startY = s.y + s.height * 0.64;
    const bend = Math.min(40 * k, Math.max(12 * k, (b.y - startY) / 3));
    return [
      ['M', startX, startY],
      ['C', railX, startY, railX, startY + bend / 2, railX, startY + bend],
      ['L', railX, b.y - bend],
      ['C', railX, b.y, endX + sign * 24 * k, b.y, endX, b.y],
    ];
  }
  const horizontal = edge.type === 'bridge' || Math.abs(b.x - a.x) >= Math.abs(b.y - a.y) * 0.55;
  if (horizontal) {
    const sign = b.x >= a.x ? 1 : -1;
    const x1 = a.x + sign * s.width / 2;
    const x2 = b.x - sign * t.width / 2;
    const reach = clamp(Math.abs(x2 - x1) * 0.48, 28 * k, 180 * k);
    return [['M', x1, a.y], ['C', x1 + sign * reach, a.y, x2 - sign * reach, b.y, x2, b.y]];
  }
  const sign = b.y >= a.y ? 1 : -1;
  const y1 = a.y + sign * s.height / 2;
  const y2 = b.y - sign * t.height / 2;
  const reach = clamp(Math.abs(y2 - y1) * 0.48, 24 * k, 180 * k);
  return [['M', a.x, y1], ['C', a.x, y1 + sign * reach, b.x, y2 - sign * reach, b.x, y2]];
}

function createController(root) {
  const viewport = root.querySelector('[data-rt-viewport]');
  const canvas = root.querySelector('[data-rt-canvas]');
  const svg = root.querySelector('[data-rt-edges]');
  const dataElement = root.querySelector('[data-rt-data]');
  if (!viewport || !canvas || !svg || !dataElement) return null;
  let graph;
  try { graph = JSON.parse(dataElement.textContent); } catch { return null; }
  if (!Array.isArray(graph.nodes) || !graph.nodes.length) return null;
  const elements = new Map(Array.from(canvas.querySelectorAll('[data-node-id]'), (element) => [element.dataset.nodeId, element]));
  const nodes = graph.nodes.filter((node) => elements.has(node.id));
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const edges = (graph.edges || []).filter((edge) => byId.has(edge.source) && byId.has(edge.target));
  const edgeById = new Map(edges.map((edge) => [edge.id, edge]));
  const overview = nodes.filter((node) => !node.level);
  if (!overview.length) return null;
  const overviewBounds = boundsOf(overview);
  const adjacent = new Map(nodes.map((node) => [node.id, []]));
  edges.forEach((edge) => {
    adjacent.get(edge.source).push(edge);
    adjacent.get(edge.target).push(edge);
  });

  // 放大时框按 g 增大、空隙缩短：版式由纯函数模块给出，这里只负责写进 DOM。
  const layout = createGrowthLayout(nodes);
  const rectOf = (node) => layout.rectOf(node);
  const ribbon = createMathRibbon(svg, byId, rectOf);
  const clearOf = (node) => {
    const band = layout.bandOf(node);
    return node.model === 'wan' ? band.gapBefore : band.gapAfter;
  };
  const growthAt = (z) => growthFor(z, overviewScale());
  let growth = 1;
  let appliedGrowth = 0;
  let placedKey = '';

  const abort = new AbortController();
  const resources = atlasResources(root, abort.signal);
  const readTopic = readingSlot(resources.readings, abort.signal);
  const on = (element, event, listener, options = {}) => element?.addEventListener(event, listener, { ...options, signal: abort.signal });
  const inspector = root.querySelector('[data-rt-inspector]');
  const search = root.querySelector('[data-rt-search]');
  const results = root.querySelector('[data-rt-results]');
  const readout = root.querySelector('[data-rt-zoom]');
  const levelLabel = root.querySelector('[data-rt-level]');
  const crumb = root.querySelector('[data-rt-crumb]');
  const mini = root.querySelector('[data-rt-mini]');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const instance = ++instanceNumber;
  if (search) {
    const oldId = search.id;
    search.id = `rt-search-${instance}`;
    root.querySelectorAll('label[for]').forEach((label) => { if (label.htmlFor === oldId) label.htmlFor = search.id; });
    if (results) { results.id = `rt-results-${instance}`; search.setAttribute('aria-controls', results.id); }
  }
  if (inspector) {
    inspector.id = `rt-inspector-${instance}`;
    elements.forEach((element) => element.setAttribute('aria-controls', inspector.id));
  }
  const storageKey = `seethetruth.research-tree.v2:${location.pathname}:${root.id || instance}`;
  // Changed geometry starts at its own overview, not a previously saved camera.
  const signature = nodes.map((node) => `${node.id}:${node.x},${node.y},${node.width},${node.height}`).join('|');
  const camera = { x: 0, y: 0, z: 1 };
  // 滚轮与按钮缩放的落点。camera 每帧向 goal 靠拢，锚点始终按 goal 计算，
  // 所以连续滚动时指针下的内容不会漂移。
  const goal = { x: 0, y: 0, z: 1 };
  let selected = null;
  let selectionKind = 'none';
  let focusedGroup = null;
  let history = [];
  let animation = 0;
  let gliding = false;
  const glidePoint = { x: 0, y: 0 };
  let glideAnchor = null;
  let glideResidualX = 0;
  let glideResidualY = 0;
  let frame = 0;
  let persistTimer = 0;
  let introTimer = 0;
  let resizeFrame = 0;
  let destroyed = false;
  let suppressClickUntil = 0;
  let consumedTouchTap = false;
  let fitIntent = 'all';
  let lastView;
  let miniProjection;
  const autoStages = new Map();
  const visibleNodes = new Set();
  const pointers = new Map();
  let gesture = null;
  // 逐帧渲染只写真正变化的状态，避免每帧重排整张画布。
  const nodeState = new Map(nodes.map((node) => [node.id, { shown: null, selected: null, related: null, inContext: null, dimmed: null, tab: null, tier: null }]));
  const edgeState = new Map(edges.map((edge) => [edge.id, { shown: null, active: null, inContext: null, dimmed: null, selected: null, width: null, tab: null, note: null }]));
  const edgeLines = new Map();
  const blocks = new Map(nodes.map(({ id }) => [id, {
    title: elements.get(id).querySelector('[data-block="title"]'),
    bodies: Array.from(elements.get(id).querySelectorAll('[data-layout]')),
  }]));
  const groups = new Map();
  for (const node of nodes) {
    if (!groups.has(node.kind)) groups.set(node.kind, { members: [], tiers: {}, active: 1 });
    groups.get(node.kind).members.push(node);
  }
  const backButtons = Array.from(root.querySelectorAll('[data-rt-act="back"]'));
  const fitButtons = Array.from(root.querySelectorAll('[data-rt-act="fit-selection"]'));
  const focusButtons = Array.from(root.querySelectorAll('[data-rt-focus]'));
  let appliedDetail = '';
  let appliedExpanded = '';
  let appliedReadout = '';
  let appliedLevel = '';
  let appliedCrumb = '';
  let appliedBack = null;
  let appliedFit = null;
  let appliedFocus = null;
  let miniFrame = 0;
  let lastCameraKey = '';
  let neighborhoodKey = '';
  let neighborhood = null;

  const safeHref = (value) => {
    if (typeof value !== 'string' || !value.trim()) return null;
    try {
      const url = new URL(value, location.href);
      return ['http:', 'https:'].includes(url.protocol) ? url.href : null;
    } catch { return null; }
  };
  const linkElement = (label, href, className = '') => {
    const link = document.createElement('a');
    link.textContent = label;
    link.href = safeHref(href);
    if (className) link.className = className;
    if (new URL(link.href).origin !== location.origin) { link.target = '_blank'; link.rel = 'noreferrer'; }
    return link;
  };

  let viewCache = null;
  const invalidateView = () => { viewCache = null; };
  function viewRect() {
    if (viewCache) return viewCache;
    const box = viewport.getBoundingClientRect();
    const view = { x: 0, y: 0, width: viewport.clientWidth, height: viewport.clientHeight };
    view.portrait = layout.configure(view.width, view.height, overviewBounds);
    if (!layout.growth) appliedGrowth = 0;
    if (inspector && inspector.dataset.open === 'true') {
      const pane = inspector.getBoundingClientRect();
      const overlapX = Math.max(0, Math.min(box.right, pane.right) - Math.max(box.left, pane.left));
      const overlapY = Math.max(0, Math.min(box.bottom, pane.bottom) - Math.max(box.top, pane.top));
      // A panel can occupy a grid column or overlap the canvas. Only subtract
      // the overlap, so a grid column never gets counted twice.
      if (overlapX > 0 && overlapY > 0) {
        if (overlapX > view.width * 0.75 && pane.top > box.top + 40) view.height = Math.max(140, pane.top - box.top);
        else if (overlapY > view.height * 0.45 && pane.left > box.left + 40) view.width = Math.max(180, pane.left - box.left);
      }
    }
    viewCache = view;
    return view;
  }
  const viewCentre = (view = viewRect()) => ({ x: view.x + view.width / 2, y: view.y + view.height / 2 });
  const toWorld = (point) => ({ x: (point.x - camera.x) / camera.z, y: (point.y - camera.y) / camera.z });
  const pointerPosition = (event) => {
    const box = viewport.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  };
  const snapshot = () => ({ ...camera, selected, selectionKind, focusedGroup, view: { ...viewRect() } });

  function fitScale(bounds, view, maximum, padding) {
    return clamp(Math.min(
      Math.max(100, view.width - padding * 2) / Math.max(1, bounds.width),
      Math.max(100, view.height - padding * 2) / Math.max(1, bounds.height), maximum,
    ), MIN_SCALE, MAX_SCALE);
  }
  function overviewScale(view = viewRect()) {
    if (view.portrait) return view.portrait;
    const adjusted = { ...view, height: view.height - (view.width >= 600 ? 66 : 0) };
    return fitScale(overviewBounds, adjusted, 0.62, view.width < 600 ? 16 : 40);
  }
  function normalizedCamera(next, view = viewRect()) {
    const z = clamp(next.z, overviewScale(view), MAX_SCALE);
    if (z === next.z) return { x: next.x, y: next.y, z };
    // Restored cameras and resized viewports keep their world-space centre.
    // Gesture paths clamp before computing x/y, so their pointer anchor is
    // preserved instead of being replaced by this centre anchor.
    const point = viewCentre(view);
    const ratio = z / next.z;
    return { x: point.x + (next.x - point.x) * ratio, y: point.y + (next.y - point.y) * ratio, z };
  }

  function persist() {
    clearTimeout(persistTimer);
    try { sessionStorage.setItem(storageKey, JSON.stringify({ signature, state: snapshot(), history: history.slice(-16) })); } catch { /* Storage may be disabled. */ }
  }
  function remember() {
    const previous = history.at(-1);
    const next = snapshot();
    if (!previous || previous.selected !== next.selected || previous.selectionKind !== next.selectionKind
      || Math.abs(previous.x - next.x) > 1 || Math.abs(previous.y - next.y) > 1 || Math.abs(previous.z - next.z) > 0.005) {
      history.push(next);
      if (history.length > 24) history.shift();
    }
    root.querySelectorAll('[data-rt-act="back"]').forEach((button) => { button.disabled = !history.length; });
  }
  function cancelAnimation() {
    if (animation) cancelAnimationFrame(animation);
    animation = 0;
    gliding = false;
    // 落点不再领先于相机，下一次缩放仍以指针下的内容为锚。
    Object.assign(goal, camera);
  }
  function setCamera(next, animate = false) {
    cancelAnimation();
    const target = normalizedCamera(next);
    Object.assign(goal, target);
    if (!animate || reducedMotion.matches) { Object.assign(camera, target); requestRender(); return; }
    const start = { ...camera };
    const began = performance.now();
    const tick = (now) => {
      const progress = clamp((now - began) / 260, 0, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      camera.x = start.x + (target.x - start.x) * eased;
      camera.y = start.y + (target.y - start.y) * eased;
      camera.z = Math.exp(Math.log(start.z) + (Math.log(target.z) - Math.log(start.z)) * eased);
      if (progress === 1) Object.assign(camera, target);
      requestRender();
      animation = progress < 1 ? requestAnimationFrame(tick) : 0;
    };
    animation = requestAnimationFrame(tick);
  }
  // 滚轮与按钮缩放走指数逼近：每格滚轮只更新落点，画面连续滑过去。
  // 平移由缩放反推，指针下的内容全程不动，到达落点时没有多余的位置修正。
  function glideTo(next, point, anchor) {
    const target = normalizedCamera(next);
    if (reducedMotion.matches) { setCamera(target); return; }
    if (!gliding) cancelAnimation();
    Object.assign(goal, target);
    glideAnchor = anchor;
    glidePoint.x = point.x;
    glidePoint.y = point.y;
    // 指针换了位置时相机不在这条锚线上，残差随滑行衰减，第一帧不会跳。
    const expected = cameraForAnchor(anchor, camera.z, point);
    glideResidualX = camera.x - expected.x;
    glideResidualY = camera.y - expected.y;
    if (gliding) return;
    gliding = true;
    let last = 0;
    const tick = (now) => {
      const step = 1 - Math.exp(-(last ? clamp(now - last, 0, 64) : 16.7) / 90);
      last = now;
      camera.z = Math.exp(Math.log(camera.z) + (Math.log(goal.z) - Math.log(camera.z)) * step);
      const expected = cameraForAnchor(glideAnchor, camera.z, glidePoint);
      camera.x = expected.x + glideResidualX;
      camera.y = expected.y + glideResidualY;
      glideResidualX *= 1 - step;
      glideResidualY *= 1 - step;
      const view = viewRect();
      const reach = Math.hypot(Math.max(glidePoint.x, view.width - glidePoint.x), Math.max(glidePoint.y, view.height - glidePoint.y));
      // 收尾这一步在画面上要小于 0.12 px，否则继续逼近而不是硬切到落点。
      const settled = Math.abs(goal.z / camera.z - 1) * reach < 0.12 && Math.hypot(glideResidualX, glideResidualY) < 0.1;
      if (settled) {
        Object.assign(camera, goal);
        glideResidualX = 0;
        glideResidualY = 0;
        animation = 0;
        gliding = false;
      } else animation = requestAnimationFrame(tick);
      requestRender();
    };
    animation = requestAnimationFrame(tick);
  }
  function fittedCamera(records, maximum = 1.05, padding = 42) {
    const list = records.length ? records : overview;
    const view = viewRect();
    if (list === overview) {
      const z = overviewScale(view);
      layout.apply(1);
      const bounds = layout.boundsOf(list);
      return {
        x: (view.width - bounds.width * z) / 2 - bounds.x * z,
        y: (view.height - bounds.height * z) / 2 - bounds.y * z - (view.portrait ? 14 : 5), z,
      };
    }
    // 框随缩放增大：按目标比例下的版式求适配，迭代几轮收敛。
    let z = fitScale(boundsOf(list), view, maximum, padding);
    for (let pass = 0; pass < 5; pass += 1) {
      layout.apply(growthAt(z));
      z = fitScale(layout.boundsOf(list), view, maximum, padding);
    }
    layout.apply(growthAt(z));
    const bounds = layout.boundsOf(list);
    return { x: view.x + (view.width - bounds.width * z) / 2 - bounds.x * z, y: view.y + (view.height - bounds.height * z) / 2 - bounds.y * z, z };
  }
  // 画面上的实际放大倍数是相机比例乘以框的放大倍数；"1:1" 回到基线尺寸。
  function scaleForEffective(target) {
    const low = overviewScale();
    if (low * growthAt(low) >= target) return low;
    let from = low;
    let to = MAX_SCALE;
    for (let pass = 0; pass < 40; pass += 1) {
      const mid = Math.sqrt(from * to);
      if (mid * growthAt(mid) < target) from = mid; else to = mid;
    }
    return Math.sqrt(from * to);
  }
  // 缩放时指针下的内容不漂移：锚点记的是"哪张框里的哪个相对位置"，版式随 g 变化时
  // 把它换算回世界坐标，相机再按它反推。落在间隙里的点按列带与行的边缘换算。
  function captureAnchor(point, from = camera) {
    layout.apply(growthAt(from.z));
    const world = { x: (point.x - from.x) / from.z, y: (point.y - from.y) / from.z };
    const hit = nodes.find((node) => {
      if (nodeState.get(node.id).shown === false) return false;
      const rect = rectOf(node);
      return world.x >= rect.x && world.x <= rect.x + rect.width && world.y >= rect.y && world.y <= rect.y + rect.height;
    });
    if (hit) {
      const rect = rectOf(hit);
      return { point: { x: point.x, y: point.y }, nodeId: hit.id, fx: (world.x - rect.x) / rect.width, fy: (world.y - rect.y) / rect.height };
    }
    return { point: { x: point.x, y: point.y }, baseX: layout.inverseX(world.x), baseY: layout.inverseY(world.y) };
  }
  function anchorWorld(anchor) {
    if (!anchor.nodeId) return { x: layout.mapX(anchor.baseX), y: layout.mapY(anchor.baseY) };
    const rect = rectOf(byId.get(anchor.nodeId));
    return { x: rect.x + anchor.fx * rect.width, y: rect.y + anchor.fy * rect.height };
  }
  function cameraForAnchor(anchor, z, point = anchor.point) {
    layout.apply(growthAt(z));
    const world = anchorWorld(anchor);
    return { x: point.x - world.x * z, y: point.y - world.y * z, z };
  }
  function zoomAt(factor, point, glide = false) {
    fitIntent = null;
    const base = glide ? goal : camera;
    const anchor = captureAnchor(point, base);
    const z = clamp(base.z * factor, overviewScale(), MAX_SCALE);
    const next = cameraForAnchor(anchor, z);
    if (glide) glideTo(next, point, anchor); else setCamera(next);
  }
  function stageFor(node) {
    if (!node) return null;
    if (node.kind === 'stage') return node.id;
    if (node.parentId && byId.get(node.parentId)?.kind === 'stage') return node.parentId;
    return adjacent.get(node.id)?.find((edge) => edge.type === 'structure' && edge.target === node.id && byId.get(edge.source)?.kind === 'stage')?.source || null;
  }
  function expandedStages() {
    const chosen = new Set();
    const add = (id) => { const stage = stageFor(byId.get(id)); if (stage) chosen.add(stage); };
    const node = selectionKind === 'node' ? byId.get(selected) : null;
    if (node && ['stage', 'topic'].includes(node.kind)) add(node.id);
    if (node?.kind === 'shared') adjacent.get(node.id).filter((edge) => edge.type === 'bridge').forEach((edge) => add(edge.source === node.id ? edge.target : edge.source));
    if (selectionKind === 'edge') {
      const edge = edgeById.get(selected);
      if (edge) { add(edge.source); add(edge.target); }
    }
    if (chosen.size) return chosen;
    const world = toWorld(viewCentre());
    ['wan', 'h3'].forEach((model) => {
      const candidates = nodes.filter((entry) => entry.kind === 'stage' && entry.model === model);
      if (!candidates.length) return;
      const nearest = candidates.reduce((best, entry) => Math.abs(centreOf(rectOf(entry)).y - world.y) < Math.abs(centreOf(rectOf(best)).y - world.y) ? entry : best);
      const previous = byId.get(autoStages.get(model));
      const entry = previous && Math.abs(centreOf(rectOf(previous)).y - world.y) < Math.abs(centreOf(rectOf(nearest)).y - world.y) + 28 ? previous : nearest;
      autoStages.set(model, entry.id);
      chosen.add(entry.id);
    });
    return chosen;
  }
  function selectionNeighborhood() {
    const key = `${selectionKind}:${selected}`;
    if (key === neighborhoodKey && neighborhood) return neighborhood;
    const related = new Set();
    const activeEdges = new Set();
    const walkParents = (id, seen = new Set()) => {
      if (seen.has(id)) return;
      seen.add(id);
      related.add(id);
      adjacent.get(id)?.forEach((edge) => {
        if (edge.type === 'structure' && edge.target === id) { activeEdges.add(edge.id); walkParents(edge.source, seen); }
      });
    };
    if (selectionKind === 'node' && byId.has(selected)) {
      walkParents(selected);
      adjacent.get(selected).forEach((edge) => {
        activeEdges.add(edge.id);
        related.add(edge.source);
        related.add(edge.target);
        if (edge.type === 'bridge') walkParents(edge.source === selected ? edge.target : edge.source);
      });
    } else if (selectionKind === 'edge' && edgeById.has(selected)) {
      const edge = edgeById.get(selected);
      activeEdges.add(edge.id);
      walkParents(edge.source);
      walkParents(edge.target);
    }
    neighborhoodKey = key;
    neighborhood = { related, activeEdges };
    return neighborhood;
  }

  const edgeElements = new Map();
  const edgeHits = new Map();
  const paths = new Map();
  const arrowId = `rt-dependency-arrow-${instance}`;
  svg.replaceChildren();
  const defs = svgElement('defs');
  const arrow = svgElement('marker', { id: arrowId, viewBox: '0 0 10 8', refX: 9, refY: 4, markerWidth: 8, markerHeight: 7, orient: 'auto', markerUnits: 'strokeWidth' });
  const arrowShape = svgElement('path', { d: 'M 0 0 L 10 4 L 0 8 Z' });
  arrowShape.style.fill = '#637080';
  arrow.append(arrowShape);
  defs.append(arrow);
  svg.append(defs);
  svg.removeAttribute('aria-hidden');
  svg.setAttribute('role', 'group');
  svg.setAttribute('aria-label', '主题之间的关系');
  svg.setAttribute('overflow', 'visible');
  const tone = { wan: '#347285', h3: '#80639b', shared: '#a97842' };
  edges.forEach((edge) => {
    const source = byId.get(edge.source);
    const target = byId.get(edge.target);
    const group = svgElement('g', { class: 'rt-edge', 'data-edge-id': edge.id, 'data-type': edge.type,
      'data-model': source.model === target.model ? source.model : 'shared', role: 'button', tabindex: '-1',
      'aria-label': `${edge.label || (edge.type === 'bridge' ? '对照' : edge.type === 'dependency' ? '依赖' : '所属关系')}：${source.title}，${target.title}` });
    group.style.color = tone[source.model === target.model ? source.model : 'shared'];
    const line = svgElement('path', { class: 'rt-edge-line', fill: 'none', stroke: 'currentColor',
      'stroke-width': edge.type === 'structure' && source.kind === 'model' ? 2.7 : 1.35,
      'stroke-linecap': 'round', 'vector-effect': 'non-scaling-stroke' });
    if (edge.type === 'bridge') line.setAttribute('stroke-dasharray', '6 5');
    if (edge.type === 'dependency') line.setAttribute('marker-end', `url(#${arrowId})`);
    const hit = svgElement('path', { class: 'rt-edge-hit', fill: 'none', stroke: 'transparent', 'stroke-width': 14, 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'stroke' });
    const title = svgElement('title');
    title.textContent = edge.reason || edge.label || '';
    group.append(line, hit, title);
    svg.append(group);
    edgeElements.set(edge.id, group);
    edgeLines.set(edge.id, line);
    edgeHits.set(edge.id, hit);
  });
  const ribbonLinks=Array.from(viewport.querySelectorAll('[data-ribbon-wire]'));
  const relations=new Map(edges.map(e=>[e.id,[e.source,e.target]]));
  for (const g of ribbonLinks) relations.set(g.dataset.ribbonWire,g.dataset.endpoints.split(' '));
  const overviewWires = indexWires({svg,buttons:elements,ribbon:ribbonLinks},relations);
  const highlights = createHighlight(viewport,{
    active:()=>overviewWires,scope:root,signal:abort.signal,size:viewRect,
    enabled:()=>!root.hasAttribute('data-executing') && !gesture && !gliding,
    reveal:id=>selectNode(id),
  });

  // 版式变化写进 DOM：框用 transform 放大并挪位，内边距、边框与文字一起放大，不必重新量字号；
  // 连线按放大后的矩形重算，所以框变大时连线自然变短。
  function commitGrowth() {
    if (growth === appliedGrowth) return;
    appliedGrowth = growth;
    nodes.forEach((node) => {
      const rect = rectOf(node);
      const dx = rect.x - node.x + ((growth - 1) * node.width) / 2;
      const dy = rect.y - node.y + ((growth - 1) * node.height) / 2;
      elements.get(node.id).style.transform = `translate(${dx.toFixed(2)}px, ${dy.toFixed(2)}px) scale(${growth.toFixed(5)})`;
    });
    edges.forEach((edge) => {
      const source = byId.get(edge.source);
      const commands = edgePath(edge, source, byId.get(edge.target), rectOf, clearOf(source));
      paths.set(edge.id, commands);
      const path = commands.map((command) => command.join(' ')).join(' ');
      edgeLines.get(edge.id).setAttribute('d', path);
      edgeHits.get(edge.id).setAttribute('d', path);
    });
  }

  // 一组共用字号和升降档阈值，每张卡片只单独保存留白。
  function setBody(body, sizes, top, air) {
    body.style.paddingTop = `${top}px`;
    body.style.setProperty('--rt-air', `${air}px`);
    for (const block of body.children) block.style.fontSize = `${sizes[block.dataset.block]}px`;
  }
  function prepareTier(group, tier, entry) {
    group.tiers[tier] = entry;
    for (const { id } of group.members) {
      const { title, bodies } = blocks.get(id);
      const { titleHeight, offset, air } = entry.layout[id];
      if (tier === 1) title.style.fontSize = `${entry.sizes.title}px`;
      else {
        const body = bodies[tier - 2];
        setBody(body, entry.sizes, titleHeight + offset, air);
        body.dataset.fitted = '';
      }
    }
  }
  function applyTier(node, tier) {
    const { tiers } = groups.get(node.kind);
    const scale = tiers[tier].sizes.title / tiers[1].sizes.title;
    elements.get(node.id).dataset.tier = String(tier);
    blocks.get(node.id).title.style.transform = `translateY(${tiers[tier].layout[node.id].offset}px) scale(${scale})`;
  }

  let stage = null;
  // 字体、行距或内框几何改变时更新缓存版本。同组必须完整命中。
  const text = nodes.map((n) => `${n.kind}|${n.id}|${n.width}x${n.height}|${elements.get(n.id).textContent}`).join('|');
  let hash = 0;
  for (let i = 0; i < text.length; i++) hash = (Math.imul(hash, 31) + text.charCodeAt(i)) | 0;
  const fitKey = `rt-fits-5:${hash}`;
  function restoreFits() {
    let cached;
    try { cached = JSON.parse(localStorage.getItem(fitKey)); } catch { return; }
    for (const [kind, group] of groups) {
      const entries = cached?.[kind];
      const complete = [1, 2, 3].every((tier) => {
        const entry = entries?.[tier];
        return entry && Number.isInteger(entry.index) && entry.index >= 0 && entry.index < 300
          && entry.min === fontSize(entry.index, TIER_BLOCKS[tier].at(-1))
          && TIER_BLOCKS[tier].every((key) => entry.sizes?.[key] === fontSize(entry.index, key))
          && group.members.every(({ id }) => {
            const space = entry.layout?.[id];
            return space && [space.titleHeight, space.offset, space.air].every(n => Number.isFinite(n) && n >= 0);
          });
      });
      if (complete) for (const tier of [1, 2, 3]) prepareTier(group, tier, entries[tier]);
    }
  }

  // A topic revealed during idle measurement finishes the same trial
  // synchronously. Other groups keep their unfinished probes intact.
  function finishTitles(group) {
    if (group.tiers[1]) return;
    const trial = group.titles ??= measureGroup(group, 1);
    while (!trial.next().done) { /* finish before this group is shown */ }
  }
  function* measureGroup(group, tier) {
    if (!stage) {
      stage = document.createElement('div');
      stage.className = 'rt-measure';
      stage.inert = true;
      stage.style.cssText = 'position:absolute;inset:0 auto auto 0;width:0;height:0;visibility:hidden;pointer-events:none;contain:strict;overflow:hidden;';
      root.append(stage);
    }
    const { members, tiers } = group;
    const batch = document.createElement('div');
    stage.append(batch);
    const probes = members.map(({ id }) => {
      // The title and both bodies are absolutely positioned in the same
      // frame. Shaping the two unused passages also costs layout time.
      const probe = elements.get(id).cloneNode(false);
      probe.removeAttribute('data-shown');
      probe.removeAttribute('data-node-id');
      probe.style.transform = 'none';
      probe.dataset.tier = '1';
      const source = blocks.get(id);
      const frame = source.title.parentElement.cloneNode(false);
      const title = tier === 1 ? source.title.cloneNode(true) : null;
      const body = tier > 1 ? source.bodies[tier - 2].cloneNode(true) : null;
      if (title) title.style.transform = 'none';
      probe.append(frame);
      batch.append(probe);
      return { id, title, body, frame, content: title || body };
    });
    for (const p of probes) {
      const rect = p.frame.getBoundingClientRect();
      p.width = rect.width;
      p.height = rect.height;
      p.density = p.content.textContent.length / (p.width * p.height);
    }
    const keys = TIER_BLOCKS[tier];
    const sizesAt = index => Object.fromEntries(keys.map(key => [key, fontSize(index, key)]));
    function sizeProbe(p, sizes) {
      if (!p.content.parentNode) p.frame.append(p.content);
      if (tier === 1) p.title.style.fontSize = `${sizes.title}px`;
      else {
        p.titleHeight = tiers[1].layout[p.id].titleHeight * sizes.title / tiers[1].sizes.title;
        setBody(p.body, sizes, p.titleHeight, 0);
      }
    }
    function fits(p) {
      p.used = p.content.getBoundingClientRect().height;
      return p.used <= p.height && p.content.scrollWidth <= p.width + 0.5;
    }
    // Density only decides where to start. Every card must fit at the
    // winning size. A failed check supplies a tighter upper bound.
    probes.sort((a, b) => b.density - a.density);
    let limiting = probes[0];
    let low = 0;
    let high = tier === 1 ? Math.ceil(Math.log(Math.min(...probes.map(p => p.height)) / 1.5) / Math.log(FONT_STEP))
      : tiers[tier - 1].index;
    let sizes;
    while (high >= 0) {
      low = 0;
      while (low < high) {
        const mid = (low + high + 1) >> 1;
        sizeProbe(limiting, sizesAt(mid));
        if (fits(limiting)) low = mid;
        else high = mid - 1;
        yield;
      }
      sizes = sizesAt(low);
      // The candidates share one size. Write the whole group, then read it
      // in one layout rather than reshaping a new paragraph after each read.
      for (const p of probes) sizeProbe(p, sizes);
      for (const p of probes) {
        if (!fits(p)) {
          limiting = p;
          high = low - 1;
          sizes = null;
          break;
        }
      }
      if (sizes) break;
      yield;
    }
    if (!sizes) {
      batch.remove();
      // An exceptionally long passage must not prevent the rest of the atlas
      // from opening. Its full text remains available in the inspector.
      if (tier > 1) return;
      throw new Error(`Cannot fit atlas title for ${members[0].kind}`);
    }
    // 先在行间和段间消化余量。额外间距设上限，剩余空间上下平分。
    if (tier > 1) {
      for (const p of probes) {
        const paragraphs = p.body.querySelectorAll('.rt-node-summary, .rt-node-link').length;
        const lines = (p.used - p.titleHeight) / (sizes.summary * 1.4);
        p.air = Math.min(sizes.summary * 0.85, (p.height - p.used) / (paragraphs + 0.5 * lines));
      }
      for (const p of probes) p.body.style.setProperty('--rt-air', `${p.air}px`);
    }
    const layout = {};
    for (const p of probes) {
      const used = p.body ? p.body.getBoundingClientRect().height : p.used;
      const fits = used <= p.height;
      layout[p.id] = {
        titleHeight: p.titleHeight ?? p.used,
        offset: (p.height - (fits ? used : p.used)) / 2,
        air: fits ? p.air || 0 : 0,
      };
    }
    batch.remove();
    prepareTier(group, tier, { sizes, index: low, min: Math.min(...Object.values(sizes)), layout });
  }

  function updateTiers(scale) {
    for (const group of groups.values()) {
      const { tiers } = group;
      while (group.active < 3 && tiers[group.active + 1]?.min * scale >= READABLE_PX) group.active++;
      while (group.active > 1 && tiers[group.active].min * scale < READABLE_EXIT_PX) group.active--;
    }
  }

  const noteLayer = svgElement('g', { class: 'rt-notes', 'aria-hidden': 'true' });
  const notes = new Map();
  const sideOf = (edge) => {
    const source = byId.get(edge.source);
    const target = byId.get(edge.target);
    if (edge.type === 'bridge') return source.model === 'shared' ? target.model : source.model;
    return source.model === target.model ? source.model : 'shared';
  };
  edges.forEach((edge) => {
    if (!edge.label) return;
    const holder = svgElement('g', { class: 'rt-edge-note', 'data-edge-id': edge.id, 'data-side': sideOf(edge), 'data-note': 'false' });
    overviewWires.wires.get(edge.id).note=holder;
    const tag = svgElement('g', { class: 'rt-edge-tag' });
    const plate = svgElement('rect', { rx: 3.5, ry: 3.5 });
    const text = svgElement('text', { x: 0, y: 0 });
    text.textContent = edge.label;
    tag.append(plate, text);
    holder.append(tag);
    noteLayer.append(holder);
    notes.set(edge.id, { holder, plate, text, width: 0, height: 0, dimmed: null });
  });
  const intersects = (a, b, margin) => a.x < b.x + b.width + margin && a.x + a.width + margin > b.x
    && a.y < b.y + b.height + margin && a.y + a.height + margin > b.y;
  // The overview has no labels. Shape each distinct caption just once,
  // when the first readable set of wires actually comes to rest.
  function measureNotes() {
    svg.append(noteLayer);
    const metrics = new Map();
    for (const { text } of notes.values()) {
      if (metrics.has(text.textContent)) continue;
      const box = text.getBBox();
      metrics.set(text.textContent, {
        width: Math.ceil(box.width || text.textContent.length * NOTE_PX) + 10,
        height: Math.ceil(box.height || NOTE_PX * 1.2) + 6,
      });
    }
    for (const note of notes.values()) {
      Object.assign(note, metrics.get(note.text.textContent));
      note.plate.setAttribute('x', -note.width / 2);
      note.plate.setAttribute('y', -note.height / 2);
      note.plate.setAttribute('width', note.width);
      note.plate.setAttribute('height', note.height);
    }
  }
  const covered = (points, box) => points.reduce((sum, point) => sum
    + (point.x >= box.x && point.x <= box.x + box.width && point.y >= box.y && point.y <= box.y + box.height ? 1 : 0), 0) / points.length;
  const pointsBox = (points) => {
    let x0 = Infinity; let y0 = Infinity; let x1 = -Infinity; let y1 = -Infinity;
    points.forEach((point) => {
      if (point.x < x0) x0 = point.x;
      if (point.y < y0) y0 = point.y;
      if (point.x > x1) x1 = point.x;
      if (point.y > y1) y1 = point.y;
    });
    return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
  };
  // 纸条跟着框一起放大（幅度小一些，才能继续塞进变短的空隙里），位置在版式变化后重排：
  // 不压可见的框、不压别的纸条、也不盖掉任何一条连线的大半。
  const noteScale = () => Math.sqrt(growth);
  // 按不含遮挡的代价下界排序。找到更优解后，后续候选无法再改进。
  const candidates = [];
  for (const t of NOTE_T) {
    for (const dy of [0, -1, 1, -2, 2]) {
      for (const dx of [0, -0.125, 0.125, -0.25, 0.25, -0.5, 0.5, -1, 1]) {
        candidates.push({ t, dx, dy, cost: Math.abs(t - 0.5) + Math.abs(dx) * 0.25 + Math.abs(dy) * 0.1 });
      }
    }
  }
  candidates.sort((a, b) => a.cost - b.cost);
  function placeNotes(open, shown) {
    if (!noteLayer.isConnected) measureNotes();
    const scale = noteScale();
    const notePaths = new Map(shown.map((id) => [id, samplePath(paths.get(id))]));
    const pathBounds = new Map(Array.from(notePaths, ([id, points]) => [id, pointsBox(points)]));
    const visible = nodes.filter((node) => nodeState.get(node.id).shown !== false).map(rectOf);
    const placedNotes = [];
    let noteFallbacks = 0;
    for (const id of open) {
      const note = notes.get(id);
      const width = note.width * scale;
      const height = note.height * scale;
      const own = notePaths.get(id);
      const reach = height + 4 * scale;
      // 候选位置只落在自己这条连线周围的带子里：先把带子外的框、纸条、连线剔掉，
      // 每格候选只扫附近而不是全图，排出来的位置与全量扫描逐格一致。
      const ownBox = pathBounds.get(id);
      const band = { x: ownBox.x - width * 1.5, y: ownBox.y - reach * 2 - height / 2, width: ownBox.width + width * 3, height: ownBox.height + reach * 4 + height };
      const nearNodes = visible.filter((rect) => intersects(band, rect, NOTE_CLEAR * scale));
      const nearNotes = placedNotes.filter((other) => intersects(band, other, 3 * scale));
      const nearPaths = Array.from(notePaths).filter(([otherId]) => otherId !== id && intersects(band, pathBounds.get(otherId), 0));
      let best = null;
      for (const { t, dx, dy, cost } of candidates) {
        if (best && cost >= best.cost) break;
        const anchor = own[Math.round(t * (own.length - 1))];
        const x = anchor.x + dx * width;
        const y = anchor.y + dy * reach;
        const box = { x: x - width / 2, y: y - height / 2, width, height };
        if (nearNodes.some((rect) => intersects(box, rect, NOTE_CLEAR * scale))
          || nearNotes.some((other) => intersects(box, other, 3 * scale))) continue;
        const ownCover = covered(own, box);
        if (ownCover > NOTE_MAX_COVER) continue;
        let otherCover = 0;
        for (const [otherId, points] of nearPaths) {
          if (!intersects(box, pathBounds.get(otherId), 0)) continue;
          otherCover = Math.max(otherCover, covered(points, box));
          if (otherCover > NOTE_MAX_COVER) break;
        }
        const total = cost + ownCover * 2 + otherCover;
        if (otherCover <= NOTE_MAX_COVER && (!best || total < best.cost)) best = { box, cost: total, x, y };
      }
      // 空间不足时保留线和侧栏的说明，不把文字压在框上。
      note.holder.dataset.note = String(Boolean(best));
      if (!best) { noteFallbacks += 1; continue; }
      placedNotes.push(best.box);
      note.holder.setAttribute('transform', `translate(${best.x.toFixed(2)} ${best.y.toFixed(2)}) scale(${scale.toFixed(4)})`);
    }
    root.dataset.noteFallbacks = String(noteFallbacks);
  }

  function updateURL() {
    const url = new URL(location.href);
    if (url.searchParams.has('focus')) url.searchParams.delete('focus');
    if (selectionKind === 'node') url.hash = `rt-node-${encodeURIComponent(selected)}`;
    else if (url.hash.startsWith('#rt-node-')) url.hash = '';
    try { window.history.replaceState(window.history.state, '', url); } catch { /* Embedded previews may restrict URL changes. */ }
  }
  const textIn = (selector, value) => {
    const element = inspector?.querySelector(selector);
    if (element) { element.textContent = value || ''; element.hidden = !value; }
  };
  function addRelation(list, node, edge, outgoing) {
    const item = document.createElement(list.matches('ul,ol') ? 'li' : 'div');
    item.className = 'rt-relation';
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.rtRelatedTarget = node.id;
    button.textContent = node.title;
    const label = document.createElement('span');
    label.className = 'rt-relation-type';
    label.textContent = edge.label || (edge.type === 'bridge' ? '对照' : edge.type === 'dependency' ? outgoing ? '后续依赖' : '前置依赖' : outgoing ? '下属主题' : '所属主题');
    item.append(label, button);
    if (edge.reason) { const reason = document.createElement('p'); reason.textContent = edge.reason; item.append(reason); }
    list.append(item);
  }
  function updateInspector() {
    const open = Boolean(selected && selectionKind !== 'none');
    if (selected) root.dataset.selected = selected;
    else delete root.dataset.selected;
    root.dataset.selectionKind = selectionKind;
    root.dataset.inspector = open ? 'open' : 'closed';
    root.classList.toggle('has-selection', open);
    if (!inspector) return;
    inspector.dataset.open = String(open);
    invalidateView();
    if (!open) { lastView = viewRect(); return; }
    const node = selectionKind === 'node' ? byId.get(selected) : null;
    const edge = selectionKind === 'edge' ? edgeById.get(selected) : null;
    const source = edge && byId.get(edge.source);
    const target = edge && byId.get(edge.target);
    const structureList = inspector.querySelector('[data-rt-math]');
    if (structureList) {
      structureList.replaceChildren();
      const record = node || (source?.stageKey ? source : target);
      for (const item of mathByStage.get(record?.stageKey) || []) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.dataset.openMath = item.id;
        chip.dataset.mathModel = record.model === 'h3' ? 'h3' : 'wan';
        chip.style.setProperty('--ink-math', item.color);
        chip.style.setProperty('--tint-math', item.tint);
        chip.textContent = item.name + ' · ' + item.formula;
        structureList.append(chip);
      }
    }
    inspector.querySelectorAll('[data-execute]').forEach(button => {
      const sides = [node, source, target].filter(n => n && n.model !== 'shared').map(n => n.model);
      button.hidden = sides.length > 0 && !sides.includes(button.dataset.execute);
    });
    textIn('[data-rt-title]', node?.title || edge?.label || '主题关系');
    textIn('[data-rt-summary]', node?.summary || (source && target ? `${source.title} ${edge.type === 'dependency' ? '→' : '↔'} ${target.title}` : ''));
    // Source details remain in graph data. Shared comparisons are displayed
    // with their two related mechanisms; repeated stage prose appears once.
    const detail = node && (node.kind === 'shared' || node.detail === node.summary) ? '' : node?.detail || edge?.reason || '';
    textIn('[data-rt-detail]', detail);
    const reading = inspector.querySelector('[data-rt-reading]');
    const ids = [node, source, target].flatMap(item => item?.sources || []).map(s => s.lecture).filter(Boolean);
    if (reading && ids.length) readTopic(reading, selected, {
      ids, model: node?.model || (source?.model === target?.model ? source?.model : 'shared'),
      open: (model, op, bookmark, button) =>
        openExecution(model, { id:'read-'+bookmark.id, readOp:op, bookmark, book:bookmark.id,
          at:Number(bookmark.range.split('-')[0]) }, button),
      jump: (model, op, bookmark, button) =>
        openExecution(model, { id: 'read-' + bookmark.id, readOp: op, bookmark }, button),
    });
    else if (reading) reading.hidden = true;
    const openLink = inspector.querySelector('[data-rt-open]');
    const href = node && safeHref(node.href || node.sourceHref);
    if (openLink) {
      openLink.hidden = !href;
      if (href) {
        openLink.href = href;
        openLink.textContent = node.href ? '阅读完整讲义' : '查看来源讲义';
        if (new URL(href).origin !== location.origin) { openLink.target = '_blank'; openLink.rel = 'noreferrer'; }
        else { openLink.removeAttribute('target'); openLink.removeAttribute('rel'); }
      } else openLink.removeAttribute('href');
    }
    const relations = inspector.querySelector('[data-rt-relations]');
    if (relations) {
      relations.replaceChildren();
      if (node) {
        adjacent.get(node.id).forEach((relation) => {
          const outgoing = relation.source === node.id;
          addRelation(relations, byId.get(outgoing ? relation.target : relation.source), relation, outgoing);
        });
        (node.links || []).forEach((entry) => {
          if (!safeHref(entry.href)) return;
          const item = document.createElement(relations.matches('ul,ol') ? 'li' : 'div');
          item.className = 'rt-relation rt-document-link';
          item.append(linkElement(entry.label || entry.title || '关联讲义', entry.href));
          if (entry.reason) { const reason = document.createElement('p'); reason.textContent = entry.reason; item.append(reason); }
          relations.append(item);
        });
      } else if (edge) {
        addRelation(relations, source, { ...edge, label: '联系起点', reason: '' }, false);
        addRelation(relations, target, { ...edge, label: '联系终点', reason: '' }, true);
      }
      relations.hidden = !relations.children.length;
      const section = inspector.querySelector('[data-rt-relations-section]');
      if (section) section.hidden = relations.hidden;
    }
    const sources = inspector.querySelector('[data-rt-sources]');
    if (sources) {
      sources.replaceChildren();
      const records = node ? [node] : [source, target].filter(Boolean);
      const seen = new Set();
      records.forEach((record) => {
        const entries = [...(record.sources || [])];
        if (record.sourceHref) entries.push({ label: 'FFNDS 来源讲义', href: record.sourceHref });
        entries.forEach((entry) => {
          const href = safeHref(typeof entry === 'string' ? entry : entry.href);
          if (!href || seen.has(href)) return;
          seen.add(href);
          const item = document.createElement(sources.matches('ul,ol') ? 'li' : 'div');
          item.append(linkElement(entry.label || entry.title || '来源', href));
          sources.append(item);
        });
      });
      sources.hidden = !sources.children.length;
      const section = inspector.querySelector('[data-rt-sources-section]');
      if (section) section.hidden = sources.hidden;
    }
    // 换一份内容就换一次关键帧名，纸面上的文字重新浮上来而不是直接换字。
    inspector.dataset.swap = inspector.dataset.swap === 'a' ? 'b' : 'a';
    inspector.scrollTop = 0;
    lastView = viewRect();
  }
  function focusRecords(node) {
    if (node.kind === 'model') return overview.filter((entry) => entry.model === node.model);
    if (node.kind === 'shared') return [node, ...adjacent.get(node.id).filter((edge) => edge.type === 'bridge').map((edge) => byId.get(edge.source === node.id ? edge.target : edge.source))];
    if (node.kind === 'stage' && viewRect().width > 640) return [node, ...nodes.filter((entry) => stageFor(entry) === node.id && entry.kind === 'topic')];
    return [node];
  }
  const flowHost = root.querySelector('[data-rt-flow]');
  let flow;
  let flowOrigin;
  let flowRequest = 0;
  const positions = new Map();
  const readingTrail = [];
  function closeExecution() {
    readingTrail.length=0;
    flowRequest++;
    flow?.destroy();
    flow = null;
    positions.clear();
    flowHost.hidden = true;
    flowHost.replaceChildren();
    delete root.dataset.executing;
    requestRender();
    if (idleQueue.length && !idleHandle) scheduleIdle(pump);
    if (mathRequest(executionSearch(location))) {
      const params=new URLSearchParams(executionSearch(location));
      for (const key of ['model','math','step','layer','op','level','field','compare','line','variant','qkv','timing','book','at']) params.delete(key);
      replaceExecution(params);
    }
    for (const el of root.querySelectorAll(':scope > [data-flow-inactive]')) {
      el.inert = false;
      delete el.dataset.flowInactive;
    }
    (flowOrigin || viewport).focus({ preventScroll: true });
    flowOrigin = null;
  }
  function openMath(request, origin) {
    openExecution(request.model, { ...request, id: 'math-' + request.math }, origin);
  }
  function switchModel(request, from) {
    positions.set(from.model + '/' + from.math, from);
    const saved = positions.get(request.model + '/' + request.math);
    openMath(saved || request);
  }
  async function openExecution(model, context, origin) {
    if (!flowHost || (!flowHost.hidden && origin)) return;
    highlights.clear();
    flow?.destroy();
    flow = null;
    cancelAnimation();
    closeSearch();
    if (origin) flowOrigin = origin;
    const ticket = ++flowRequest;
    root.dataset.executing = model;
    for (const el of root.querySelectorAll(':scope > .rt-frame, :scope > .rt-toolbar, :scope > .rt-caption')) {
      if (!el.inert) { el.inert = true; el.dataset.flowInactive = ''; }
    }
    flowHost.hidden = false;
    flowHost.innerHTML = '<button type="button" data-flow-exit>← 返回根图谱</button><p role="status">正在展开模型…</p>';
    const waiting = flowHost.querySelector('[role=status]');
    flowHost.firstElementChild.focus({ preventScroll: true });
    try {
      const { mountExecution } = await resources.workbench.get(message => {
        if (ticket === flowRequest && message) waiting.textContent = message;
      });
      if (ticket !== flowRequest || destroyed) return;
      flow = mountExecution(flowHost, { model, context, nodes, instance, runtime: resources.runtime, readings: resources.readings,
        base: root.dataset.atlasBase, switchModel,
        readingTrail,
        readOther: (model,book,target)=>openExecution(model,{id:'read-'+book,book,...target}) });
      resources.warm();
    } catch (error) {
      if (ticket !== flowRequest || destroyed) return;
      flowHost.innerHTML = '<button type="button" data-flow-exit>← 返回根图谱</button><p role="alert">计算图暂时无法打开，当前位置已保留。</p><button type="button" data-reload-flow>重新加载计算图</button>';
      flowHost.querySelector('[data-reload-flow]').onclick = () => openExecution(model, context);
      if (resources.workbench.ready) console.error(error);
    }
  }
  function activateNode(element) {
    const node = byId.get(element.dataset.nodeId);
    if (flowHost && node?.kind === 'model') openExecution(node.model, node, element);
    else selectNode(element.dataset.nodeId);
  }
  function selectNode(id, options = {}) {
    const node = byId.get(id);
    if (!node) return;
    if (options.remember !== false) remember();
    selected = id;
    selectionKind = 'node';
    focusedGroup = null;
    fitIntent = null;
    closeSearch();
    updateInspector();
    if (options.zoom !== false) {
      let next = fittedCamera(focusRecords(node), node.kind === 'model' ? 0.62 : node.kind === 'shared' ? 1.0 : 1.25, 40);
      // A narrow viewport centres the selected stage at a readable scale.
      // Its attached summaries remain reachable by panning.
      if (['stage', 'topic'].includes(node.kind) && next.z < TOPIC_SCALE + 0.04) next = fittedCamera([node], 1.05, 26);
      setCamera(next, options.animate !== false);
    } else requestRender();
    if (options.url !== false) updateURL();
  }
  function selectEdge(id) {
    const edge = edgeById.get(id);
    if (!edge) return;
    remember();
    selected = id;
    selectionKind = 'edge';
    focusedGroup = null;
    fitIntent = null;
    closeSearch();
    updateInspector();
    setCamera(fittedCamera([byId.get(edge.source), byId.get(edge.target)], 1.08), true);
    updateURL();
  }
  function clearSelection(restoreFocus = false) {
    const previous = selectionKind === 'node' && elements.get(selected);
    const world = toWorld(viewCentre());
    selected = null;
    selectionKind = 'none';
    updateInspector();
    const point = viewCentre();
    setCamera({ x: point.x - world.x * camera.z, y: point.y - world.y * camera.z, z: camera.z });
    updateURL();
    if (restoreFocus) (previous && previous.dataset.shown !== 'false' ? previous : viewport).focus({ preventScroll: true });
  }
  function showAll(rememberView = true, animate = true) {
    if (rememberView) remember();
    // An explicit overview command also ends any interrupted gesture. Clear
    // ownership before releasing capture because capture-loss events can bubble.
    const captured = Array.from(pointers.keys());
    pointers.clear();
    gesture = null;
    suppressClickUntil = 0;
    consumedTouchTap = false;
    root.dataset.dragging = 'false';
    viewport.dataset.dragging = 'false';
    captured.forEach((id) => { if (viewport.hasPointerCapture(id)) viewport.releasePointerCapture(id); });
    selected = null;
    selectionKind = 'none';
    focusedGroup = null;
    fitIntent = 'all';
    updateInspector();
    setCamera(fittedCamera(overview, 0.62, viewRect().width < 600 ? 16 : 40), animate);
    updateURL();
  }
  function showGroup(model) {
    const records = overview.filter((node) => node.model === model);
    if (!records.length) return;
    remember();
    selected = null;
    selectionKind = 'none';
    focusedGroup = model;
    fitIntent = model;
    updateInspector();
    setCamera(fittedCamera(records, 0.62, 32), true);
    updateURL();
  }
  function restoreSnapshot(record, animate = true) {
    if (!finiteCamera(record)) return;
    selectionKind = record.selectionKind === 'node' && byId.has(record.selected) ? 'node'
      : record.selectionKind === 'edge' && edgeById.has(record.selected) ? 'edge' : 'none';
    selected = selectionKind === 'none' ? null : record.selected;
    focusedGroup = ['wan', 'h3', 'shared'].includes(record.focusedGroup) ? record.focusedGroup : null;
    fitIntent = null;
    updateInspector();
    const point = viewCentre();
    const oldView = record.view && ['x', 'y', 'width', 'height'].every((key) => Number.isFinite(record.view[key])) ? record.view : viewRect();
    const oldPoint = viewCentre(oldView);
    setCamera({ x: record.x + point.x - oldPoint.x, y: record.y + point.y - oldPoint.y, z: record.z }, animate);
    updateURL();
  }
  function closeSearch() {
    if (results) results.hidden = true;
    if (search) search.setAttribute('aria-expanded', 'false');
  }
  function updateSearch() {
    if (!results || !search) return;
    const query = search.value.normalize('NFKC').trim().toLocaleLowerCase();
    results.replaceChildren();
    if (!query) { closeSearch(); return; }
    const matches = nodes.map((node) => {
      const title = `${node.title} ${node.shortTitle || ''}`.normalize('NFKC').toLocaleLowerCase();
      const rest = `${node.summary || ''} ${node.detail || ''} ${node.model} ${node.id}`.normalize('NFKC').toLocaleLowerCase();
      return { node, score: title.includes(query) ? 2 : rest.includes(query) ? 1 : 0 };
    }).filter((entry) => entry.score).sort((a, b) => b.score - a.score).slice(0, 12);
    matches.forEach(({ node }) => {
      const item = document.createElement(results.matches('ul,ol') ? 'li' : 'div');
      const button = document.createElement('button');
      button.className = 'rt-search-result';
      button.type = 'button';
      button.dataset.rtSearchTarget = node.id;
      const label = document.createElement('strong');
      label.textContent = node.title;
      const description = document.createElement('small');
      description.textContent = `${node.model === 'wan' ? 'Wan' : node.model === 'h3' ? 'H3' : '共同主题'} · ${node.summary || node.shortTitle || ''}`;
      button.append(label, description);
      item.append(button);
      results.append(item);
    });
    const mathMatches = essays.filter(item => [item.name, item.formula, item.prompt, item.rule, item.slug]
      .some(value => value.normalize('NFKC').toLocaleLowerCase().includes(query)));
    for (const note of mathMatches) {
      const item = document.createElement('div');
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.openMath = note.id;
      button.dataset.mathModel = note.id === 'modalities' || note.id === 'mass' ? 'h3' : 'wan';
      button.textContent = '数学结构 · ' + note.name;
      const label = document.createElement('small');
      label.textContent = note.prompt;
      button.append(label);
      item.append(button);
      results.append(item);
    }
    if (!matches.length && !mathMatches.length) {
      const empty = document.createElement(results.matches('ul,ol') ? 'li' : 'p');
      empty.className = 'rt-search-empty';
      empty.textContent = `未找到“${search.value.trim()}”。可试“注意力”或“FFN”。`;
      results.append(empty);
    }
    results.hidden = false;
    search.setAttribute('aria-expanded', 'true');
  }
  function drawMini(view) {
    if (!mini) return;
    const ctx = mini.getContext('2d');
    if (!ctx) return;
    const width = mini.width;
    const height = mini.height;
    const margin = 10;
    const bounds = layout.boundsOf(nodes);
    const scale = Math.min((width - margin * 2) / bounds.width, (height - margin * 2) / bounds.height);
    const ox = (width - bounds.width * scale) / 2 - bounds.x * scale;
    const oy = (height - bounds.height * scale) / 2 - bounds.y * scale;
    miniProjection = { scale, ox, oy };
    ctx.clearRect(0, 0, width, height);
    overview.forEach((node) => {
      const rect = rectOf(node);
      ctx.fillStyle = tone[node.model] || tone.shared;
      ctx.globalAlpha = 0.45;
      ctx.fillRect(ox + rect.x * scale, oy + rect.y * scale, Math.max(3, rect.width * scale), Math.max(2, rect.height * scale));
    });
    nodes.filter((node) => node.level && visibleNodes.has(node.id)).forEach((node) => {
      const rect = rectOf(node);
      ctx.fillStyle = tone[node.model] || tone.shared;
      ctx.globalAlpha = 0.75;
      ctx.fillRect(ox + rect.x * scale, oy + rect.y * scale, Math.max(2, rect.width * scale), Math.max(2, rect.height * scale));
    });
    ctx.globalAlpha = 1;
    ctx.strokeStyle = '#2b454f';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ox + ((view.x - camera.x) / camera.z) * scale, oy + ((view.y - camera.y) / camera.z) * scale, view.width / camera.z * scale, view.height / camera.z * scale);
  }
  function render() {
    frame = 0;
    if (destroyed || root.hasAttribute('data-executing')) return;
    if (!overviewReady) prepareOverview();
    growth = growthAt(camera.z);
    if (layout.growth !== growth) layout.apply(growth);
    commitGrowth();
    const effective = camera.z * growth;
    const detail = effective >= DETAIL_SCALE ? 'detail' : effective >= TOPIC_SCALE ? 'topics' : 'overview';
    const view = viewRect();
    const atRest = camera.x === goal.x && camera.y === goal.y && camera.z === goal.z;
    // The selected comparison keeps its two branch identities at every scale;
    // leaf rendering still waits until the camera reaches the summary level.
    const expanded = expandedStages();
    const { related, activeEdges } = selectionNeighborhood();
    const contextNodes = new Set(nodes.filter((node) => expanded.has(stageFor(node))).map((node) => node.id));
    const expandedKey = Array.from(expanded).join(' ');
    const scaleText = camera.z.toFixed(6);
    if (appliedDetail !== detail) { appliedDetail = detail; root.dataset.detail = detail; }
    if (appliedExpanded !== expandedKey) { appliedExpanded = expandedKey; root.dataset.expandedStages = expandedKey; }
    root.dataset.cameraX = camera.x.toFixed(4);
    root.dataset.cameraY = camera.y.toFixed(4);
    root.dataset.cameraScale = scaleText;
    root.dataset.growth = growth.toFixed(4);
    root.dataset.minScale = overviewScale(view).toFixed(6);
    ribbon.update(camera, overviewScale(view), view, Boolean(selected));
    canvas.style.transform = `translate(${camera.x.toFixed(2)}px, ${camera.y.toFixed(2)}px) scale(${scaleText})`;
    canvas.style.transformOrigin = '0 0';
    visibleNodes.clear();
    const onScreenNodes = new Set();
    const blooming = new Set();
    updateTiers(effective);
    nodes.forEach((node) => {
      const element = elements.get(node.id);
      const shown = !node.level || detail !== 'overview' && (expanded.has(stageFor(node)) || selectionKind === 'node' && selected === node.id);
      const isSelected = selectionKind === 'node' && selected === node.id;
      const isRelated = related.has(node.id);
      const inContext = contextNodes.has(node.id);
      const dimmed = Boolean(selected) && !isRelated && !inContext;
      const rect = rectOf(node);
      const onScreen = rect.x * camera.z + camera.x < view.x + view.width && (rect.x + rect.width) * camera.z + camera.x > view.x
        && rect.y * camera.z + camera.y < view.y + view.height && (rect.y + rect.height) * camera.z + camera.y > view.y;
      const tab = shown && onScreen ? 0 : -1;
      const state = nodeState.get(node.id);
      if (state.shown !== shown) {
        state.shown = shown;
        element.dataset.shown = String(shown);
      }
      if (state.selected !== isSelected) {
        state.selected = isSelected;
        element.dataset.selected = String(isSelected);
        element.setAttribute('aria-pressed', String(isSelected));
        element.setAttribute('aria-expanded', String(isSelected));
      }
      if (state.related !== isRelated) { state.related = isRelated; element.dataset.related = String(isRelated); }
      if (state.inContext !== inContext) { state.inContext = inContext; element.dataset.inContext = String(inContext); }
      if (state.dimmed !== dimmed) { state.dimmed = dimmed; element.dataset.dimmed = String(dimmed); }
      if (state.tab !== tab) { state.tab = tab; element.tabIndex = tab; }
      // 藏起来的纸片不升档：它在 display:none 里换档没有过渡，等它摊开时字会直接蹦出来。
      const group = groups.get(node.kind);
      if (shown && !group.tiers[1]) finishTitles(group);
      const tier = shown ? group.active : 1;
      if (group.tiers[1] && state.tier !== tier) { state.tier = tier; applyTier(node, tier); }
      if (tier === 3) blooming.add(node.id);
      if (shown) visibleNodes.add(node.id);
      if (shown && onScreen) onScreenNodes.add(node.id);
    });
    const shownEdges = [];
    const openNotes = [];
    edges.forEach((edge) => {
      const group = edgeElements.get(edge.id);
      const active = activeEdges.has(edge.id);
      const inContext = edge.type === 'structure' && contextNodes.has(edge.source) && contextNodes.has(edge.target);
      const shown = visibleNodes.has(edge.source) && visibleNodes.has(edge.target) && (edge.type !== 'dependency' || active);
      const dimmed = Boolean(selected) && !active && !inContext;
      const isSelected = selectionKind === 'edge' && selected === edge.id;
      const width = active ? '2.7' : edge.type === 'structure' && byId.get(edge.source).kind === 'model' ? '2.7' : '1.35';
      const onScreen = onScreenNodes.has(edge.source) || onScreenNodes.has(edge.target);
      const tab = shown && onScreen && (edge.type === 'bridge' || active) ? '0' : '-1';
      const state = edgeState.get(edge.id);
      if (state.shown !== shown) { state.shown = shown; group.dataset.shown = String(shown); }
      if (state.active !== active) { state.active = active; group.dataset.active = String(active); }
      if (state.inContext !== inContext) { state.inContext = inContext; group.dataset.inContext = String(inContext); }
      if (state.dimmed !== dimmed) { state.dimmed = dimmed; group.dataset.dimmed = String(dimmed); }
      if (state.selected !== isSelected) {
        state.selected = isSelected;
        group.dataset.selected = String(isSelected);
        group.setAttribute('aria-pressed', String(isSelected));
      }
      if (state.width !== width) { state.width = width; edgeLines.get(edge.id).style.strokeWidth = width; }
      if (state.tab !== tab) { state.tab = tab; group.setAttribute('tabindex', tab); }
      if (shown) shownEdges.push(edge.id);
      const note = notes.get(edge.id);
      if (note) {
        // 注解跟随两端里先开花的那一框；它自己也要读得清才显形。
        const legible = NOTE_PX * noteScale() * camera.z >= (state.note ? READABLE_EXIT_PX : READABLE_PX);
        const open = shown && legible && (blooming.has(edge.source) || blooming.has(edge.target));
        state.note = open;
        if (open) openNotes.push(edge.id);
        else if (note.holder.dataset.note === 'true') note.holder.dataset.note = 'false';
        if (note.dimmed !== dimmed) { note.dimmed = dimmed; note.holder.dataset.dimmed = String(dimmed); }
      }
    });
    const resting = atRest && gesture?.kind !== 'pinch';
    if (resting) highlights.schedule();
    else highlights.clear();
    const key = openNotes.length ? JSON.stringify([growth, ...visibleNodes, shownEdges, openNotes]) : '';
    if (key !== placedKey) {
      if (key && resting) {
        placeNotes(openNotes, shownEdges);
        placedKey = key;
      } else if (placedKey) {
        noteLayer.querySelectorAll('[data-note="true"]').forEach((holder) => { holder.dataset.note = 'false'; });
        root.dataset.noteFallbacks = '0';
        placedKey = '';
      }
    }
    const readoutText = `${Math.round(effective * 100)}%`;
    if (readout && appliedReadout !== readoutText) { appliedReadout = readoutText; readout.textContent = readoutText; }
    const levelText = detail === 'overview' ? '结构全景' : detail === 'topics' ? '讲义摘要' : '主题细节';
    if (levelLabel && appliedLevel !== levelText) { appliedLevel = levelText; levelLabel.textContent = levelText; }
    if (crumb) {
      const node = selectionKind === 'node' && byId.get(selected);
      const edge = selectionKind === 'edge' && edgeById.get(selected);
      const crumbText = node ? `${node.model === 'wan' ? 'Wan' : node.model === 'h3' ? 'H3' : '共同主题'} / ${node.shortTitle || node.title}`
        : edge ? edge.label || '主题关系' : focusedGroup === 'wan' ? 'Wan 的解析' : focusedGroup === 'h3' ? 'H3 的解析' : focusedGroup === 'shared' ? '共同主题' : '双模型全景';
      if (appliedCrumb !== crumbText) { appliedCrumb = crumbText; crumb.textContent = crumbText; }
    }
    const backDisabled = !history.length;
    if (appliedBack !== backDisabled) { appliedBack = backDisabled; backButtons.forEach((button) => { button.disabled = backDisabled; }); }
    const fitDisabled = !selected;
    if (appliedFit !== fitDisabled) { appliedFit = fitDisabled; fitButtons.forEach((button) => { button.disabled = fitDisabled; }); }
    const focusKey = focusedGroup || '';
    if (appliedFocus !== focusKey) {
      appliedFocus = focusKey;
      focusButtons.forEach((button) => { button.setAttribute('aria-pressed', String(button.dataset.rtFocus === focusedGroup)); });
    }
    // 小地图在运动中每三帧重画一次，静止后必定补画，拖动时不再抢主画面的帧。
    const cameraKey = `${camera.x.toFixed(1)}|${camera.y.toFixed(1)}|${scaleText}`;
    miniFrame += 1;
    if (atRest || cameraKey === lastCameraKey || miniFrame % 3 === 0) { lastCameraKey = cameraKey; drawMini(view); }
    clearTimeout(persistTimer);
    persistTimer = setTimeout(persist, 180);
  }
  function requestRender() { if (!frame && !destroyed) frame = requestAnimationFrame(render); }

  // A stationary touch is handled at pointerup below. Its compatibility click
  // is only a duplicate, and may target a different element after camera focus.
  // A fresh pointerdown always begins a new action; keyboard clicks stay native.
  on(root, 'pointerdown', () => { consumedTouchTap = false; }, { capture: true });
  on(root, 'click', (event) => {
    if (consumedTouchTap && event.detail !== 0) {
      consumedTouchTap = false;
      event.preventDefault();
      event.stopImmediatePropagation();
    }
  }, { capture: true });
  on(root, 'click', (event) => {
    if (event.target.closest('[data-flow-exit]')) { closeExecution(); return; }
    const cover = event.target.closest('[data-cover]');
    if (cover) { ribbon.setMode(cover.dataset.cover); requestRender(); return; }
    const math = event.target.closest('[data-open-math]');
    if (math) {
      openMath(essayRequest(essayById.get(math.dataset.openMath),math.dataset.mathModel), math.closest('[data-rt-results]') ? search : math);
      return;
    }
    const execute = event.target.closest('[data-execute]');
    if (execute) {
      const edge = edgeById.get(selected);
      const context = byId.get(selected) || [byId.get(edge?.source), byId.get(edge?.target)].find(n => n?.model === execute.dataset.execute);
      openExecution(execute.dataset.execute, context, execute);
      return;
    }
    const control = event.target.closest('[data-rt-act]');
    if (control) {
      const action = control.dataset.rtAct;
      if (action === 'all') showAll();
      if (action === 'in') zoomAt(1.25, viewCentre(), true);
      if (action === 'out') zoomAt(1 / 1.25, viewCentre(), true);
      if (action === 'reset') zoomAt(scaleForEffective(1) / goal.z, viewCentre(), true);
      if (action === 'close') clearSelection(true);
      if (action === 'back' && history.length) restoreSnapshot(history.pop());
      if (action === 'fit-selection') {
        if (selectionKind === 'node') selectNode(selected);
        else if (selectionKind === 'edge') selectEdge(selected);
      }
      return;
    }
    const group = event.target.closest('[data-rt-focus]');
    if (group) { event.preventDefault(); showGroup(group.dataset.rtFocus); return; }
    const result = event.target.closest('[data-rt-search-target], [data-rt-related-target]');
    if (result) { selectNode(result.dataset.rtSearchTarget || result.dataset.rtRelatedTarget); viewport.focus({ preventScroll: true }); }
  });
  function activateStructure(target) {
    openMath(essayRequest(essayById.get(target.dataset.rtStructure),target.dataset.mathModel), target);
  }
  on(viewport, 'click', (event) => {
    if (performance.now() < suppressClickUntil && event.detail !== 0) { event.preventDefault(); event.stopPropagation(); return; }
    if (event.detail > 1) return;
    const node = event.target.closest('[data-node-id]');
    const edge = event.target.closest('[data-edge-id]');
    const structure = event.target.closest('[data-rt-structure]');
    if (structure) activateStructure(structure);
    else if (node) activateNode(node);
    else if (edge) selectEdge(edge.dataset.edgeId);
  });
  on(viewport, 'dblclick', (event) => {
    if (event.target.closest('a, input, textarea, [data-rt-inspector]')) return;
    event.preventDefault();
    zoomAt(1.5, pointerPosition(event), true);
  });
  on(viewport, 'wheel', (event) => {
    if (event.target.closest('[data-rt-inspector], [data-rt-results], input, select, textarea')) return;
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewRect().height : 1;
    if (event.shiftKey) {
      fitIntent = null;
      setCamera({ ...camera, x: camera.x - event.deltaY * unit, y: camera.y - event.deltaX * unit });
    } else zoomAt(Math.exp(-wheelTravel(event) * (event.ctrlKey ? .0025 : .0012)), pointerPosition(event), true);
  }, { passive: false });

  function startPinch() {
    const [a, b] = Array.from(pointers.values());
    const midpoint = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    gesture = { kind: 'pinch', distance: Math.max(1, Math.hypot(b.x - a.x, b.y - a.y)), anchor: captureAnchor(midpoint, camera), z: camera.z, moved: true };
    pointers.forEach((_, id) => { try { viewport.setPointerCapture(id); } catch { /* Pointer can already be released. */ } });
    suppressClickUntil = performance.now() + 300;
  }
  on(viewport, 'pointerdown', (event) => {
    if (event.button !== 0 && event.pointerType !== 'touch') return;
    if (event.target.closest('a, input, textarea, select, [data-rt-inspector], [data-rt-mini], button:not(.rt-node)')) return;
    if (pointers.size >= 2) return;
    if (!pointers.size) suppressClickUntil = 0;
    cancelAnimation();
    const point = pointerPosition(event);
    pointers.set(event.pointerId, point);
    if (pointers.size === 1) gesture = {
      kind: 'pan', start: point, last: point, moved: false,
      pointerType: event.pointerType,
      tapTarget: event.target.closest('[data-node-id], [data-edge-id], [data-rt-structure]'),
    };
    else startPinch();
  });
  on(viewport, 'pointermove', (event) => {
    if (!pointers.has(event.pointerId) || !gesture) return;
    const point = pointerPosition(event);
    pointers.set(event.pointerId, point);
    if (pointers.size === 2 && gesture.kind === 'pinch') {
      const [a, b] = Array.from(pointers.values());
      const midpoint = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
      const z = clamp(gesture.z * Math.hypot(b.x - a.x, b.y - a.y) / gesture.distance, overviewScale(), MAX_SCALE);
      fitIntent = null;
      setCamera(cameraForAnchor(gesture.anchor, z, midpoint));
      root.dataset.dragging = 'true';
      viewport.dataset.dragging = 'true';
      event.preventDefault();
    } else if (gesture.kind === 'pan') {
      if (!gesture.moved && Math.hypot(point.x - gesture.start.x, point.y - gesture.start.y) < 5) return;
      if (!gesture.moved) {
        gesture.moved = true;
        try { viewport.setPointerCapture(event.pointerId); } catch { /* Pointer can already be released. */ }
      }
      fitIntent = null;
      setCamera({ ...camera, x: camera.x + point.x - gesture.last.x, y: camera.y + point.y - gesture.last.y });
      gesture.last = point;
      root.dataset.dragging = 'true';
      viewport.dataset.dragging = 'true';
      event.preventDefault();
    }
  }, { passive: false });
  function endPointer(event) {
    if (!pointers.has(event.pointerId)) return;
    const moved = gesture?.moved;
    let tapTarget = null;
    if (event.type === 'pointerup' && event.pointerType === 'touch' && pointers.size === 1
      && gesture?.kind === 'pan' && gesture.pointerType === 'touch' && !moved && gesture.tapTarget) {
      const point = pointerPosition(event);
      const released = document.elementFromPoint(event.clientX, event.clientY)?.closest('[data-node-id], [data-edge-id], [data-rt-structure]');
      if (released === gesture.tapTarget && Math.hypot(point.x - gesture.start.x, point.y - gesture.start.y) < 5) tapTarget = released;
    }
    // A press can also stop a running zoom before its final placement pass.
    if (gesture?.kind === 'pinch' || !placedKey) requestRender();
    pointers.delete(event.pointerId);
    if (viewport.hasPointerCapture(event.pointerId)) viewport.releasePointerCapture(event.pointerId);
    if (moved) suppressClickUntil = performance.now() + 300;
    if (pointers.size === 1) {
      const point = Array.from(pointers.values())[0];
      gesture = { kind: 'pan', start: point, last: point, moved: true };
    } else { gesture = null; root.dataset.dragging = 'false'; viewport.dataset.dragging = 'false'; }
    if (tapTarget) {
      consumedTouchTap = true;
      if (tapTarget.dataset.rtStructure) activateStructure(tapTarget);
      else if (tapTarget.dataset.nodeId) activateNode(tapTarget);
      else if (tapTarget.dataset.edgeId) selectEdge(tapTarget.dataset.edgeId);
    }
    persist();
  }
  on(viewport, 'pointerup', endPointer);
  on(viewport, 'pointercancel', endPointer);
  on(window, 'pointerup', endPointer);
  on(window, 'pointercancel', endPointer);
  on(viewport, 'lostpointercapture', (event) => {
    // Touch has implicit capture on the initial button. Moving that capture to
    // the viewport emits a bubbling loss event on the button, not an ended drag.
    if (event.target === viewport && !viewport.hasPointerCapture(event.pointerId) && pointers.has(event.pointerId)) endPointer(event);
  });
  on(viewport, 'keydown', (event) => {
    if (event.target.closest('input, textarea, select, [data-rt-inspector]')) return;
    const structure = event.target.closest('[data-rt-structure]');
    if (structure && ['Enter', ' '].includes(event.key)) { event.preventDefault(); activateStructure(structure); return; }
    const edge = event.target.closest('[data-edge-id]');
    if (edge && ['Enter', ' '].includes(event.key)) { event.preventDefault(); selectEdge(edge.dataset.edgeId); return; }
    if (['+', '=', '-', '_'].includes(event.key)) { event.preventDefault(); zoomAt(['+', '='].includes(event.key) ? 1.25 : 1 / 1.25, viewCentre(), true); }
    else if (['0', 'Home'].includes(event.key)) { event.preventDefault(); showAll(); }
    else if (event.key.startsWith('Arrow')) {
      event.preventDefault();
      const distance = event.shiftKey ? 130 : 56;
      fitIntent = null;
      setCamera({ ...camera, x: camera.x + (event.key === 'ArrowLeft' ? distance : event.key === 'ArrowRight' ? -distance : 0), y: camera.y + (event.key === 'ArrowUp' ? distance : event.key === 'ArrowDown' ? -distance : 0) });
    }
  });
  on(root, 'keydown', (event) => {
    if (event.key !== 'Escape') return;
    event.preventDefault();
    if (flowHost && !flowHost.hidden) { closeExecution(); return; }
    if (results && !results.hidden) { closeSearch(); search?.focus(); }
    else if (selected) clearSelection(true);
    else cancelAnimation();
  });
  on(search, 'input', updateSearch);
  on(search, 'focus', () => { if (search.value.trim()) updateSearch(); });
  on(search, 'keydown', (event) => {
    if (event.key === 'ArrowDown' && results && !results.hidden) { event.preventDefault(); results.querySelector('button')?.focus(); }
    if (event.key === 'Enter' && results && !results.hidden) { const first = results.querySelector('button'); if (first) { event.preventDefault(); first.click(); } }
  });
  on(results, 'keydown', (event) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    const buttons = Array.from(results.querySelectorAll('button'));
    if (!buttons.length) return;
    event.preventDefault();
    const index = buttons.indexOf(document.activeElement);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1 : clamp(index + (event.key === 'ArrowDown' ? 1 : -1), 0, buttons.length - 1);
    buttons[next].focus();
  });
  on(document, 'pointerdown', (event) => { if (results && !results.hidden && event.target !== search && !results.contains(event.target)) closeSearch(); });
  on(mini, 'click', (event) => {
    if (!miniProjection) return;
    const box = mini.getBoundingClientRect();
    const x = (event.clientX - box.left) * mini.width / box.width;
    const y = (event.clientY - box.top) * mini.height / box.height;
    const world = { x: (x - miniProjection.ox) / miniProjection.scale, y: (y - miniProjection.oy) / miniProjection.scale };
    const point = viewCentre();
    fitIntent = null;
    setCamera({ ...camera, x: point.x - world.x * camera.z, y: point.y - world.y * camera.z }, true);
  });
  function focusFromURL() {
    const url = new URL(location.href);
    let id = url.searchParams.get('focus');
    if (!id && url.hash.startsWith('#rt-node-')) { try { id = decodeURIComponent(url.hash.slice(9)); } catch { return null; } }
    return byId.has(id) ? id : null;
  }
  function resized() {
    if (resizeFrame) cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(() => {
      resizeFrame = 0;
      invalidateView();
      const next = viewRect();
      if (lastView && next.width === lastView.width && next.height === lastView.height) return;
      if (fitIntent) {
        const records = fitIntent === 'all' ? overview : overview.filter((node) => node.model === fitIntent);
        setCamera(fittedCamera(records, 0.62, next.width < 600 ? 16 : 40));
      } else if (lastView) setCamera({ ...camera, x: camera.x + (next.width - lastView.width) / 2, y: camera.y + (next.height - lastView.height) / 2 });
      lastView = next;
      requestRender();
    });
  }
  const resizeObserver = new ResizeObserver(resized);
  resizeObserver.observe(viewport);
  on(window, 'resize', resized);
  on(window, 'pagehide', persist);
  on(window, 'hashchange', () => { const id = focusFromURL(); if (id && (selected !== id || selectionKind !== 'node')) selectNode(id, { url: false }); });
  on(root, 'click', (event) => { if (event.target.closest('a[href]')) persist(); }, { capture: true });

  // 页面自带 hidden 的节点换成 data-shown，显隐与出入场过渡交给样式表。
  elements.forEach((element) => {
    if (element.hidden) { element.hidden = false; element.dataset.shown = 'false'; }
  });
  if (inspector) { inspector.hidden = false; inspector.dataset.open = 'false'; }

  const requested = focusFromURL();
  let stored;
  try { stored = JSON.parse(sessionStorage.getItem(storageKey)); } catch { /* A fresh overview is the default. */ }
  Object.assign(camera, fittedCamera(overview, 0.62, viewRect().width < 600 ? 16 : 40));
  Object.assign(goal, camera);
  lastView = viewRect();
  const canRestore = stored?.signature === signature && finiteCamera(stored.state);
  // A new shared deep link wins. Returning from a lesson with the same focus
  // restores the exact pan/zoom that was saved before navigation.
  if (requested && (!canRestore || stored.state.selected !== requested || stored.state.selectionKind !== 'node')) selectNode(requested, { remember: false, animate: false });
  else if (canRestore) {
    history = Array.isArray(stored.history) ? stored.history.filter(finiteCamera).slice(-16) : [];
    restoreSnapshot(stored.state, false);
  } else updateInspector();
  let overviewReady = false;
  const idleQueue = [];
  let idleHandle = 0;
  function prepareOverview() {
    overviewReady = true;
    restoreFits();
    for (const [kind, group] of groups) if (kind !== 'topic') finishTitles(group);
    // 入场按从上到下的顺序错开：同一批纸片依次浮上来。
    nodes.filter(n => n.kind !== 'topic').sort((a, b) => a.y - b.y || a.x - b.x).forEach((node, index) => {
      elements.get(node.id).style.setProperty('--rt-order', String(index));
    });
    edges.forEach((edge, index) => edgeElements.get(edge.id).style.setProperty('--rt-order', String(index % 12)));
    root.dataset.rtIntro = 'true';
    introTimer = window.setTimeout(() => { delete root.dataset.rtIntro; }, 760);
    // 摘要优先，各层级整组提交，避免同一层在加载过程中出现不同字号。
    for (const tier of [2, 3]) for (const group of groups.values()) {
      if (tier === 2 && !group.tiers[1]) idleQueue.push({ group, tier: 1 });
      if (!group.tiers[tier]) idleQueue.push({ group, tier });
    }
    if (idleQueue.length) scheduleIdle(pump);
    else root.dataset.rtFits = 'true';
  }
  function scheduleIdle(callback) {
    if (destroyed || root.hasAttribute('data-executing')) return;
    idleHandle = window.requestIdleCallback ? window.requestIdleCallback(callback, { timeout: 120 }) : window.setTimeout(callback, 32);
  }
  function pump(deadline) {
    idleHandle = 0;
    if (destroyed || root.hasAttribute('data-executing')) return;
    if (animation || root.dataset.dragging === 'true') { scheduleIdle(pump); return; }
    const job = idleQueue[0];
    if (job && !job.group.tiers[job.tier] && (job.tier === 1 || job.group.tiers[job.tier - 1])) {
      const measuring = job.tier === 1
        ? (job.group.titles ??= measureGroup(job.group, 1))
        : (job.trial ??= measureGroup(job.group, job.tier));
      const end = performance.now() + Math.min(6, deadline?.timeRemaining() ?? 6);
      while (!measuring.next().done) {
        if (performance.now() >= end) { scheduleIdle(pump); return; }
      }
    }
    idleQueue.shift();
    if (idleQueue.length) { scheduleIdle(pump); return; }
    try {
      localStorage.setItem(fitKey, JSON.stringify(Object.fromEntries(Array.from(groups, ([kind, group]) => [kind, group.tiers]))));
    } catch { /* Storage may be disabled. */ }
    root.dataset.rtFits = 'true';
    requestRender();
  }
  // A direct lesson link needs no overview text or entrance animation.
  // First draw (or resume) the root when the reader returns to it.
  root.dataset.rtReady = 'true';
  const math = mathRequest(executionSearch(location));
  if (math && flowHost && document.querySelector('[data-rt]') === root) openMath(math, viewport);
  else { render(); resources.warm(); }

  function destroy() {
    if (flowHost && !flowHost.hidden) closeExecution();
    ribbon.destroy();
    persist();
    destroyed = true;
    cancelAnimation();
    if (frame) cancelAnimationFrame(frame);
    if (resizeFrame) cancelAnimationFrame(resizeFrame);
    if (idleHandle) { if (window.cancelIdleCallback) window.cancelIdleCallback(idleHandle); else clearTimeout(idleHandle); }
    if (stage) { stage.remove(); stage = null; }
    clearTimeout(persistTimer);
    clearTimeout(introTimer);
    delete root.dataset.rtIntro;
    resizeObserver.disconnect();
    abort.abort();
    controllers.delete(root);
    delete root.dataset.rtReady;
    delete root.dataset.rtFits;
  }
  on(document, 'astro:before-swap', destroy, { once: true });
  return { destroy };
}

export function initResearchTree() {
  if (typeof document === 'undefined') return () => {};
  const active = [];
  document.querySelectorAll('[data-rt]').forEach((root) => {
    let controller = controllers.get(root);
    if (!controller) { controller = createController(root); if (controller) controllers.set(root, controller); }
    if (controller) active.push(controller);
  });
  return () => active.forEach((controller) => controller.destroy());
}
