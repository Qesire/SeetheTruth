import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildResearchAtlas } from '../src/lib/research-atlas.js';
import { GROWTH, createGrowthLayout, growthFor } from '../src/lib/atlas-growth.js';

const portal = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(import.meta.url);
const tree = JSON.parse(readFileSync(join(portal, 'knowledge/research-tree.json'), 'utf8'));
const catalog = require(join(portal, 'scripts/build.cjs')).buildCatalog();
const byId = new Map(catalog.questions.map((item) => [item.id, { ...item, group: 'questions', slug: item.id.split(':')[1] }]));
const atlas = buildResearchAtlas(tree, {
  byId,
  portalPath: (path) => `/portal/${path}`,
  itemPath: (item) => `/portal/${item.group}/${item.slug}/`,
  relations: catalog.relations,
});
const nodes = atlas.nodes;
const layout = createGrowthLayout(nodes);
const levels = [1, 1.05, 1.1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, GROWTH.max];
const overlaps = (a, b) => a.x < b.x + b.width - 1e-6 && a.x + a.width > b.x + 1e-6
  && a.y < b.y + b.height - 1e-6 && a.y + a.height > b.y + 1e-6;
const centreY = (rect) => rect.y + rect.height / 2;

test('g = 1 逐像素还原图谱给出的基线版式', () => {
  layout.apply(1);
  for (const node of nodes) {
    const rect = layout.rectOf(node);
    assert.ok(Math.abs(rect.x - node.x) < 1e-6 && Math.abs(rect.y - node.y) < 1e-6, node.id);
    assert.ok(Math.abs(rect.width - node.width) < 1e-6 && Math.abs(rect.height - node.height) < 1e-6, node.id);
  }
});

test('任意放大倍数下，同时可见的框互不重叠，行中心保持对齐', () => {
  const overview = nodes.filter((node) => !node.level);
  for (const g of levels) {
    layout.apply(g);
    for (const [index, a] of overview.entries()) {
      for (const b of overview.slice(index + 1)) {
        assert.ok(!overlaps(layout.rectOf(a), layout.rectOf(b)), `${g} ${a.id} / ${b.id}`);
      }
    }
    for (const group of layout.groups) {
      for (const [index, a] of group.members.entries()) {
        for (const b of group.members.slice(index + 1)) {
          assert.ok(!overlaps(layout.rectOf(a), layout.rectOf(b)), `${g} ${a.id} / ${b.id}`);
        }
        for (const other of overview) {
          assert.ok(!overlaps(layout.rectOf(a), layout.rectOf(other)), `${g} ${a.id} / ${other.id}`);
        }
      }
    }
    const stages = nodes.filter((node) => node.kind === 'stage' || node.kind === 'shared');
    for (const stageKey of new Set(stages.map((node) => node.stageKey))) {
      const centres = stages.filter((node) => node.stageKey === stageKey).map((node) => centreY(layout.rectOf(node)));
      for (const value of centres) assert.ok(Math.abs(value - centres[0]) < 1e-6, `${g} ${stageKey}`);
    }
  }
});

test('框随 g 增大，相邻列带之间的空隙缩短且不低于下限', () => {
  const gapAt = (g) => {
    layout.apply(g);
    return layout.bands.slice(1).map((band, index) => {
      const previous = layout.bands[index];
      const left = Math.min(...band.members.map((node) => layout.rectOf(node).x));
      const right = Math.max(...previous.members.map((node) => { const rect = layout.rectOf(node); return rect.x + rect.width; }));
      const minimum = band.topic || previous.topic ? GROWTH.minBandGap : GROWTH.minCoreGap;
      return { gap: left - right, minimum, box: layout.rectOf(band.members[0]).width };
    });
  };
  const base = gapAt(1);
  let previous = base;
  for (const g of levels.slice(1)) {
    const current = gapAt(g);
    current.forEach((entry, index) => {
      assert.ok(entry.gap <= previous[index].gap + 1e-6, `${g} 列带空隙不缩短`);
      assert.ok(entry.gap >= entry.minimum - 1e-6, `${g} 列带空隙低于下限`);
      // 连线相对框的长度随放大变短：框放大 g 倍，空隙最多按 1/g^p 缩短。
      assert.ok(entry.gap / entry.box < base[index].gap / base[index].box, `${g} 连线没有相对变短`);
    });
    previous = current;
  }
  for (const node of nodes) {
    layout.apply(1);
    const rect = layout.rectOf(node);
    layout.apply(GROWTH.max);
    const grown = layout.rectOf(node);
    assert.ok(Math.abs(grown.width - rect.width * GROWTH.max) < 1e-6, node.id);
    assert.ok(Math.abs(grown.height - rect.height * GROWTH.max) < 1e-6, node.id);
  }
});

test('放大倍数从全景的 1 起步，单调上升并收敛到上限', () => {
  const base = 0.45;
  assert.equal(growthFor(base, base), 1);
  assert.equal(growthFor(base * 0.5, base), 1);
  let previous = 1;
  for (const ratio of [1.1, 1.5, 2, 3, 5, 8, 12]) {
    const g = growthFor(base * ratio, base);
    assert.ok(g > previous, `ratio ${ratio}`);
    assert.ok(g < GROWTH.max, `ratio ${ratio}`);
    // 框在屏幕上比相机比例更大：同样的缩放下字更大。
    assert.ok(g * ratio > ratio, `ratio ${ratio}`);
    previous = g;
  }
});

test('间隙里的点按列带与行的边缘连续换算，映射单调', () => {
  for (const g of [1.2, 1.8, GROWTH.max]) {
    layout.apply(g);
    for (const node of nodes.filter((entry) => entry.kind !== 'topic')) {
      const rect = layout.rectOf(node);
      for (const [fx, fy] of [[0.3, 0.7], [0, 0], [1, 1], [0.5, 0.5]]) {
        const world = { x: rect.x + rect.width * fx, y: rect.y + rect.height * fy };
        const baseX = node.x + node.width * fx;
        const baseY = node.y + node.height * fy;
        assert.ok(Math.abs(layout.mapX(baseX) - world.x) < 1e-6, `${g} ${node.id} x`);
        assert.ok(Math.abs(layout.mapY(baseY) - world.y) < 1e-6, `${g} ${node.id} y`);
      }
    }
    const bounds = layout.boundsOf(nodes);
    for (const axis of ['x', 'y']) {
      const map = axis === 'x' ? layout.mapX : layout.mapY;
      const inverse = axis === 'x' ? layout.inverseX : layout.inverseY;
      const from = axis === 'x' ? bounds.x : bounds.y;
      const to = from + (axis === 'x' ? bounds.width : bounds.height);
      let previous = -Infinity;
      for (let step = 0; step <= 200; step += 1) {
        const base = from + ((to - from) * step) / 200;
        const value = map(base);
        assert.ok(value >= previous - 1e-6, `${g} ${axis} 映射必须单调`);
        previous = value;
        if (step > 0 && step < 200) assert.ok(Math.abs(map(inverse(value)) - value) < 1e-6, `${g} ${axis} 往返`);
      }
    }
  }
});
