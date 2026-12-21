/**
 * 放大时的版式：框按倍数 g 增大，框之间的空隙按 1/g^p 缩短，连线随之变短。
 * g = 1 必须逐像素还原图谱给出的基线版式，全景的适配比例才继续成立。
 * 这里只做算术：输入节点基线矩形，输出任意 g 下的矩形与坐标映射，不碰 DOM。
 */
export const GROWTH = Object.freeze({
  // 相机每比全景多放大一倍，框先多涨多少；随后平滑收敛到 max。
  k: 0.45,
  max: 2.4,
  gapExponent: 1.25,
  // 空隙缩短的下限。主题列与主干列之间要留给根节点连线的竖轨。
  minBandGap: 30,
  minCoreGap: 36,
  minRowGap: 24,
  minTopicGap: 10,
  minRootGap: 30,
});

export function growthFor(scale, base) {
  const ratio = base > 0 ? scale / base : 1;
  if (!(ratio > 1)) return 1;
  const span = GROWTH.max - 1;
  return 1 + span * Math.tanh((GROWTH.k * (ratio - 1)) / span);
}

const interpolate = (pairs, value, from, to) => {
  const first = pairs[0];
  const last = pairs.at(-1);
  if (!first) return value;
  if (value <= first[from]) return first[to];
  if (value >= last[from]) return last[to];
  let low = 0;
  let high = pairs.length - 1;
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if (pairs[mid][from] <= value) low = mid; else high = mid;
  }
  const a = pairs[low];
  const b = pairs[high];
  const span = b[from] - a[from];
  return span > 0 ? a[to] + ((value - a[from]) / span) * (b[to] - a[to]) : a[to];
};

export function createGrowthLayout(nodes) {
  const base = new Map(nodes.map((node) => [node.id, { x: node.x, y: node.y, width: node.width, height: node.height }]));
  const shrink = (baseGap, minimum, g) => Math.max(minimum, baseGap / g ** GROWTH.gapExponent);

  // 列带：主题列、主干列（根节点与阶段共用一条带）、共同主题列。
  const bandKey = (node) => (node.kind === 'topic' ? `topic:${node.model}` : node.kind === 'shared' ? 'shared' : `core:${node.model}`);
  const bands = [];
  nodes.forEach((node) => {
    const key = bandKey(node);
    let band = bands.find((entry) => entry.key === key);
    if (!band) { band = { key, members: [], topic: node.kind === 'topic' }; bands.push(band); }
    band.members.push(node);
  });
  bands.forEach((band) => {
    band.left = Math.min(...band.members.map((node) => node.x));
    band.right = Math.max(...band.members.map((node) => node.x + node.width));
    band.width = band.right - band.left;
  });
  bands.sort((a, b) => a.left - b.left);
  bands.forEach((band, index) => { band.baseGap = index ? band.left - bands[index - 1].right : 0; });
  const centreX = (bands[0].left + bands.at(-1).right) / 2;

  // 行：阶段行按基线中心排序；同一阶段的阶段框与共同主题框共用一个行中心。
  const stageNodes = nodes.filter((node) => node.kind === 'stage');
  const rows = [...new Set(stageNodes.map((node) => node.stageKey))].map((key) => {
    const members = stageNodes.filter((node) => node.stageKey === key);
    return { key, baseCy: members.reduce((sum, node) => sum + node.y + node.height / 2, 0) / members.length };
  }).sort((a, b) => a.baseCy - b.baseCy);
  const rowIndex = new Map(rows.map((row, index) => [row.key, index]));
  const basePitch = rows.length > 1 ? Math.max(...rows.slice(1).map((row, index) => row.baseCy - rows[index].baseCy)) : 0;
  const blockCentreY = rows.length ? (rows[0].baseCy + rows.at(-1).baseCy) / 2 : 0;
  const rowBoxes = nodes.filter((node) => node.kind === 'stage' || node.kind === 'shared')
    .map((node) => ({ node, baseGap: basePitch - node.height }));

  const roots = nodes.filter((node) => node.kind === 'model').map((node) => {
    const first = stageNodes.filter((entry) => entry.model === node.model).sort((a, b) => a.y - b.y)[0];
    return { node, first, baseGap: first ? first.y - (node.y + node.height) : 0 };
  });

  // 主题组：同一模型同一阶段的主题排成一摞，整体挂在阶段行的中心上。
  const groups = [];
  nodes.filter((node) => node.kind === 'topic').forEach((node) => {
    const key = `${node.model}:${node.stageKey}`;
    let group = groups.find((entry) => entry.key === key);
    if (!group) { group = { key, model: node.model, stageKey: node.stageKey, members: [] }; groups.push(group); }
    group.members.push(node);
  });
  groups.forEach((group) => {
    group.members.sort((a, b) => a.y - b.y || a.x - b.x);
    const first = group.members[0];
    const last = group.members.at(-1);
    group.baseCentre = (first.y + last.y + last.height) / 2;
    const pitches = group.members.slice(1).map((member, index) => member.y - group.members[index].y);
    group.baseGap = pitches.length ? Math.min(...pitches) - first.height : 14;
  });

  let rects = new Map();
  let forwardX = [];
  let forwardY = [];
  let inverseX = [];
  let inverseY = [];
  let current = 0;
  let portraitPadding = 0;
  const sharedGap = band => band.key === 'shared' || band.key === 'core:h3';
  const compactWidth = bands.filter(b => !b.topic).reduce((s, b) => s + b.width +
    (sharedGap(b) ? GROWTH.minCoreGap : 0), 0);
  // Portrait overview borrows the blank vertical space for mathematical
  // labels. The underlying card rectangles and their type metrics stay fixed.
  function configure(width, height, bounds) {
    const phone = width < 600 && height >= Math.max(520, width * 1.17);
    const available = height - 174;
    const scale = Math.max(.06, Math.min((width - 32) / compactWidth,
      (available - (rows.length - 1) * 35) / (bounds.height - (rows.length - 1) * (basePitch - 128)), .36));
    const room = phone ? Math.max(0, (available / scale - bounds.height) / (rows.length - 1)) : 0;
    if (room !== portraitPadding) {
      portraitPadding = room;
      current = 0;
    }
    return room > 0 ? scale : 0;
  }

  // 坐标映射只取列带与行的边缘：它们在基线与放大后都严格递增，映射才单调。
  // 行内各框共用行中心，边缘之间的线性插值对行内任意一点都是精确的。
  const rowEdges = rows.map((row) => {
    const members = rowBoxes.filter(({ node }) => node.stageKey === row.key).map(({ node }) => node);
    return {
      key: row.key,
      baseTop: Math.min(...members.map((node) => node.y)),
      baseBottom: Math.max(...members.map((node) => node.y + node.height)),
    };
  });
  const dedupe = (points) => {
    const bucket = new Map();
    points.forEach(([key, value]) => {
      const entry = bucket.get(key) || { sum: 0, count: 0 };
      entry.sum += value;
      entry.count += 1;
      bucket.set(key, entry);
    });
    const pairs = [...bucket.entries()].sort((a, b) => a[0] - b[0]).map(([key, entry]) => [key, entry.sum / entry.count]);
    return [pairs, pairs.map(([key, value]) => [value, key]).sort((a, b) => a[0] - b[0])];
  };

  function apply(g) {
    current = g;
    rects = new Map();
    const gaps = bands.map((band, index) => {
      if (!index) return 0;
      const previous = bands[index - 1];
      if (portraitPadding && sharedGap(band)) return GROWTH.minCoreGap;
      return shrink(band.baseGap, band.topic || previous.topic ? GROWTH.minBandGap : GROWTH.minCoreGap, g);
    });
    const total = bands.reduce((sum, band) => sum + band.width * g, 0) + gaps.reduce((sum, gap) => sum + gap, 0);
    let cursor = centreX - total / 2;
    bands.forEach((band, index) => {
      band.gapBefore = gaps[index];
      band.gapAfter = gaps[index + 1] ?? Infinity;
      cursor += gaps[index];
      band.members.forEach((node) => {
        const from = base.get(node.id);
        rects.set(node.id, { x: cursor + (from.x - band.left) * g, y: from.y * g, width: from.width * g, height: from.height * g });
      });
      cursor += band.width * g;
    });

    const pitch = Math.max(0, ...rowBoxes.map(({ node, baseGap }) =>
      node.height * g + shrink(baseGap + portraitPadding, GROWTH.minRowGap, g)));
    const rowCy = (index) => blockCentreY + (index - (rows.length - 1) / 2) * pitch;
    rowBoxes.forEach(({ node }) => {
      const rect = rects.get(node.id);
      rect.y = rowCy(rowIndex.get(node.stageKey) ?? 0) - rect.height / 2;
    });
    roots.forEach(({ node, first, baseGap }) => {
      if (!first) return;
      const rect = rects.get(node.id);
      rect.y = rects.get(first.id).y - shrink(baseGap, GROWTH.minRootGap, g) - rect.height;
    });
    groups.forEach((group) => {
      const index = rowIndex.get(group.stageKey) ?? 0;
      const centre = rowCy(index) + (group.baseCentre - rows[index].baseCy);
      const gap = shrink(group.baseGap, GROWTH.minTopicGap, g);
      const height = group.members.reduce((sum, member) => sum + member.height * g, 0) + gap * (group.members.length - 1);
      let y = centre - height / 2;
      group.members.forEach((member) => {
        const rect = rects.get(member.id);
        rect.y = y;
        y += rect.height + gap;
      });
    });

    [forwardX, inverseX] = dedupe(bands.flatMap((band) => {
      const left = Math.min(...band.members.map((node) => rects.get(node.id).x));
      const right = Math.max(...band.members.map((node) => { const rect = rects.get(node.id); return rect.x + rect.width; }));
      return [[band.left, left], [band.right, right]];
    }));
    [forwardY, inverseY] = dedupe([
      ...rowEdges.map((row) => {
        const members = rowBoxes.filter(({ node }) => node.stageKey === row.key).map(({ node }) => rects.get(node.id));
        return [
          [row.baseTop, Math.min(...members.map((rect) => rect.y))],
          [row.baseBottom, Math.max(...members.map((rect) => rect.y + rect.height))],
        ];
      }).flat(),
      ...roots.map(({ node }) => { const rect = rects.get(node.id); return [[node.y, rect.y], [node.y + node.height, rect.y + rect.height]]; }).flat(),
    ]);
    return rects;
  }

  apply(1);

  return {
    apply,
    configure,
    get growth() { return current; },
    rectOf: (node) => rects.get(node.id),
    bandOf: (node) => bands.find((band) => band.members.includes(node)),
    boundsOf(records) {
      const list = (records.length ? records : nodes).map((node) => rects.get(node.id));
      const x = Math.min(...list.map((rect) => rect.x));
      const y = Math.min(...list.map((rect) => rect.y));
      return {
        x, y,
        width: Math.max(...list.map((rect) => rect.x + rect.width)) - x,
        height: Math.max(...list.map((rect) => rect.y + rect.height)) - y,
      };
    },
    // 间隙里的点没有所属的框：按各框边缘的对应关系分段线性换算，锚点才连续。
    mapX: (value) => interpolate(forwardX, value, 0, 1),
    mapY: (value) => interpolate(forwardY, value, 0, 1),
    inverseX: (value) => interpolate(inverseX, value, 0, 1),
    inverseY: (value) => interpolate(inverseY, value, 0, 1),
    bands, rows, groups,
  };
}
