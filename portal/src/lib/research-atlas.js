/**
 * A reading graph over the source-derived research tree.
 * Coordinates express editorial grouping. Only `dependency` edges express a
 * directed dependency; a shared question is a comparison, not a causal path.
 */
export const STAGES = [
  { key: 'encode', title: '条件编码', shortTitle: '条件编码' },
  { key: 'entry', title: '入口与坐标', shortTitle: '入口坐标' },
  { key: 'attention', title: '注意力读取', shortTitle: '注意力' },
  { key: 'write', title: '残差与 FFN', shortTitle: '前馈写回' },
  { key: 'loop', title: '输出与采样', shortTitle: '采样循环' },
  { key: 'decode', title: '解码与执行', shortTitle: '解码执行' },
];

// These labels and destinations are presentation choices. Scientific summaries,
// comparison endpoints and their reasons come from the verified source tree.
const SHARED = [
  { key: 'encode', shortTitle: '条件编码', portal: 'question:wan-h3-tower' },
  { key: 'entry', shortTitle: '位置与布局', portal: 'question:wan-h3-phase-recovery' },
  { key: 'attention', shortTitle: '条件读取', portal: 'question:wan-h3-tower' },
  { key: 'write', shortTitle: '写回与接力', portal: 'question:ffn-interventions' },
  { key: 'loop', shortTitle: '层间与步间', portal: 'question:wan-h3-tower' },
  { key: 'decode', shortTitle: '音画解码', portal: 'question:wan-h3-research-spectrum' },
];

const unique = (items, key = (item) => item.href) => [...new Map(items.filter(Boolean).map((item) => [key(item), item])).values()];
const slug = (value) => value.replace(/[^a-zA-Z0-9_-]+/g, '-');
const cleanTitle = (value) => value.replace(/^第[一二三四五六七八九十\d]+讲\s*[·｜：:]\s*/, '').replace(/^\d+[A-Z]?\s*[·｜：.]\s*/, '');

export function buildResearchAtlas(tree, { byId = new Map(), itemPath = () => '', portalPath = (path) => path, relations = [] } = {}) {
  const records = unique([
    ...tree.trees.flatMap((model) => [...model.stages.flatMap((stage) => stage.nodes), ...(model.extra || [])]),
    ...tree.band.shared,
  ], (node) => node.file);
  const fileMap = new Map(records.map((node) => [node.file, node]));
  const nodes = [];
  const edges = [];
  const topicByPortal = new Map();
  const sourceFor = (record) => ({ label: record.title, href: record.href, lecture: record.id });
  const hrefFor = (record) => record.portalPath
    ? portalPath(record.portalPath)
    : byId.has(record.portal) ? itemPath(byId.get(record.portal)) : record.href;
  const materialLinks = (records) => unique(records.map((record) => ({ label: cleanTitle(record.title), href: hrefFor(record) })));
  const edge = (source, target, type, reason, label) => edges.push({ id: `${type}:${source}:${target}`, source, target, type, reason, label });

  for (const model of tree.trees) {
    const left = model.id === 'wan';
    const rootX = left ? 400 : 1700;
    const rootId = `model-${model.id}`;
    const allRecords = model.stages.flatMap((stage) => stage.nodes);
    const tower = allRecords.find((node) => node.file === (left ? '07A_WAN_WHOLE_MODEL.md' : '07B_H3_WHOLE_MODEL.md'));
    nodes.push({
      id: rootId, kind: 'model', model: model.id, level: 0,
      x: rootX, y: 14, width: 360, height: 110,
      title: model.title, shortTitle: left ? 'Wan2.2' : 'H3',
      kicker: left ? '视频条件分路' : '音视文联合序列',
      summary: left ? '视频流按层读取外部条件。' : '模态行在联合读取中交换信息。',
      detail: model.summary,
      href: tower ? hrefFor(tower) : '', sourceHref: tower?.href,
      sources: tower ? [sourceFor(tower)] : [], links: materialLinks(allRecords),
    });

    for (const [index, phase] of STAGES.entries()) {
      const sourceStage = model.stages.find((stage) => stage.stageKey === phase.key || stage.id === `${model.id}-${phase.key}`);
      if (!sourceStage) throw new Error(`Research atlas requires aligned stage ${model.id}-${phase.key}`);
      const stageId = `stage-${model.id}-${phase.key}`;
      const title = sourceStage.title;
      const summary = sourceStage.detail;
      const stageRecords = sourceStage.nodes;
      const stageY = 220 + index * 180;
      nodes.push({
        id: stageId, parentId: rootId, kind: 'stage', model: model.id, stageKey: phase.key, level: 0,
        x: rootX + 30, y: stageY, width: 300, height: 112,
        order: String(index + 1).padStart(2, '0'), kicker: phase.title, title, shortTitle: phase.shortTitle, summary,
        detail: sourceStage.detail || summary,
        href: stageRecords[0] ? hrefFor(stageRecords[0]) : '', sourceHref: stageRecords[0]?.href,
        sources: stageRecords.map(sourceFor), links: materialLinks(stageRecords),
      });
      edge(rootId, stageId, 'structure', `${model.title} 在「${phase.title}」阶段的解析入口。`, '解析阶段');

      const groups = new Map();
      for (const record of stageRecords) {
        const key = record.portalPath || record.portal || record.file;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(record);
      }
      [...groups.values()].forEach((members, topicIndex) => {
        const record = members[0];
        const item = byId.get(record.portal);
        const id = `topic-${model.id}-${phase.key}-${slug(record.id || record.file)}`;
        const title = cleanTitle(record.title);
        const topic = {
          id, parentId: stageId, kind: 'topic', model: model.id, stageKey: phase.key, level: 1,
          x: left ? 24 : 2116,
          y: stageY + 56 - groups.size * 84 + topicIndex * 168,
          width: 330, height: 154, title, shortTitle: title,
          kicker: members.length > 1 ? `${record.kind} · ${members.length} 份来源` : record.kind,
          summary: record.summary || item?.summary || record.fix || summary,
          detail: [record.fix && `观察条件：${record.fix}`, record.earliest && `最早观察接口：${record.earliest}`, item?.prediction && `讲义命题：${item.prediction}`].filter(Boolean).join('\n\n'),
          href: hrefFor(record), sourceHref: record.href,
          sources: unique([...members.map(sourceFor), ...members.flatMap((node) => node.evidence || [])]),
          links: materialLinks(members), portal: record.portal,
        };
        nodes.push(topic);
        if (record.portal) {
          if (!topicByPortal.has(record.portal)) topicByPortal.set(record.portal, []);
          topicByPortal.get(record.portal).push(topic);
        }
        edge(stageId, id, 'structure', `${title} 展开「${phase.title}」中的具体机制。`, '展开讲义');
      });
    }
  }

  for (const [index, theme] of SHARED.entries()) {
    const id = `shared-${theme.key}`;
    const comparison = tree.band.compare.find((row) => row.stageKey === theme.key);
    if (!comparison) throw new Error(`Missing verified comparison ${theme.key}`);
    const sharedRecords = tree.band.shared.filter((record) => record.stageKey === theme.key);
    const records = unique([
      ...['wan', 'h3'].map((model) => fileMap.get(comparison[model].file)),
      ...sharedRecords,
    ].filter(Boolean), (record) => record.file);
    const item = byId.get(theme.portal);
    nodes.push({
      id, kind: 'shared', model: 'shared', stageKey: theme.key, level: 0,
      x: 1045, y: 212 + index * 180, width: 370, height: 128,
      title: comparison.question, shortTitle: theme.shortTitle,
      summary: comparison.summary,
      detail: `Wan2.2：${comparison.wan.text}\n\nMiniMax H3：${comparison.h3.text}`,
      kicker: '共同主题', href: item ? itemPath(item) : '', sourceHref: records[0]?.href,
      sources: unique(records.map(sourceFor)), links: materialLinks(records),
    });
    for (const model of ['wan', 'h3']) {
      const endpoint = comparison[model];
      edge(`stage-${model}-${theme.key}`, id, 'bridge', endpoint.text, model === 'wan' ? 'Wan 中的机制' : 'H3 中的机制');
    }
  }

  // Existing conceptual dependencies stay directed and retain their stated
  // reason. Comparisons and source citations are not promoted to causal edges.
  for (const relation of relations) {
    if (relation.type !== 'requires') continue;
    for (const from of topicByPortal.get(relation.from) || []) {
      const targets = topicByPortal.get(relation.to) || [];
      const to = targets.find((candidate) => candidate.model === from.model);
      if (to && to.id !== from.id) edge(from.id, to.id, 'dependency', relation.reason, '阅读前置');
    }
  }

  const nodeIds = new Set(nodes.map((node) => node.id));
  if (nodeIds.size !== nodes.length) throw new Error('Research atlas node IDs must be unique');
  for (const link of edges) {
    if (!nodeIds.has(link.source) || !nodeIds.has(link.target) || !link.reason) throw new Error(`Incomplete atlas relationship ${link.id}`);
  }
  return {
    schema: 'seethetruth-reading-atlas-v1', source: tree.source,
    nodes, edges: unique(edges, (link) => link.id),
    bounds: { x: 0, y: -280, width: 2470, height: 1860 },
    counts: { sources: records.length, stages: 12, themes: SHARED.length },
  };
}
