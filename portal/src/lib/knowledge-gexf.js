// Keep individual lecture files addressable even when several open the same
// portal page. A Markdown hyperlink carries no prerequisite semantics.
export function knowledgeGraph(tree, items, relations, itemPath) {
  const nodes = new Map();
  const edges = [];
  function addNode(id, label, attributes) {
    if (nodes.has(id)) throw new Error(`Duplicate knowledge node: ${id}`);
    nodes.set(id, { id, label, attributes });
  }
  function connect(source, target, relation, reason, scope, sources) {
    if (!nodes.has(source) || !nodes.has(target)) throw new Error(`Unknown knowledge endpoint: ${source} → ${target}`);
    edges.push({ source, target, label: relation, attributes: { relation, reason, scope, sources: sources?.join(' ') } });
  }
  for (const item of items) {
    addNode(item.id, item.title, { category: item.type, url: itemPath(item), summary: item.summary });
  }
  for (const edge of relations) {
    connect(edge.from, edge.to, edge.type, edge.reason, edge.scope, edge.sources);
  }
  const records = new Map([
    ...tree.trees.flatMap((model) => [...model.stages.flatMap((stage) => stage.nodes), ...(model.extra || [])]),
    ...tree.band.shared,
  ].map((record) => [record.file, record]));
  const lecture = (file) => `lecture:${file}`;
  for (const record of records.values()) {
    addNode(lecture(record.file), record.title, {
      category: 'lecture', url: record.href, summary: record.summary, stage: record.stageKey, commit: record.source.commit,
    });
  }
  for (const record of records.values()) {
    const id = lecture(record.file);
    if (record.portal) connect(id, record.portal, 'portal_entry', '对应的门户讲义', 'navigation', [record.href]);
    // A source can cite several sections of the same file. Preserve each
    // caption without counting repeated links as independent graph edges.
    for (const [file, links] of Map.groupBy(record.internal, (link) => link.file)) {
      connect(id, lecture(file), 'links_to', links.map((link) => link.title).join(' / '), 'reference', [record.href]);
    }
  }
  for (const row of tree.band.compare) {
    addNode(row.id, row.question, { category: 'comparison', summary: row.summary, stage: row.stageKey });
    for (const side of [row.wan, row.h3]) {
      connect(lecture(side.file), row.id, 'comparison', side.text, 'conceptual', [side.href]);
    }
  }
  return { nodes: [...nodes.values()], edges };
}

const xml = (value) => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll('\n', '&#10;');

export function toGexf({ nodes, edges }) {
  const fields = (kind, names) => `<attributes class="${kind}">${names.map((name) =>
    `<attribute id="${name}" title="${name}" type="string"/>`).join('')}</attributes>`;
  const values = (attributes) => `<attvalues>${Object.entries(attributes).filter(([, value]) => value)
    .map(([name, value]) => `<attvalue for="${name}" value="${xml(value)}"/>`).join('')}</attvalues>`;
  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<gexf xmlns="http://gexf.net/1.3" version="1.3">',
    '<graph mode="static" defaultedgetype="directed">',
    fields('node', ['category', 'url', 'summary', 'stage', 'commit']),
    fields('edge', ['relation', 'reason', 'scope', 'sources']),
    '<nodes>',
    ...nodes.map(({ id, label, attributes }) => `<node id="${xml(id)}" label="${xml(label)}">${values(attributes)}</node>`),
    '</nodes><edges>',
    ...edges.map(({ source, target, label, attributes }, id) =>
      `<edge id="${id}" source="${xml(source)}" target="${xml(target)}" label="${xml(label)}">${values(attributes)}</edge>`),
    '</edges></graph></gexf>',
  ].join('\n');
}
