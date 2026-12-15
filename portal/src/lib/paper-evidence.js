export const PAPER_EVIDENCE_SCHEMA = 'seethetruth-paper-evidence-v1';
export const MAX_EVIDENCE_BYTES = 5 * 1024 * 1024;

const object = value => value && typeof value === 'object' && !Array.isArray(value);
const encode = value => new TextEncoder().encode(JSON.stringify(value));

export function inspectCapture(runtime, record) {
  if (record.schema === 'seethetruth-real-model-trace-v1') {
    const checked = runtime.core.inspectEvidence('real_model', 'validate_import', { trace: record });
    return {
      kind: 'model',
      evidence: checked.evidenceTier,
      summary: checked.data.summary,
      provenance: record.provenance,
    };
  }
  if (record.schema === 'seethetruth-telemetry-v1') {
    const checked = runtime.core.inspectEvidence('telemetry', 'validate_import', { data: record });
    return {
      kind: 'telemetry',
      evidence: checked.evidenceTier,
      ...checked.data,
      operators: record.operators,
    };
  }
  if (record.schema === runtime.snapshots.SCHEMA) {
    const restored = runtime.snapshots.restore(runtime.core, record);
    return {
      kind: 'snapshot',
      evidence: restored.evidence,
      observation: restored.observation,
      state: restored.record.stateTrace ?? null,
      step: restored.checkpoint?.index ?? 0,
      sourceHref: restored.sourceHref,
    };
  }
  throw Error('请选择 SeetheTruth 模型采集、Profiler 记录或原生观测快照 JSON。');
}

export function readPaperEvidence(runtime, input, paperId, fileName) {
  if (!object(input) || !/^paper:[a-z0-9]+(?:-[a-z0-9]+)*$/.test(paperId)) {
    throw Error('需要一个 JSON 记录和有效的论文标识。');
  }
  const packaged = input.schema === PAPER_EVIDENCE_SCHEMA;
  if (packaged && input.paperId !== paperId) throw Error('这份记录属于另一篇论文。');
  const name = packaged ? input.name : fileName?.replace(/\.json$/i, '');
  const record = packaged ? input.record : input;
  if (typeof name !== 'string' || !name.trim() || name.length > 200 || !object(record)) {
    throw Error('记录缺少有效的文件名或采集数据。');
  }
  const packet = { schema: PAPER_EVIDENCE_SCHEMA, paperId, name: name.trim(), record };
  if (encode(packet).byteLength > MAX_EVIDENCE_BYTES) throw Error('记录超过 5 MB。');
  return { packet, view: inspectCapture(runtime, record) };
}

export async function evidenceDigest(record) {
  const bytes = await globalThis.crypto.subtle.digest('SHA-256', encode(record));
  return Array.from(new Uint8Array(bytes), value => value.toString(16).padStart(2, '0')).join('');
}
