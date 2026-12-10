const number = value => Number.isFinite(value) ? Number(value.toPrecision(6)).toString() : '—';

export const recordTypes = {
  model: '模型采集',
  telemetry: 'Profiler 记录',
  snapshot: '观测快照',
};

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function metrics(entries) {
  const list = el('dl', undefined, 'evidence-facts');
  for (const [label, value] of entries) list.append(el('dt', label), el('dd', value));
  return list;
}

function samples(title, entries) {
  const detail = el('details', undefined, 'evidence-samples');
  detail.append(el('summary', title));
  for (const [label, values] of entries) {
    detail.append(el('h4', `${label} · 前 ${values.length} 个扁平元素`), el('p', values.map(number).join('，')));
  }
  return detail;
}

function renderModel(host, view) {
  const { summary, provenance } = view;
  host.append(
    el('p', '格式已检查，模型运行来源由采集文件声明。', 'evidence-label'),
    metrics([
      ['模型', provenance.modelId], ['修订', provenance.revision], ['模块', summary.module],
      ['设备', provenance.device], ['Loss', number(summary.loss)],
      ['权重形状', summary.weight.shape.join(' × ')],
      ['权重 RMS', number(summary.weight.rms)], ['梯度 RMS', number(summary.gradient.rms)],
    ]),
    samples('查看权重、梯度和激活样本', [
      ['权重', summary.weight.sample], ['梯度', summary.gradient.sample],
      ['输入激活', summary.activations.input], ['输出激活', summary.activations.output],
    ]),
  );
}

function renderTelemetry(host, view) {
  const lead = view.synthetic ? '合成遥测。' : '格式已检查，采集来源由文件声明。';
  host.append(
    el('p', lead, 'evidence-label'),
    metrics([
      ['算子条目', view.counts.operators], ['模块条目', view.counts.modules],
      ['张量采样', view.counts.snapshots],
    ]),
  );
  if (!view.operators.length) return;
  const table = el('table');
  const header = table.createTHead().insertRow();
  for (const title of ['算子', '调用次数', '自身 CPU（ms）', '自身设备（ms）']) {
    const th = el('th', title);
    th.scope = 'col';
    header.append(th);
  }
  const hasDeviceTime = view.operators.some(operator => operator.self_device_ms > 0);
  const timeKey = hasDeviceTime ? 'self_device_ms' : 'self_cpu_ms';
  const timing = hasDeviceTime ? '设备' : 'CPU';
  table.createCaption().textContent = `按算子自身${timing}时间排序，最多显示前 12 项`;
  if (hasDeviceTime) host.append(el('p', '设备列显示 Profiler 归到各条目的时间。算子与 GPU 内核可能记录同一次执行，逐行查看。'));
  const body = table.createTBody();
  const ranked = operator => operator[timeKey] ?? -1;
  const operators = [...view.operators].sort((a, b) => ranked(b) - ranked(a)).slice(0, 12);
  for (const operator of operators) {
    const row = body.insertRow();
    for (const item of [operator.name, operator.count, number(operator.self_cpu_ms), number(operator.self_device_ms)]) {
      row.insertCell().textContent = item;
    }
  }
  host.append(table);
}

function renderSnapshot(host, view, runtime) {
  const { id, operation, sourceEngine } = view.observation;
  const evidenceLabels = {
    SYNTHETIC_NUMERIC: '合成数值',
    PINNED_SOURCE_SYNTHETIC: '固定源码的教学数值',
    ABSTRACT_TIMELINE: '假设时序',
    SOURCE_DERIVED_DETERMINISTIC: '按源码重建的确定性结果',
    ANALYTICAL_ESTIMATE: '解析估算',
  };
  const label = evidenceLabels[view.evidence];
  host.append(el('p', label ? `原引擎复跑一致 · ${label}` : '原引擎复跑一致。', 'evidence-label'));
  if (view.state) {
    const microscope = el('div', undefined, 'sm-surface evidence-state');
    host.append(el('h3', '状态显微镜'), microscope);
    runtime.stateMicroscope.mount(microscope).show(view.state, view.step);
  }
  const details = el('details', undefined, 'evidence-samples');
  const link = el('a', '打开来源实验室');
  link.href = '/' + view.sourceHref;
  details.append(
    el('summary', '查看复跑来源'),
    metrics([['专项域', id], ['操作', operation], ['执行引擎', sourceEngine], ['证据类型', view.evidence]]),
    link,
  );
  host.append(details);
}

export function renderEvidence(host, view, runtime) {
  host.replaceChildren();
  if (view.kind === 'model') renderModel(host, view);
  if (view.kind === 'telemetry') renderTelemetry(host, view);
  if (view.kind === 'snapshot') renderSnapshot(host, view, runtime);
}
