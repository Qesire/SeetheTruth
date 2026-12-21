// This view ships with the annotated passages, outside the first graph paint.
// Repeated encoder/decoder blocks inherit the closest mapped parent. A
// precise operation match wins over a broad chapter or range association.
export function readingPath(point) {
  const lineage = [point.id, ...point.parents.slice().reverse()];
  // The earlier call bookmarks represent completed video updates. They
  // are never represented by a future-call range at the final step.
  if (point.id === 'prior' || /^step\d+$/.test(point.id)) lineage.push('nextV');
  return lineage;
}

export function relatedReadings(books, { ids, model, point }) {
  if (!point) {
    const list = [...new Set(ids)].map(id => books[id]).filter(Boolean);
    if (model === 'shared') list.sort((a,b) => (b.model === model) - (a.model === model));
    return list.map(book => ({ book, page: 0 }));
  }
  const lineage = readingPath(point);
  const direct = point.lecture;
  const [start, end] = direct.lines.split('-').map(Number);
  const result = [];
  for (const book of Object.values(books)) {
    if (book.model !== 'shared' && book.model !== model) continue;
    const primary = book.id === direct.id;
    let best = -Infinity, page;
    book.pages.forEach(({ ops, lines }, index) => {
      const depth = lineage.findIndex(op => ops.includes(op));
      const [a,b] = lines.split('-').map(Number);
      const overlap = primary && a <= end && b >= start;
      if (depth === -1 && !overlap) return;
      // A parent's other chapters are useful only when this leaf has
      // no finer mapping. Never attach unrelated papers by stage alone.
      const weight = (depth < 0 ? 0 : 1000 - 100 * depth) +
        (primary ? 40 : 0) + (overlap ? 20 : 0) + (ops[0] === point.id ? 5 : 0);
      if (weight > best) { best = weight; page = index; }
    });
    if (page !== undefined) result.push({ book, page, best, primary });
  }
  const hasDirect = result.some(item => item.best >= 1000);
  return result.filter(item => !hasDirect || item.primary || item.best >= 1000)
    .sort((a,b) => b.best - a.best);
}

export function renderReading(host, books, options) {
  const choices = relatedReadings(books, options);
  if (!choices.length) { host.hidden = true; host.replaceChildren(); return; }
  const { bookmark, point, model, jump, label } = options;
  let choice = choices.find(item => item.book.id === bookmark?.id) || choices[0];
  if (choice.book.id === bookmark?.id && choice.book.pages[bookmark.page]) choice.page = bookmark.page;
  host.hidden = false;
  host.innerHTML = `<div class="ar-top">
    <span>随图讲义</span>
    <button type="button" data-read-prev aria-label="上一段">←</button>
    <span class="ar-index" data-read-count></span>
    <button type="button" data-read-next aria-label="下一段">→</button>
  </div>
  <select data-read-book aria-label="切换关联讲义"></select><div data-read-name></div>
  <div aria-live="polite" aria-atomic="true">
    <h3 data-read-heading></h3><p data-read-body></p><div data-read-formula></div>
  </div>
  <div class="ar-full" data-read-full-links></div>
  <div class="ar-foot">
    <a data-read-source target="_blank" rel="noopener noreferrer"></a>
    <div data-read-links></div>
  </div>`;
  const get = name => host.querySelector('[data-read-' + name + ']');
  const select = get('book');
  for (const { book } of choices) select.add(new Option(book.title, book.id));
  select.value = choice.book.id;
  select.hidden = choices.length === 1;
  get('name').hidden = !select.hidden;
  function paint() {
    const { book, page } = choice;
    const part = book.pages[page];
    host.dataset.reading = book.id;
    host.dataset.tone = book.model;
    host.dataset.page = page;
    get('name').textContent = select.title = book.title;
    get('heading').textContent = part.heading;
    get('body').textContent = part.body;
    get('formula').innerHTML = part.formula || '';
    get('formula').hidden = !part.formula;
    get('count').textContent = (page + 1) + ' / ' + book.pages.length;
    get('prev').disabled = page === 0;
    get('next').disabled = page + 1 === book.pages.length;
    get('source').textContent = '原文 ' + part.lines.replace('-', '–') + ' 行 ↗';
    get('source').href = book.href + '#L' + part.lines.replace('-', '-L');
    const target = book.model === 'shared' ? model : book.model;
    const full = get('full-links');
    full.replaceChildren();
    for (const side of target === 'shared' ? ['wan','h3'] : [target]) {
      const btn = document.createElement('button');
      btn.type='button';
      btn.dataset.readFull=side;
      btn.textContent=(target==='shared' ? (side==='wan'?'Wan · ':'H3 · '):'') + '读完整讲义';
      btn.title='在侧栏连续阅读，跟随段落展开图谱';
      btn.onclick=()=>options.open?.(side,part.ops[0],{id:book.id,page,range:part.lines},btn);
      full.append(btn);
    }
    const op = part.ops.find(id => id !== point?.id && (!label || label(id)));
    const links = get('links');
    links.replaceChildren();
    if (op) for (const side of target === 'shared' ? ['wan', 'h3'] : [target]) {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.readOp = op;
      button.dataset.readModel = side;
      const name = side === 'wan' ? 'Wan' : 'H3';
      button.textContent = label ? '定位 · ' + label(op) : (target === 'shared' ? name + ' ↗' : '在 ' + name + ' 图中看');
      button.title = button.textContent;
      button.onclick = () => jump(side, op, { id: book.id, page }, button);
      links.append(button);
    }
    options.remember({ id: book.id, page });
  }
  select.onchange = () => { choice = choices[select.selectedIndex]; paint(); };
  get('prev').onclick = () => { choice.page--; paint(); };
  get('next').onclick = () => { choice.page++; paint(); };
  paint();
}
