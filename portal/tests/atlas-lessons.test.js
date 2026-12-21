import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import { lectureCommit } from '../src/lib/atlas-lectures.js';
import { indexLessons, passages } from '../src/lib/atlas-lessons.js';
import { relatedReadings, readingPath } from '../src/lib/atlas-reading-view.js';
import { executionTree, paths } from '../src/lib/atlas-execution.js';
import { buildResearchAtlas } from '../src/lib/research-atlas.js';

const source = JSON.parse(readFileSync(new URL('../knowledge/research-tree.json', import.meta.url)));
const books = indexLessons(source);
const records = source.trees.flatMap(t => t.stages.flatMap(s => s.nodes)).concat(source.band.shared);
const models = ['wan', 'h3'];

test('each pinned lecture has distinct, ordered marginal notes and source ranges', () => {
  assert.deepEqual(Object.keys(books).sort(), Object.keys(passages).sort());
  const headings = new Set();
  for (const { id, href, pages } of Object.values(books)) {
    assert.equal(href, 'https://github.com/Qesire/FFNDS/blob/' + lectureCommit + '/research/learning_tree/' + id + '.md');
    assert.ok(pages.length >= 3, id);
    let previous = 0;
    for (const { lines, ops, heading, body } of pages) {
      const [a,b] = lines.split('-').map(Number);
      assert.ok(a > previous && b >= a, id + ' ' + lines);
      previous = b;
      assert.ok(heading && !headings.has(heading), heading);
      headings.add(heading);
      assert.ok(ops.length && new Set(ops).size === ops.length);
      assert.ok(body.length >= 35 && body.length <= 150, heading);
    }
  }
  assert.equal(Object.keys(books).length, 40);
  assert.ok(headings.size >= 170);
});

test('anchors fit the reviewed Markdown blobs', { skip: !process.env.FFNDS_TREE }, () => {
  for (const { id, source: { path, blob } } of records) {
    const data = readFileSync(resolve(process.env.FFNDS_TREE, '..', '..', path));
    assert.equal(createHash('sha1').update('blob ' + data.length + '\0').update(data).digest('hex'), blob, id);
    const text = data.toString().trimEnd().split(/\r?\n/);
    for (const { lines } of books[id].pages) {
      const [a,b] = lines.split('-').map(Number);
      assert.ok(b <= text.length && text.slice(a - 1, b).some(l => l.trim() && !l.startsWith('#')), id + ' ' + lines);
    }
  }
});

test('root topics, comparisons and stage relationships lead to all forty books', () => {
  const { nodes } = buildResearchAtlas(source);
  const seen = new Set();
  for (const node of nodes) {
    const result = relatedReadings(books, { ids: node.sources.map(s => s.lecture), model: node.model });
    assert.ok(result.length, node.id);
    result.forEach(({ book }) => seen.add(book.id));
  }
  assert.equal(seen.size, 40);
});

for (const model of models) {
  test(model + ' reading targets resolve and follow their operation through repeated layers', () => {
    const spec = paths[model];
    for (const [step, layer] of [[0,0],[1,2],[spec.calls - 1,spec.layers - 1]]) {
      const { records } = executionTree(model, step, layer);
      for (const book of Object.values(books)) {
        if (book.model !== model && book.model !== 'shared') continue;
        for (const { ops } of book.pages) for (const id of ops) {
          const point = records.get(id);
          if (!point && (id === 'before' && !layer ||
            id === 'after' && layer === spec.layers - 1 ||
            id === 'later' && step === spec.calls - 1)) {
            // The first target must always be reachable from the root.
            if (!step && !layer) assert.notEqual(id, ops[0]);
            continue;
          }
          assert.ok(point, book.id + '/' + id);
          const choices = relatedReadings(books, { model, point });
          assert.ok(choices.some(item => item.book.id === book.id), id + ' should offer ' + book.id);
        }
      }
      for (const point of records.values()) {
        const [first] = relatedReadings(books, { model, point });
        assert.ok(first, point.id);
        assert.ok([model,'shared'].includes(first.book.model));
        const ops = first.book.pages[first.page].ops;
        assert.ok(readingPath(point).some(id => ops.includes(id)), point.id + ' matched ' + first.book.id);
      }
    }
  });
}
