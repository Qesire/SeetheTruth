import { readFile, stat, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { basename } from 'node:path';
import { parseArgs } from 'node:util';
import { MAX_EVIDENCE_BYTES, readPaperEvidence } from '../src/lib/paper-evidence.js';

const require = createRequire(import.meta.url);

async function main() {
  const { values } = parseArgs({
    options: { paper: { type: 'string' }, input: { type: 'string' }, output: { type: 'string' } },
  });
  const { paper, input, output } = values;
  if (!paper || !input || !output) throw Error('用法：--paper <论文 ID> --input <原始 JSON> --output <论文记录 JSON>');
  const { papers } = require('./build.cjs').buildCatalog();
  if (!papers.some(entry => entry.id === paper)) throw Error('知识库中没有这篇论文。');
  if ((await stat(input)).size > MAX_EVIDENCE_BYTES) throw Error('文件超过 5 MB。');
  const data = JSON.parse((await readFile(input, 'utf8')).replace(/^\uFEFF/, ''));
  const runtime = { core: require('../../learning_experience_core.js'), snapshots: require('../../observation_snapshots.js') };
  const { packet, view } = readPaperEvidence(runtime, data, paper, basename(input));
  await writeFile(output, JSON.stringify(packet), { encoding: 'utf8', flag: 'wx' });
  console.log(JSON.stringify({ paper, output, evidence: view.evidence }));
}

main().catch(error => {
  console.error(error.code === 'EEXIST' ? '输出文件已存在，请另选路径。' : error.message);
  process.exitCode = 1;
});
