// Preserve the portal and workstation's original URLs, including directory
// indexes and absolute /learn.html graph handoffs, under one APK origin.
import assert from 'node:assert/strict';
import { copyFileSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'astro';
import policy from '../../scripts/sync_runtime_assets.js';

const portal = fileURLToPath(new URL('../', import.meta.url));
const root = resolve(portal, '..');
const full = join(root, 'android/full');
const site = resolve(process.argv[2]);
assert.equal(site, join(full, 'build/generated/site'));
const dist = join(site, 'portal/dist');
const text = file => readFileSync(file, 'utf8');
function copy(source, name) {
  const target = join(site, name);
  mkdirSync(dirname(target), { recursive: true });
  copyFileSync(source, target);
}

const { published } = policy.render().data;
rmSync(site, { recursive: true, force: true });
mkdirSync(site, { recursive: true });
process.chdir(portal);
await build({ outDir: dist, logLevel: 'warn' });

for (const file of published) copy(join(root, file), file);
const mobile = ['tools.html', 'platform.js', 'mobile.css', 'source.js', 'parser-worker.js', 'analyze.txt', 'notices.txt'];
for (const file of mobile) copy(join(full, 'mobile', file), 'mobile/' + file);
for (const file of ['pyodide.js', 'pyodide.asm.js', 'pyodide.asm.wasm', 'pyodide-lock.json', 'python_stdlib.zip']) {
  copy(join(full, 'node_modules/pyodide', file), 'mobile/python/' + file);
}
copy(join(root, 'atlas_parser.py'), 'mobile/python/atlas_parser.txt');
copy(join(portal, 'node_modules/katex/LICENSE'), 'mobile/katex.txt');

const tools = text(join(site, 'mobile/tools.html'));
for (const file of published.filter(name => name.endsWith('.html'))) {
  assert(tools.includes('href="/' + file + '"'), 'Missing tool in mobile directory: ' + file);
}
const built = readdirSync(dist, { recursive: true, withFileTypes: true }).filter(item => item.isFile());
for (const item of built) {
  assert(/\.(html|js|css|json|woff2?|ttf|png|svg|webp|jpg)$/.test(item.name), 'Unexpected portal file: ' + item.name);
}
const pages = [
  ...built.filter(item => item.name.endsWith('.html')).map(item => join(item.parentPath, item.name)),
  ...published.filter(name => name.endsWith('.html')).map(name => join(site, name)),
];
for (const file of pages) {
  const source = text(file);
  assert(source.includes('</head>'), file);
  const extras = '<meta name="seethetruth-edition" content="full"><link rel="stylesheet" href="/mobile/mobile.css"><script defer src="/mobile/platform.js"></script>'
    + (file === join(site, 'index.html') ? '<script src="/mobile/source.js"></script>' : '');
  writeFileSync(file, source.replace('</head>', extras + '</head>'));
}
console.log('SeetheTruth offline: ' + pages.length + ' original pages, ' + published.length + ' root assets.');
