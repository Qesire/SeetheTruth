// Only the reviewed Wan pages are reachable in the offline build. Generate
// them from the same Astro sources and graph engine as the desktop portal.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build as buildPortal } from 'astro';
import { build as bundle } from 'esbuild';

const portal = fileURLToPath(new URL('../', import.meta.url));
const root = resolve(portal, '..');
const output = resolve(process.argv[2]);
const dist = join(output, 'dist');
const assetPath = url => join(dist, url.slice('/portal/dist/'.length));
const text = file => readFileSync(file, 'utf8');
const policy = JSON.parse(text(join(root, 'static_asset_policy.json')));
const assets = new Map();
process.chdir(portal); // The runtime endpoints resolve shared modules from the parent.
await buildPortal({ outDir: dist, logLevel: 'warn' });

const home = 'teaching.html?edition=teaching';
const flow = 'wan-information-flow.html';
const attention = 'wan-self-attention.html';
const feature = `<section class="wan-start" aria-label="Wan 视频生成">
  <small>WAN 2.2　/　第四讲 · 自注意力</small>
  <h2>改一个位置，<span>为什么整行权重都变了？</span></h2>
  <p>给位置 2 的一个通道加上 2，沿着自注意力的计算，看位置 0 最后收到了什么。</p>
  <div><a href="${attention}">进入第四讲　→</a><a href="${flow}">回顾四步去噪</a></div>
</section>`;
const style = `<style>
.wan-start {padding:0 0 22px;margin:0 0 24px;border-bottom:1px dashed var(--rule)}
.wan-start small {font:700 13px var(--font-ui);letter-spacing:.08em;color:var(--pen-red)}
.wan-menu summary {cursor:pointer;font:600 14px/44px var(--font-ui);color:var(--pen-blue)}
.wan-menu[open] {width:100%}
.wan-menu nav {gap:6px 16px}
.wan-menu a {line-height:36px}
.wan-start h2 {text-wrap:balance;font:700 clamp(22px,5vw,30px)/1.4 var(--font-book);margin:10px 0}
.wan-start h2 span {display:inline-block}
.wan-start p {font:15px/1.7 var(--font-ui);color:var(--ink-2);margin:0 0 14px}
.wan-start div {display:flex;align-items:center;gap:4px 18px;flex-wrap:wrap}
.wan-start a {font:600 14px/1.5 var(--font-ui);padding:12px 0;color:var(--pen-blue)}
.wan-start a:first-child {padding:12px 16px;color:white;background:var(--pen-blue);border-radius:6px;text-decoration:none}
</style>`;
const teaching = text(join(root, 'teaching.html'))
  .replace('<nav>', '<details class="wan-menu"><summary>教学工具</summary><nav>')
  .replace('</nav>', '</nav></details>')
  .replace('</head>', style + '</head>').replace('<main>', '<main>' + feature);
assert(teaching.includes(feature) && teaching.includes(style) && teaching.includes('<details class="wan-menu">'));
assets.set('teaching.html', teaching);

const styles = new Set();
const runtime = '/portal/dist/runtime/micro-graph.js';
assets.set('wan-runtime.js', text(assetPath(runtime)));
for (const page of [flow, attention]) {
  const slug = page.slice(0, -5);
  let html = text(join(dist, 'questions', slug, 'index.html'));
  // Inline the module entry points along with any Astro shared chunks. Keep
  // dynamic imports of the common engine relative to the asset origin.
  for (const [tag, src] of html.matchAll(/<script type="module" src="(\/portal\/dist\/_astro\/[\w.-]+\.js)"><\/script>/g)) {
    const result = await bundle({
      entryPoints: [assetPath(src)], format: 'esm', bundle: true, minify: true, write: false,
    });
    const code = result.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
    html = html.replace(tag, () => `<script type="module">${code}</script>`);
  }
  const nav = `<header class="masthead"><a class="brand" href="${home}">SeetheTruth</a>
    <nav aria-label="Wan 课堂"><a href="${home}">教学中心</a>
    ${page === flow ? `<a href="${attention}">第四讲</a>` : `<a href="${flow}">四步去噪</a>`}</nav></header>`;
  html = html
    .replace(/<link rel="stylesheet" href="(\/portal\/dist\/_astro\/[\w.-]+\.css)">/g, (_, src) => {
      styles.add(src);
      return '';
    })
    .replace('<title>', '<link rel="stylesheet" href="wan-lessons.css"><title>')
    .replace(/<header class="masthead">[\s\S]*?<\/header>/, nav)
    .replace(/<a class="kicker"[^>]*>研究问题<\/a>/, `<a class="kicker" href="${home}">Wan 视频生成</a>`)
    .replace(/<section class="related"[^>]*>[\s\S]*?<\/section>/,
      `<p><a href="${home}">返回教学中心</a></p>`)
    .replaceAll('href="/learn.html"', 'href="learn.html?edition=teaching"')
    .replaceAll(`data-runtime="${runtime}"`, 'data-runtime="./wan-runtime.js" data-workbench="./"');
  for (const file of [flow, attention]) {
    html = html.replaceAll(`href="/portal/dist/questions/${file.slice(0, -5)}/"`, `href="${file}"`);
  }
  assert(html.includes('data-runtime="./wan-runtime.js"') && html.includes(nav), slug);
  assert(!/(?:href|src|data-runtime)="\//.test(html), 'Unresolved asset in ' + page);
  assets.set(page, html);
}

// Package a single set of KaTeX fonts. Android WebView supports WOFF2.
const css = [...styles].map(src => text(assetPath(src))).join('\n')
  .replace(/format\("woff2"\),url\([^)]+\.woff\)[^}]*/g, 'format("woff2")')
  .replace(/src:url\((\/portal\/dist\/_astro\/KaTeX_[\w.-]+\.woff2)\) format\("woff2"\)[^}]*/g,
    (_, file) => `src:url(data:font/woff2;base64,${readFileSync(assetPath(file)).toString('base64')}) format("woff2")`);
assert(css.includes('data:font/woff2') && !/url\((?!["']?data:|%23)/.test(css), 'Unresolved CSS asset');
assets.set('wan-lessons.css', '/* KaTeX\n' + text('node_modules/katex/LICENSE') + '*/\n' + css);
assert.deepEqual([...assets.keys()].sort(), ['teaching.html', ...policy.androidWanAssets].sort());
mkdirSync(output, { recursive: true });
for (const [name, content] of assets) writeFileSync(join(output, name), content);
