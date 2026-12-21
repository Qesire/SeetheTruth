// Run after npm run build --prefix portal. The same graph, reader and core
// are used from file://. Only following an explicit source link uses HTTP.
const fs = require('node:fs');
const path = require('node:path');
const { buildSync } = require('esbuild');

const root = path.resolve(__dirname, '..');
const dist = path.join(root, 'dist');
const read = file => fs.readFileSync(path.join(dist, file), 'utf8');
const encode = file => fs.readFileSync(path.join(dist, file)).toString('base64');
const target = process.argv[2] ? path.resolve(process.argv[2]) : path.join(dist, 'SeetheTruth-Atlas.html');

function styles(html) {
  const links = [...html.matchAll(/<link rel="stylesheet" href="\/portal\/dist\/([^"]+)"/g)];
  if (!links.length) throw Error('Missing compiled atlas styles');
  const css = links.map(m => read(m[1])).join('\n');
  // Astro can inline smaller fonts while keeping their fallback formats external.
  const embedded = css.replace(/src:url\(([^)]+)\) format\("woff2"\)[^}]*/g, (_, file) => {
    if (file.startsWith('data:')) return `src:url(${file}) format("woff2")`;
    if (!file.startsWith('/portal/dist/')) throw Error('Unexpected font URL ' + file);
    return `src:url(data:font/woff2;base64,${encode(file.slice('/portal/dist/'.length))}) format("woff2")`;
  });
  if (embedded.includes('url(/portal/') || !embedded.includes('data:font/woff2'))
    throw Error('Unexpected font layout in the built KaTeX stylesheet');
  const license = fs.readFileSync(path.join(root, 'node_modules/katex/LICENSE'), 'utf8');
  return `/* KaTeX\n${license} */\n${embedded}`;
}

function atlas(html) {
  const start = html.indexOf('<div class="desk');
  const end = html.indexOf('<details class="rt-reading-index"');
  if (start < 0 || end <= start) throw Error('Missing research tree in dist');
  // The online entry precedes the graph so it can download in parallel.
  // This file uses its own inline entry and must never load the online one.
  const body = html.slice(start, end).replace(/<script type="module" src="\/portal\/dist\/_astro\/[^"]+"><\/script>/g, '');
  if (/<script[^>]+\bsrc=/.test(body)) throw Error('Unexpected online script in the offline atlas');
  const json = /(<script type="application\/json" data-rt-data>)(.*?)<\/script>/s;
  const data = JSON.parse(body.match(json)[2]);
  const source = new Map(data.nodes.filter(n => n.href && n.sourceHref).map(n => [n.href,n.sourceHref]));
  for (const n of data.nodes) {
    const sources = n.sources || [];
    if (n.href?.startsWith('/')) n.href = n.sourceHref || sources.find(s => s.href?.startsWith('https://'))?.href || '';
    for (const link of n.links || []) if (link.href.startsWith('/'))
      link.href = sources.find(s => s.label === link.label)?.href || source.get(link.href) || n.sourceHref || '';
  }
  return body.replace(json, (_, tag) => tag + JSON.stringify(data).replaceAll('<', '\\u003c') + '</script>');
}

function article(item) {
  const page = read('questions/' + item.slug + '/index.html');
  const from = page.indexOf('<section data-math-article="' + item.id + '"');
  const end = page.indexOf('</section>', from);
  const section = page.slice(from, end + '</section>'.length);
  if (from < 0 || end < 0 || /<section\b/.test(section.slice(1)) || /<(?:script|iframe|object|embed|form)\b/i.test(section))
    throw Error('Check the generated article structure for ' + item.slug);
  return `<template data-math-essay="${item.id}">${section}</template>`;
}

function books() {
  const {trees,band}=JSON.parse(fs.readFileSync(path.join(root,'knowledge/research-tree.json'),'utf8'));
  return trees.flatMap(t=>t.stages.flatMap(s=>s.nodes)).concat(band.shared);
}

function volume(id) {
  const json=read('runtime/atlas-books/'+id+'.json');
  const data=JSON.parse(json);
  if(data.id!==id || !data.html || !data.steps.length) throw Error('Missing full text for '+id);
  // Only consume the selected JSON. The remaining books never become DOM nodes.
  return '<script type="application/json" id="atlas-volume-'+id+'">'+json.replace(/<\\?\/script/gi,'<\\/script')+'</script>';
}

async function main() {
  const { essays } = await import('../src/lib/atlas-math.js');
  const html = read('research-tree/index.html');
  const css = styles(html);
  const bundle = buildSync({
    stdin: { resolveDir: root, contents: "import { initResearchTree } from './src/lib/research-tree-zoom.js'; initResearchTree();" },
    bundle: true, format: 'esm', platform: 'browser', minify: true, write: false,
  }).outputFiles[0].text;
  const script = `const blob = (str,type) => URL.createObjectURL(new Blob([Uint8Array.from(atob(str),c=>c.charCodeAt(0))],{type}));
    document.querySelector('[data-rt]').dataset.runtime = blob('${encode('runtime/micro-graph.js')}','text/javascript');
    document.querySelector('[data-rt]').dataset.workbench = blob('${encode('runtime/atlas-workbench.js')}','text/javascript');
    document.querySelector('[data-rt]').dataset.readings = blob('${encode('runtime/atlas-readings.js')}','text/javascript');
    document.querySelector('[download="knowledge.gexf"]').href = blob('${encode('knowledge.gexf')}','application/xml');
    ${bundle}`;
  const page = html.slice(0, html.indexOf('<link')) +
    '<style>' + css + '</style></head><body class="atlas-page">' + atlas(html) +
    `<p style="font:13px/1.6 system-ui;color:#566462">离线版含 ${books().length} 份完整讲义与分析、${essays.length} 篇结构推导和合成实验。点原文链接可联网核对讲义与源码。</p></main></div>` +
    essays.map(article).join('\n') +
    [...books().map(b=>b.id),...essays.map(e=>e.slug)].map(volume).join('\n') +
    '<script type="module">' + script.replace(/<\/script/gi, '<\\/script') + '</script></body></html>';
  if (path.extname(target).toLowerCase() !== '.html') throw Error('Expected an .html output file');
  fs.writeFileSync(target, page);
  console.log(`${target} · ${essays.length} articles · ${Buffer.byteLength(page)} bytes`);
}
main().catch(error => { console.error(error); process.exitCode = 1; });
