import { createServer } from 'node:http';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import { extname, join, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const RUNTIME = join(ROOT, 'local-portal', '.runtime');
const DIST = join(ROOT, 'portal', 'dist');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.ttf': 'font/ttf',
  '.txt': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.py': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
};

const GROUP_LABEL = {
  questions: '研究问题',
  concepts: '概念',
  papers: '论文',
  mechanisms: '机理',
  experiments: '实验',
  instruments: '仪器',
  tracks: '航道',
  primitives: '原语',
  library: '知识库',
  observatory: '仪器室',
  'research-tree': '研究树',
};

const escapeHtml = (value) =>
  String(value ?? '').replace(/[&<>"']/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);

function titleOf(file) {
  try {
    const match = readFileSync(file, 'utf8').match(/<title[^>]*>([^<]*)<\/title>/i);
    return match ? match[1].replace(/\s*·\s*SeetheTruth.*$/, '').trim() : '';
  } catch {
    return '';
  }
}

function catalogEntries() {
  const entries = new Map();
  const courses = [];
  const file = join(DIST, 'catalog.json');
  if (!existsSync(file)) return { entries, courses };
  let data;
  try {
    data = JSON.parse(readFileSync(file, 'utf8'));
  } catch {
    return { entries, courses };
  }
  for (const list of Object.values(data)) {
    if (!Array.isArray(list)) continue;
    for (const item of list) {
      if (typeof item?.id !== 'string') continue;
      if (!item.id.includes(':')) {
        if (item.href && item.title) courses.push({ title: item.title, group: item.group ?? '', href: item.href, level: item.level ?? '' });
        continue;
      }
      const [type, slug] = item.id.split(':');
      entries.set(`${type}s/${slug}`, { title: item.title ?? '', summary: item.summary ?? '' });
    }
  }
  return { entries, courses };
}

function scanPortal(entries) {
  const groups = [];
  if (!existsSync(DIST)) return groups;
  for (const group of readdirSync(DIST, { withFileTypes: true })) {
    if (!group.isDirectory() || group.name.startsWith('_') || group.name === 'runtime') continue;
    const dir = join(DIST, group.name);
    const items = [];
    const index = join(dir, 'index.html');
    if (existsSync(index)) {
      items.push({ href: `/portal/dist/${group.name}/`, title: titleOf(index) || group.name, summary: '' });
    }
    for (const page of readdirSync(dir, { withFileTypes: true })) {
      if (!page.isDirectory()) continue;
      const file = join(dir, page.name, 'index.html');
      if (!existsSync(file)) continue;
      const known = entries.get(`${group.name}/${page.name}`);
      items.push({
        href: `/portal/dist/${group.name}/${page.name}/`,
        title: known?.title || titleOf(file) || page.name,
        summary: known?.summary || '',
      });
    }
    if (items.length) groups.push({ name: group.name, label: GROUP_LABEL[group.name] ?? group.name, items });
  }
  return groups;
}

function scanWorkbench() {
  return readdirSync(ROOT, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith('.html'))
    .map((entry) => ({ href: `/${entry.name}`, title: titleOf(join(ROOT, entry.name)) || entry.name }))
    .sort((a, b) => a.href.localeCompare(b.href));
}

function repoStatus() {
  const run = (args) => {
    try {
      return execFileSync('git', ['-C', ROOT, ...args], { encoding: 'utf8' }).trim();
    } catch {
      return '';
    }
  };
  return {
    branch: run(['rev-parse', '--abbrev-ref', 'HEAD']),
    head: run(['rev-parse', '--short', 'HEAD']),
    subject: run(['log', '-1', '--pretty=%s']),
    changed: run(['status', '--porcelain']).split('\n').filter(Boolean).length,
  };
}

function syncRecord() {
  const file = join(RUNTIME, 'sync.json');
  if (!existsSync(file)) return null;
  try {
    return JSON.parse(readFileSync(file, 'utf8'));
  } catch {
    return null;
  }
}

function formatTime(value) {
  if (!value) return '未记录';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '未记录' : date.toLocaleString('zh-CN', { hour12: false });
}

function renderEntry(item) {
  const key = `${item.title} ${item.summary}`.toLowerCase();
  return `<li data-entry="${escapeHtml(key)}"><a href="${escapeHtml(item.href)}">${escapeHtml(item.title)}</a>${
    item.summary ? `<p class="muted">${escapeHtml(item.summary)}</p>` : ''
  }</li>`;
}

function renderHome() {
  const { entries, courses } = catalogEntries();
  const groups = scanPortal(entries);
  const workbench = scanWorkbench();
  const repo = repoStatus();
  const sync = syncRecord();
  const distIndex = join(DIST, 'index.html');
  const builtAt = existsSync(distIndex) ? statSync(distIndex).mtime.toISOString() : '';
  const pageCount = groups.reduce((total, group) => total + group.items.length, 0);

  const syncLine = sync
    ? sync.skipped
      ? `${formatTime(sync.syncedAt)} · 本次启动未同步（--no-sync）`
      : `${formatTime(sync.syncedAt)} · ${sync.pulled ? '已合入新提交' : '远端无新提交'}${sync.transport ? ` · ${sync.transport}` : ''}${
          sync.built ? ' · 已重建门户' : ''
        }${sync.error ? ` · 未自动合并：${sync.error}` : ''}`
    : '本次启动未执行同步';

  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SeetheTruth 本地门户</title>
<link rel="stylesheet" href="/seethetruth.css">
<style>
  a.btn { text-decoration: none; }
  main.book-page { max-width: 76rem; margin: clamp(12px, 1.6vw, 22px) auto; }
  .stats .stat { min-width: 0; }
  .stats .stat b { font-size: 17px; line-height: 1.35; overflow-wrap: anywhere; }
  .entry-list { list-style: none; margin: 0; padding: 0; display: grid; gap: .55rem; }
  .entry-list li { border-bottom: 1px dashed var(--rule); padding-bottom: .45rem; }
  .entry-list a { font-weight: 600; }
  .entry-list p { margin: .15rem 0 0; }
  .group + .group { margin-top: 1.4rem; }
  .filter { margin: 1.2rem 0; display: flex; gap: .6rem; align-items: center; flex-wrap: wrap; }
  .filter input { min-width: min(100%, 22rem); }
  .entry-list li[hidden], .group[hidden], .panel[hidden] { display: none; }
  @media (max-width: 720px) { .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
</head>
<body>
<header>
  <div class="brand">SEETHE<b>TRUTH</b><small>本地门户 · 读取仓库当前内容</small></div>
  <nav class="actions">
    <a class="btn small" href="/portal/dist/research-tree/">研究树</a>
    <a class="btn small" href="/portal/dist/">门户首页</a>
    <a class="btn small" href="/portal/dist/library/">知识库</a>
    <a class="btn small" href="/portal/dist/observatory/">仪器室</a>
    <a class="btn small" href="/index.html">工作台总览</a>
  </nav>
</header>
<main class="book-page">
  <p class="eyebrow">LOCAL PORTAL</p>
  <h1>门户与工作台的统一入口</h1>
  <p class="muted">页面直接来自仓库目录：<code>portal/dist</code> 的门户页面与仓库根目录的工作台页面。启动时会先同步远端，再按需重建门户。</p>

  <section class="stats">
    <div class="stat"><span>仓库分支</span><b>${escapeHtml(repo.branch || '未知')}</b><small>${escapeHtml(repo.head)} · ${repo.changed} 处未提交改动</small></div>
    <div class="stat"><span>门户页面</span><b>${pageCount}</b><small>构建于 ${escapeHtml(formatTime(builtAt))}</small></div>
    <div class="stat"><span>工作台页面</span><b>${workbench.length}</b><small>仓库根目录</small></div>
    <div class="stat"><span>最近提交</span><b>${escapeHtml(repo.head || '—')}</b><small>${escapeHtml(repo.subject)}</small></div>
  </section>
  <p class="muted">同步记录：${escapeHtml(syncLine)}</p>

  <div class="filter">
    <label for="filter">筛选页面</label>
    <input id="filter" type="search" placeholder="输入标题或摘要中的词">
  </div>
  <p class="muted" id="empty" hidden>没有匹配的页面。</p>

  <section class="panel">
    <div class="panel-title"><strong>门户内容</strong><span class="badge">${pageCount} 页</span></div>
    ${groups
      .map(
        (group) => `<div class="group">
      <h2>${escapeHtml(group.label)} <span class="badge">${group.items.length}</span></h2>
      <ul class="entry-list">${group.items.map(renderEntry).join('')}</ul>
    </div>`,
      )
      .join('') || '<p class="muted">portal/dist 尚未构建。重启本程序会自动重建。</p>'}
  </section>

  <section class="panel" style="margin-top:1.4rem">
    <div class="panel-title"><strong>工作台</strong><span class="badge">${workbench.length} 页</span></div>
    <ul class="entry-list">${workbench.map(renderEntry).join('')}</ul>
  </section>

  ${
    courses.length
      ? `<section class="panel" style="margin-top:1.4rem">
    <div class="panel-title"><strong>课程入口</strong><span class="badge">${courses.length}</span></div>
    <ul class="entry-list">${courses
      .map((course) => renderEntry({ href: `/${course.href.replace(/^\//, '')}`, title: course.title, summary: [course.group, course.level].filter(Boolean).join(' · ') }))
      .join('')}</ul>
  </section>`
      : ''
  }
</main>
<script>
  const box = document.getElementById('filter');
  const panels = [...document.querySelectorAll('main .panel')];
  document.querySelectorAll('.badge').forEach((badge) => { badge.dataset.total = badge.textContent; });
  box.addEventListener('input', () => {
    const query = box.value.trim().toLowerCase();
    document.querySelectorAll('[data-entry]').forEach((item) => {
      item.hidden = Boolean(query) && !item.dataset.entry.includes(query);
    });
    const setCount = (badge, visible) => {
      if (badge) badge.textContent = query ? String(visible) : badge.dataset.total;
    };
    document.querySelectorAll('.group').forEach((group) => {
      const visible = group.querySelectorAll('li:not([hidden])').length;
      group.hidden = visible === 0;
      setCount(group.querySelector('h2 .badge'), visible);
    });
    panels.forEach((panel) => {
      const visible = panel.querySelectorAll('li:not([hidden])').length;
      panel.hidden = Boolean(query) && visible === 0;
      setCount(panel.querySelector('.panel-title .badge'), visible);
    });
    document.getElementById('empty').hidden = !query || panels.some((panel) => !panel.hidden);
  });
</script>
</body>
</html>`;
}

async function resolveStatic(urlPath) {
  let relative;
  try {
    relative = decodeURIComponent(urlPath.split('?')[0]);
  } catch {
    return null;
  }
  if (relative.endsWith('/')) relative += 'index.html';
  const file = resolve(ROOT, `.${relative}`);
  if (file !== ROOT && !file.startsWith(ROOT + sep)) return null;
  try {
    const info = await stat(file);
    return info.isDirectory() ? { redirect: `${urlPath.replace(/\/?$/, '/')}` } : { file };
  } catch {
    return null;
  }
}

function createApp() {
  return createServer(async (request, response) => {
    const url = new URL(request.url, 'http://127.0.0.1');
    if (url.pathname === '/favicon.ico') {
      response.writeHead(204);
      response.end();
      return;
    }
    if (url.pathname === '/') {
      const body = renderHome();
      response.writeHead(200, { 'Content-Type': MIME['.html'], 'Cache-Control': 'no-cache' });
      response.end(body);
      return;
    }
    const target = await resolveStatic(url.pathname);
    if (!target) {
      response.writeHead(404, { 'Content-Type': MIME['.html'], 'Cache-Control': 'no-cache' });
      response.end('<!doctype html><meta charset="utf-8"><title>404</title><p>未找到该路径。</p>');
      return;
    }
    if (target.redirect) {
      response.writeHead(302, { Location: target.redirect });
      response.end();
      return;
    }
    try {
      const body = await readFile(target.file);
      response.writeHead(200, {
        'Content-Type': MIME[extname(target.file).toLowerCase()] ?? 'application/octet-stream',
        'Cache-Control': 'no-cache',
      });
      response.end(body);
    } catch {
      response.writeHead(500, { 'Content-Type': MIME['.txt'] });
      response.end('读取失败');
    }
  });
}

export function startServer({ port = 4173, host = '127.0.0.1' } = {}) {
  return new Promise((resolvePromise, reject) => {
    let attempt = 0;
    const tryListen = () => {
      const server = createApp();
      server.once('error', (error) => {
        if (error.code === 'EADDRINUSE' && attempt < 20) {
          attempt += 1;
          tryListen();
          return;
        }
        reject(error);
      });
      server.listen(port + attempt, host, () => resolvePromise({ server, port: port + attempt }));
    };
    tryListen();
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { port } = await startServer({ port: Number(process.env.PORT || 4173) });
  console.log(`本地门户：http://127.0.0.1:${port}/`);
}
