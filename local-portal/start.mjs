import { execFileSync, spawn } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { connect } from 'node:net';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startServer } from './serve.mjs';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const PORTAL = join(ROOT, 'portal');
const DIST_INDEX = join(PORTAL, 'dist', 'index.html');
const RUNTIME = join(ROOT, 'local-portal', '.runtime');
const PROXY_CONFIG = join(process.env.APPDATA ?? '', 'ssw-proxy-client', 'runtime', 'sing-box.json');

const flags = new Set(process.argv.slice(2));
const skipSync = flags.has('--no-sync');
const skipBuild = flags.has('--no-build');
const skipWindow = flags.has('--no-window');

function git(args, { timeout = 20000, proxy = '' } = {}) {
  const transport = proxy ? ['-c', `http.proxy=${proxy}`, '-c', `https.proxy=${proxy}`, '-c', 'http.sslbackend=openssl'] : [];
  try {
    return {
      ok: true,
      out: execFileSync('git', ['-C', ROOT, ...transport, ...args], {
        encoding: 'utf8',
        timeout,
        killSignal: 'SIGKILL',
        stdio: ['ignore', 'pipe', 'pipe'],
        env: { ...process.env, GIT_TERMINAL_PROMPT: '0' },
      }).trim(),
    };
  } catch (error) {
    const message = String(error.stderr || error.message).trim();
    return { ok: false, out: error.killed || error.code === 'ETIMEDOUT' ? '网络无响应（超时）' : message };
  }
}

function probePort(port, host, timeout = 800) {
  return new Promise((done) => {
    const socket = connect({ host, port });
    const finish = (reachable) => {
      socket.destroy();
      done(reachable);
    };
    socket.setTimeout(timeout);
    socket.once('connect', () => finish(true));
    socket.once('timeout', () => finish(false));
    socket.once('error', () => finish(false));
  });
}

async function detectProxy() {
  let config;
  try {
    config = JSON.parse(readFileSync(PROXY_CONFIG, 'utf8'));
  } catch {
    return '';
  }
  for (const inbound of config.inbounds ?? []) {
    const host = inbound.listen || '127.0.0.1';
    if (inbound.listen_port && (await probePort(inbound.listen_port, host))) {
      return `http://${host}:${inbound.listen_port}`;
    }
  }
  return '';
}

function newestMtime(dir) {
  let newest = 0;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === 'node_modules') continue;
    const path = join(dir, entry.name);
    if (entry.isDirectory()) newest = Math.max(newest, newestMtime(path));
    else newest = Math.max(newest, statSync(path).mtimeMs);
  }
  return newest;
}

async function syncWithRemote() {
  if (skipSync) return { pulled: false, error: null, skipped: true, ref: '', transport: '' };
  const before = git(['rev-parse', 'HEAD']).out;
  console.log('[同步] 正在获取远端提交 …');
  let transport = '直连';
  let fetched = git(['fetch', '--quiet', 'origin'], { timeout: 6000 });
  if (!fetched.ok) {
    const proxy = await detectProxy();
    if (!proxy) return { pulled: false, error: fetched.out.split('\n').pop(), skipped: false, ref: '', transport: '' };
    console.log(`[同步] 直连不通，改用代理 ${proxy} …`);
    transport = `代理 ${proxy}`;
    fetched = git(['fetch', '--quiet', 'origin'], { timeout: 30000, proxy });
  }
  if (!fetched.ok) return { pulled: false, error: fetched.out.split('\n').pop(), skipped: false, ref: '', transport };
  const branch = git(['rev-parse', '--abbrev-ref', 'HEAD']).out;
  const sameName = git(['rev-parse', '--verify', '--quiet', `origin/${branch}`]);
  const ref = sameName.ok ? `origin/${branch}` : '@{u}';
  const merged = git(['merge', '--ff-only', ref]);
  if (!merged.ok) return { pulled: false, error: merged.out.split('\n').pop(), skipped: false, ref, transport };
  return { pulled: git(['rev-parse', 'HEAD']).out !== before, error: null, skipped: false, ref, transport };
}

function runNode(args, timeout = 60000) {
  try {
    return {
      ok: true,
      out: execFileSync(process.execPath, args, { cwd: PORTAL, encoding: 'utf8', timeout, stdio: ['ignore', 'pipe', 'pipe'] }).trim(),
    };
  } catch (error) {
    return { ok: false, out: String(error.stderr || error.message).trim() };
  }
}

function refreshResearchTree() {
  const script = join(PORTAL, 'scripts', 'build-research-tree.cjs');
  if (!existsSync(script)) return { ran: false, updated: false, note: '' };
  if (runNode([script, '--check']).ok) return { ran: true, updated: false, note: '' };
  const written = runNode([script, '--write']);
  if (!written.ok) return { ran: true, updated: false, note: `派生数据未刷新：${written.out.split('\n').pop()}` };
  return { ran: true, updated: true, note: written.out.split('\n').pop() };
}

function needsBuild(changed) {
  if (skipBuild) return false;
  if (!existsSync(DIST_INDEX) || changed) return true;
  const sources = [join(PORTAL, 'src'), join(PORTAL, 'astro.config.mjs'), join(PORTAL, 'knowledge', 'research-tree.json')].filter(existsSync);
  const newest = sources.reduce((latest, path) => {
    const time = statSync(path).isDirectory() ? newestMtime(path) : statSync(path).mtimeMs;
    return Math.max(latest, time);
  }, 0);
  return newest > statSync(DIST_INDEX).mtimeMs;
}

function buildPortal() {
  console.log('[门户] 正在重建 portal/dist …');
  execFileSync('npm', ['run', 'build'], { cwd: PORTAL, shell: true, stdio: 'inherit' });
}

function findBrowser() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  ].filter(Boolean);
  return candidates.find((path) => existsSync(path));
}

mkdirSync(RUNTIME, { recursive: true });

const sync = await syncWithRemote();
if (sync.skipped) console.log('[同步] 已按 --no-sync 跳过');
else if (sync.error) console.log(`[同步] 未自动合并：${sync.error}`);
else console.log(`[同步] ${sync.pulled ? '已合入远端新提交' : `远端无新提交（对照 ${sync.ref}）`} · ${sync.transport}`);

const researchTree = refreshResearchTree();
if (researchTree.note) console.log(`[研究树] ${researchTree.note}`);

const built = needsBuild(sync.pulled || researchTree.updated);
if (built) {
  try {
    buildPortal();
  } catch (error) {
    console.log(`[门户] 重建失败：${String(error.message).split('\n').pop()}`);
  }
}

const head = git(['rev-parse', 'HEAD']).out;
const branch = git(['rev-parse', '--abbrev-ref', 'HEAD']).out;
writeFileSync(
  join(RUNTIME, 'sync.json'),
  JSON.stringify(
    {
      syncedAt: new Date().toISOString(),
      branch,
      head,
      pulled: sync.pulled,
      built,
      skipped: sync.skipped,
      error: sync.error,
      transport: sync.transport,
      researchTree: { ran: researchTree.ran, updated: researchTree.updated },
    },
    null,
    2,
  ),
);

const { server, port } = await startServer({ port: Number(process.env.PORT || 4173) });
const url = `http://127.0.0.1:${port}/`;
const launchUrl = flags.has('--home') ? url : `${url}portal/dist/research-tree/`;
console.log(`[门户] 本地地址 ${url}`);
if (!flags.has('--home')) console.log('[门户] 窗口默认打开研究树；加 --home 打开统一入口。');

const browser = skipWindow ? null : findBrowser();
if (skipWindow) {
  console.log('[窗口] 已按 --no-window 跳过，用浏览器打开上面的地址即可。');
} else if (!browser) {
  console.log('[窗口] 未找到 Chrome 或 Edge，请用浏览器打开上面的地址。');
} else {
  const child = spawn(
    browser,
    [
      `--app=${launchUrl}`,
      `--user-data-dir=${join(RUNTIME, 'browser-profile')}`,
      '--window-size=1440,900',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-features=Translate,MediaRouter',
    ],
    { stdio: 'ignore' },
  );
  child.on('exit', () => {
    server.close();
    process.exit(0);
  });
}

process.on('SIGINT', () => {
  server.close();
  process.exit(0);
});
