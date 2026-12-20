// WebView has no native download handler for detached blob: anchors. Capture
// them before the originating page revokes the URL. Android always asks where
// to save the file, and the bridge never receives a filesystem path.
(() => {
  // Give the canvas room on phones without removing the desktop tool links.
  const actions = document.querySelector('.tradeoffs-fab ~ .header .head-actions');
  if (actions && matchMedia('(max-width: 700px)').matches) {
    const tools = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = '展开关联工具';
    tools.className = 'studio-links';
    actions.before(tools);
    tools.append(summary, actions);
    tools.addEventListener('toggle', () => {
      summary.textContent = tools.open ? '收起关联工具' : '展开关联工具';
    });
    const stage = document.querySelector('.app > .stage');
    document.addEventListener('click', event => {
      if (event.target.closest('.mission, [data-add]')) stage?.scrollIntoView({block: 'start'});
    });
  }
  const click = HTMLAnchorElement.prototype.click;
  const canSave = a => a && a.hasAttribute('download') && /^(blob:|data:)$/.test(a.protocol);
  async function save(anchor) {
    try {
      if (!window.SeetheTruthFiles) throw Error('请更新 Android System WebView 后重试。');
      const name = anchor.download;
      const blob = await (await fetch(anchor.href)).blob();
      if (blob.size > 32 * 1024 * 1024) throw Error('单个文件不能超过 32 MiB。');
      const reader = new FileReader();
      reader.onload = () => window.SeetheTruthFiles.postMessage(JSON.stringify({
        name, bytes: reader.result.slice(reader.result.indexOf(',') + 1),
      }));
      reader.onerror = () => alert('读取导出内容失败。');
      reader.readAsDataURL(blob);
    } catch (error) {
      alert('无法导出文件。' + error.message);
    }
  }
  HTMLAnchorElement.prototype.click = function() {
    if (canSave(this)) return void save(this);
    click.call(this);
  };
  document.addEventListener('click', event => {
    const link = event.target.closest('a[download]');
    if (canSave(link)) {
      event.preventDefault();
      save(link);
    }
  }, true);
})();
