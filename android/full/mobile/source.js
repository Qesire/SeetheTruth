// Use the desktop AST parser on user-selected sources without a local server.
window.SeetheTruthSourcePicker = loadStaticGraph => {
  const modal = document.querySelector('#sourceModal');
  document.querySelector('#analyzeOpen').textContent = '解析本地源码';
  const input = modal.querySelector('#sourceLocation');
  const status = modal.querySelector('#analysisError');
  const button = modal.querySelector('#analyzeApply');
  modal.querySelector('p').textContent = '选择本机 Python 文件，或从代码仓库下载的 ZIP。解析器只读取源码，不执行模型。';
  modal.querySelector('label[for=sourceLocation]').textContent = '选择源码文件';
  input.type = 'file';
  input.multiple = true;
  input.accept = '.py,.zip,application/zip,text/x-python';
  modal.querySelector('.micro-example').textContent = '多文件项目建议选 ZIP，以保留包目录。每个 Python 文件最多 2 MB，共计最多 800 个文件、32 MiB。';
  let worker;
  let timer;
  const finish = () => {
    clearTimeout(timer);
    worker?.terminate();
    worker = null;
    button.disabled = false;
    button.textContent = '开始静态解析 →';
  };
  modal.addEventListener('click', e => {
    if (e.target === modal || e.target.closest('#analyzeClose')) finish();
  });
  button.onclick = () => {
    const files = [...input.files];
    if (!files.length) return void (status.textContent = '请先选择 Python 源码或 ZIP。');
    button.disabled = true;
    button.textContent = '解析中…';
    status.textContent = '正在本机读取 Python 语法树…';
    try {
      worker = new Worker('/mobile/parser-worker.js');
      worker.onmessage = ({data}) => {
        finish();
        try {
          if (data.error) throw Error(data.error);
          loadStaticGraph(data.graph);
          modal.classList.remove('open');
        } catch (e) { status.textContent = e.message; }
      };
      worker.onerror = () => {
        finish();
        status.textContent = '离线解析器启动失败，请检查 Android System WebView 版本。';
      };
      timer = setTimeout(() => {
        finish();
        status.textContent = '解析耗时过长，请缩小源文件范围后重试。';
      }, 90000);
      worker.postMessage({files, entry: modal.querySelector('#sourceEntry').value.trim()});
    } catch (e) {
      finish();
      status.textContent = e.message;
    }
  };
};
