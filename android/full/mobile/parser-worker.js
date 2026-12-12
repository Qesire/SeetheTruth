// One worker and virtual filesystem per request. The only Python modules
// executed here are packaged with the app, never the user's model files.
self.onmessage = async ({data: {files, entry}}) => {
  try {
    if (files.length > 800 || files.reduce((sum, f) => sum + f.size, 0) > 32 * 1024 * 1024)
      throw Error('源码文件过多或超过 32 MiB。');
    const indexURL = new URL('/mobile/python/', location.href).href;
    importScripts(indexURL + 'pyodide.js');
    const py = await loadPyodide({indexURL});
    const read = async path => {
      const response = await fetch(path);
      if (!response.ok) throw Error('离线解析文件缺失。');
      return response.text();
    };
    py.FS.writeFile('atlas_parser.py', await read(indexURL + 'atlas_parser.txt'));
    py.FS.mkdir('/input');
    for (const file of files) {
      if (!/^[^/\\]+\.(py|zip)$/i.test(file.name)) throw Error('仅支持 .py 文件或 ZIP。');
      const path = '/input/' + file.name;
      if (py.FS.analyzePath(path).exists) throw Error('源文件重名，请改用 ZIP。');
      py.FS.writeFile(path, new Uint8Array(await file.arrayBuffer()));
    }
    py.globals.set('entry', entry);
    const result = py.runPython(await read('/mobile/analyze.txt'));
    postMessage({graph: JSON.parse(result)});
  } catch (error) {
    postMessage({error: String(error.message || error).trim().split('\n').pop()});
  }
};
