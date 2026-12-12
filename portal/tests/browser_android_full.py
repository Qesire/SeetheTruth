"""Verify the full APK's own files, navigation, graph handoff and offline Python worker."""
import base64
import io
import json
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from playwright.sync_api import expect, sync_playwright

from browser_paper_evidence import native_fixtures
from browser_reader import ROOT

APK = ROOT / "android/full/build/outputs/apk/debug/full-debug.apk"
BASE = "https://appassets.androidplatform.net"
HOME = BASE + "/portal/dist/"
MIME = {
    ".html": "text/html", ".js": "application/javascript", ".css": "text/css",
    ".json": "application/json", ".txt": "text/plain", ".wasm": "application/wasm",
    ".zip": "application/zip", ".ttf": "font/ttf", ".woff": "font/woff",
    ".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png",
    ".webp": "image/webp", ".jpg": "image/jpeg",
}


def resource(url):
    assert url.startswith(BASE + "/"), url
    path = unquote(urlsplit(url).path)
    if path == "/":
        path = "/portal/dist/"
    return "assets" + path + ("index.html" if path.endswith("/") else "")


def validate(apk):
    config = json.loads((ROOT / "static_asset_policy.json").read_text())
    published = (ROOT / "android/teaching-assets.txt").read_text().splitlines() + config["webOnly"]
    names = [s for s in apk.namelist() if s.startswith("assets/")]
    assert len(names) == len(set(names)) and apk.testzip() is None
    assert sorted(n[7:] for n in names if n.count("/") == 1) == sorted(published)
    assert apk.read("assets/mobile/python/atlas_parser.txt") == (ROOT / "atlas_parser.py").read_bytes()
    assert all(Path(n).suffix in MIME for n in names)
    assert all(n.startswith(("assets/mobile/", "assets/portal/dist/")) or n.count("/") == 1 for n in names)
    portal = sorted(n for n in names if n.startswith("assets/portal/dist/") and n.endswith(".html"))
    pages = sorted(n for n in names if n.endswith(".html"))
    print(f"{len(names)} assets, {len(portal)} portal, {len(pages)-len(portal)-1} tools, 1 directory")
    return set(pages)


def mobile(browser, apk, width, errors):
    context = browser.new_context(viewport={"width": width, "height": 800},
                                  is_mobile=width < 700, has_touch=True)
    context.set_default_timeout(9000)
    def serve(route):
        request = route.request
        if request.method != "GET" or not request.url.startswith(BASE + "/") or resource(request.url) not in apk.namelist():
            errors.append("Unpackaged request " + request.url[:180])
            route.abort()
            return
        name = resource(request.url)
        mime = MIME[Path(name).suffix]
        if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
            mime += "; charset=utf-8"
        route.fulfill(content_type=mime, body=apk.read(name), headers={"X-Content-Type-Options": "nosniff"})
    context.route("**/*", serve)
    # Intercept the final message in place of Android's native document picker.
    context.add_init_script("""window.SeetheTruthFiles = {
      postMessage: data => { window.saved = JSON.parse(data) }
    }""")
    page = context.new_page()
    page.on("pageerror", lambda error: errors.append((page.url, str(error)[:220])))
    return page


def cross_lesson(page):
    cross = page.locator("wan-cross")
    expect(cross.locator("[data-final]")).to_have_text("-0.00094373")
    expect(cross.locator("[data-stage]")).to_have_count(8)
    expect(cross.locator("[data-cell]")).to_have_count(32)
    expect(cross.locator("[data-before-norm]")).to_have_text("0.03344063")
    expect(cross.locator("[data-after-norm]")).to_have_text("0.03348094")
    expect(cross.locator("[data-threshold]")).to_have_text("+0.00515178")
    expect(cross.locator("[data-old-y]")).to_have_text("-0.00023976")
    cross.locator('[data-cell="0,2"]').tap()
    expect(cross.locator('[data-field="token"]')).to_have_value("2")
    expect(cross.locator("[data-margin]")).to_have_text("-0.00215065")
    for mode, value in (("before", "33.43%"), ("after", "33.36%"), ("delta", "-0.07")):
        cross.locator(f'[data-map="{mode}"]').tap()
        expect(cross.locator('[data-cell="0,2"]')).to_have_text(value)
    cross.locator('[data-row="2"]').tap()
    cross.locator('[data-field="mode"]').select_option("row")
    expect(cross.locator("[data-final]")).to_have_text("+2.00000000")
    cross.locator("[data-reset]").tap()
    cross.locator('[data-case="text"]').tap()
    expect(cross.locator("[data-old-kv]")).to_have_text("+0.02018252")
    expect(cross.locator('[data-field="j"]')).to_be_disabled()
    cross.locator("[data-reset]").tap()
    expect(cross.locator("[data-folded]")).to_have_text("-0.2980667")
    expect(cross.locator("[data-memory]")).to_have_text("50.78 MiB")
    cross.locator("[data-multiple]").press("End")
    expect(cross.locator("[data-m-count]")).to_have_text("32")
    cross.locator("[data-length]").press("End")
    expect(cross.locator("[data-memory]")).to_have_text("400.00 MiB")
    cross.locator("[data-inspect] summary").tap()
    expect(cross.locator("[data-node-id] option")).to_have_count(89)
    expect(cross.locator("[data-tensor-delta]")).to_have_text("-0.00094")
    cross.locator("[data-node-id]").select_option("cross_probabilities")
    cross.locator('[data-index="2"]').tap()
    expect(cross.locator("[data-tensor-delta]")).to_have_text("-0.00072")
    cross.locator("[data-node-id]").select_option("loss")
    expect(cross.locator("[data-index]")).to_have_count(1)
    cross.locator("[data-reset]").tap()
    expect(cross.locator("[data-memory]")).to_have_text("50.78 MiB")
    expect(cross.locator("[data-tensor-delta]")).to_have_text("-0.00094")
    assert cross.locator(".katex-display").evaluate_all(
        "eqs => eqs.length > 0 && eqs.every(e => e.scrollWidth <= e.clientWidth + 1)")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    print("Wan cross-attention heatmap, interventions, padding and tensor viewer passed")


def exercise(page):
    page.goto(HOME)
    expect(page.get_by_role("heading", name="机理导航台")).to_be_visible()
    page.goto(BASE + "/mobile/tools.html")
    page.locator("input").fill("Wan")
    expect(page.locator("nav a:visible")).to_have_count(4)
    page.get_by_text("Wan 第五讲 · 文本交叉注意力").tap()
    cross = page.locator("wan-cross")
    cross_lesson(page)
    cross.locator('[data-field="mode"]').select_option('both')
    expect(cross.locator("[data-old-kv]")).to_have_text("+0.02030932")
    cross.locator("[data-edit]").tap()
    page.wait_for_url(BASE + "/learn.html?portal=edit-graph")
    expect(page.locator("#status")).to_contain_text("可编辑图")
    assert page.evaluate("SeetheTruthUnifiedWorkbench.inspect().graph.nodes.length") == 89
    page.locator("#studyMode").select_option("numeric")
    page.locator("#run").tap()
    assert page.evaluate("SeetheTruthUnifiedWorkbench.inspectAccepted().numericOk")
    page.goto(BASE + "/mobile/tools.html")
    page.get_by_text("Wan 第四讲 · 自注意力").tap()
    lab = page.locator("wan-attention")
    expect(lab.locator("[data-stage]")).to_have_count(8)
    expect(lab.locator("[data-phase]")).to_have_count(14)
    expect(lab.locator("[data-residual]")).to_have_text("-0.00118")
    lab.locator("[data-rotation]").select_option("off")
    lab.locator("[data-gate]").select_option("-1")
    expect(lab.locator("[data-residual]")).to_have_text("-0.00077")
    lab.locator("[data-edit]").tap()
    page.wait_for_url(BASE + "/learn.html?portal=edit-graph")
    expect(page.locator("#status")).to_contain_text("可编辑图")
    assert page.evaluate("SeetheTruthUnifiedWorkbench.inspect().graph.nodes.length") == 51
    page.locator("#studyMode").select_option("numeric")
    page.locator("#run").tap()
    assert page.evaluate("SeetheTruthUnifiedWorkbench.inspectAccepted().numericOk")
    page.goto(BASE + "/teaching.html")
    expect(page.locator("#editionLabel")).to_contain_text("离线完整版")
    page.locator('header a[href*="learn.html"]').tap()
    expect(page.locator("#exportPython")).to_be_visible()
    for backend in ("numpy", "torch"):
        page.locator("#pythonBackend").select_option(backend)
        page.evaluate("window.saved = null")
        page.locator("#exportPython").tap()
        page.wait_for_function("window.saved?.name.endsWith('.py')")
        code = base64.b64decode(page.evaluate("saved.bytes"))
        compile(code, "export.py", "exec")
        assert backend in code.decode()
    page.locator("#save").tap()
    page.wait_for_function("window.saved?.name.endsWith('.json')")
    content = base64.b64decode(page.evaluate("saved.bytes"))
    assert json.loads(content)["nodes"]
    page.locator("#load").set_input_files({"name": "project.json", "buffer": content,
                                            "mimeType": "application/json"})
    expect(page.locator("#status")).to_contain_text("已导入学习工程")
    print("graph handoff, numeric run, NumPy/PyTorch code exports and JSON round trip passed")

    page.goto(HOME + "observatory/")
    page.locator("#local-records").get_by_role("link", name="PagedAttention", exact=True).tap()
    fixture = json.dumps(native_fixtures()["state"]).encode()
    upload = page.get_by_label("选择 JSON 文件")
    expect(upload).to_be_enabled()
    upload.set_input_files(
        {"name": "state.json", "buffer": fixture, "mimeType": "application/json"})
    expect(page.locator("[data-reading]")).to_contain_text("原引擎复跑一致")
    page.reload()
    expect(page.locator("[data-list] li")).to_have_count(1)
    expect(page.locator("[data-reading]")).to_contain_text("原引擎复跑一致")
    page.get_by_role("button", name="导出论文记录").tap()
    page.wait_for_function("window.saved?.name.endsWith('.json')")
    assert json.loads(base64.b64decode(page.evaluate("saved.bytes")))
    print("paper evidence import, replay, persistence and export passed")


def analyze(page):
    page.goto(BASE + "/index.html")
    src = b"raise Exception('this module must never execute')\ndef forward(x, y):\n    return x @ y\n"
    zipdata = io.BytesIO()
    with ZipFile(zipdata, "w", ZIP_DEFLATED) as bundle:
        bundle.writestr("repo/model.py", src)
        bundle.writestr("repo/README.md", "ignored")
    for name, data in [("model.py", src), ("repo.zip", zipdata.getvalue())]:
        page.locator("#analyzeOpen").tap()
        page.locator("#sourceLocation").set_input_files(
            {"name": name, "mimeType": "application/octet-stream", "buffer": data})
        page.locator("#sourceEntry").fill("forward")
        page.locator("#analyzeApply").tap()
        page.wait_for_function("!document.querySelector('#analyzeApply').disabled", timeout=95000)
        assert not page.locator("#sourceModal").is_visible(), page.locator("#analysisError").text_content()
        page.evaluate("window.saved = null")
        page.locator("#exportGraph").tap()
        page.wait_for_function("window.saved?.name === 'model-atlas-source-graph.json'")
        graph = json.loads(base64.b64decode(page.evaluate("saved.bytes")))
        assert graph["meta"]["analysis"] == "static-python-ast"
        assert graph["meta"]["entry_file"] == "model.py" and graph["nodes"]
        print("local AST", name, len(graph["nodes"]), "nodes")


    unsafe = io.BytesIO()
    with ZipFile(unsafe, "w") as archive:
        archive.writestr("../outside.py", src)
    page.locator("#analyzeOpen").tap()
    page.locator("#sourceLocation").set_input_files(
        {"name": "invalid.zip", "mimeType": "application/zip", "buffer": unsafe.getvalue()})
    page.locator("#analyzeApply").tap()
    expect(page.locator("#analysisError")).to_contain_text("ZIP 路径无效", timeout=95000)
    print("rejected parent paths in ZIP")


def crawl(page, pages):
    seen, queue = set(), [BASE + "/mobile/tools.html", HOME]
    wide = []
    while queue:
        url = queue.pop()
        if resource(url) in seen:
            continue
        seen.add(resource(url))
        page.goto(url)
        assert page.locator("body").inner_text().strip(), url
        expect(page.locator(".katex-error")).to_have_count(0)
        if page.evaluate("document.documentElement.scrollWidth > innerWidth + 1"):
            wide.append(urlsplit(url).path)
        for href in page.locator("a[href]").evaluate_all("links => links.map(a => a.href)"):
            if not href.startswith(BASE + "/"):
                continue
            target = resource(href)
            if target in pages:
                queue.append(href.split("#")[0])
            else:
                assert target.endswith((".txt", ".json")), (url, href)
                assert page.evaluate("url => fetch(url).then(r => r.ok)", href), href
    print("visited", len(seen), "pages, overflow", wide)
    assert seen == pages, pages - seen
    assert not wide, wide


if __name__ == "__main__":
    errors = []
    with ZipFile(os.getenv("FULL_APK", APK)) as apk, sync_playwright() as pw:
        pages = validate(apk)
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM"), args=["--no-proxy-server"])
        try:
            page = mobile(browser, apk, 390, errors)
            analyze(page)
            exercise(page)
            crawl(page, pages)
            page.context.close()
            small = mobile(browser, apk, 320, errors)
            small.goto(HOME + "questions/wan-cross-attention/")
            cross_lesson(small)
            crawl(small, pages)
        finally:
            if errors:
                print("errors", errors[:8])
            browser.close()
        assert not errors, errors[:5]
