"""Run the signed APK's actual assets in Chromium under the WebView asset origin."""
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
APK = ROOT / "android/app/build/outputs/apk/debug/app-debug.apk"
BASE = "https://appassets.androidplatform.net/assets/"


def check_page(browser, apk, width):
    errors = []
    page = browser.new_page(viewport={"width": width, "height": 844},
                            is_mobile=True, has_touch=True)
    page.set_default_timeout(6000)
    page.on("pageerror", lambda error: errors.append(str(error)))

    def respond(route):
        url = route.request.url
        path = urlsplit(url).path.lstrip("/")
        if not url.startswith(BASE) or path not in apk.namelist():
            errors.append("Not in APK: " + url)
            route.abort()
            return
        mime = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}
        route.fulfill(content_type=mime[Path(path).suffix] + "; charset=utf-8", body=apk.read(path))

    page.route("**/*", respond)
    page.add_init_script("""addEventListener("load", () => {
      const s = document.createElement("script");
      s.src = "/assets/android_teaching_mode.js";
      document.head.append(s);
    }, {once:true})""")
    try:
        page.goto(BASE + "teaching.html?edition=teaching")
        expect(page.locator("html")).to_have_attribute("data-stt-teaching", "1")
        entry = page.locator('.wan-start a[href="wan-self-attention.html"]')
        expect(entry).to_be_in_viewport()
        entry.tap()
        lab = page.locator("wan-attention")
        expect(lab.locator("[data-residual]")).to_have_text("-0.00118")
        expect(lab.locator("[data-stage]")).to_have_count(8)
        expect(lab.locator("[data-phase]")).to_have_count(14)
        expect(lab.locator('[data-key="2"] [data-new]')).to_have_text("14.36%")
        lab.locator("[data-query]").select_option("2")
        lab.locator("[data-mode]").select_option("row")
        expect(lab.locator("[data-count]")).to_contain_text("0 个分数、0 个权重")
        expect(lab.locator("[data-residual]")).to_have_text("+2.00000")
        lab.locator("[data-reset]").tap()
        lab.locator("[data-inspect] summary").tap()
        expect(lab.locator("[data-node-id] option")).to_have_count(51)
        expect(lab.locator("[data-tensor-delta]")).to_have_text("-0.00118")
        page.locator("article details").evaluate_all("(items) => items.forEach(item => item.open = true)")
        expect(page.locator(".katex-error")).to_have_count(0)
        assert page.evaluate("async () => { await document.fonts.ready; return [...document.fonts]"
                             ".some(f => f.family.includes('KaTeX') && f.status==='loaded') }")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        lab.locator("[data-rotation]").select_option("off")
        expect(lab.locator("[data-residual]")).to_have_text("+0.00077")
        lab.locator("[data-gate]").select_option("-1")
        expect(lab.locator("[data-residual]")).to_have_text("-0.00077")
        lab.locator("[data-edit]").tap()
        page.wait_for_url(BASE + "learn.html?portal=edit-graph")
        expect(page.locator("#status")).to_contain_text("可编辑图")
        graph = page.evaluate("SeetheTruthUnifiedWorkbench.inspect().graph")
        nodes = {node["id"]: node["kind"] for node in graph["nodes"]}
        assert len(nodes) == 51 and nodes["q_rope"] == "nd_scale" and nodes["e2"] == "nd_parameter"
        page.locator("#studyMode").select_option("numeric")
        page.locator("#run").tap()
        assert page.evaluate("SeetheTruthUnifiedWorkbench.inspectAccepted().numericOk")

        page.goto(BASE + "teaching.html?edition=teaching")
        page.locator('.wan-start a[href="wan-information-flow.html"]').tap()
        trace = page.locator("wan-trace")
        trace.locator('[data-step="2"]').tap()
        expect(trace.locator("[data-reads]")).to_contain_text("L 专家参数")
        expect(page.locator("wan-budget [data-saved]")).to_have_text("62.82%")
        experiment = page.locator("concept-experiment")
        experiment.get_by_role("button", name="运行微实验").tap()
        expect(experiment.locator("[data-metrics]")).to_contain_text("-1.414212 → -0.8164963")
        experiment.locator("[data-edit]").tap()
        page.wait_for_url(BASE + "learn.html?portal=edit-graph")
        expect(page.locator("#status")).to_contain_text("可编辑图")
        assert not errors, errors
        print(f"{width}px: offline links, fonts, interactive trace and both workbench transfers passed")
    finally:
        if errors:
            print(errors[:5])
        page.close()


if __name__ == "__main__":
    with ZipFile(os.getenv("WAN_APK", APK)) as apk, sync_playwright() as playwright:
        policy = json.loads((ROOT / "static_asset_policy.json").read_text())
        base = (ROOT / "android/teaching-assets.txt").read_text().splitlines()
        expected = ["assets/" + name for name in base + policy["androidWanAssets"]]
        assert sorted(p for p in apk.namelist() if p.startswith("assets/")) == sorted(expected)
        browser = playwright.chromium.launch(executable_path=os.getenv("CHROMIUM"),
                                             args=["--no-proxy-server"])
        for size in (390, 320):
            check_page(browser, apk, size)
        browser.close()
