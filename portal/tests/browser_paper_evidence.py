"""Exercise the private paper record store and the native microscope in Chromium."""

from functools import partial
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import runpy
from subprocess import check_output
from threading import Thread
import unittest

from playwright.sync_api import expect, sync_playwright

from browser_reader import QuietHandler, ROOT


def native_fixtures():
    source = """
const core = require('./learning_experience_core.js');
const snapshots = require('./observation_snapshots.js');
const telemetry = require('./telemetry_evidence.js');
const record = core.executeLab('deepinfer_kv', 'replay', {
  config: { numBlocks: 7, blockSize: 4 },
  operations: [{ op: 'arrive', id: 'A', tokenLen: 8 }, { op: 'allocate', id: 'A' }],
});
const state = snapshots.at(core, snapshots.create(core, record, 'KV replay'), 'kv:2');
console.log(JSON.stringify({ state, profiler: telemetry.example() }));
"""
    return json.loads(check_output(["node", "-e", source], cwd=ROOT, encoding="utf8"))


class PaperEvidence(unittest.TestCase):
    def test_paper_records(self):
        self.fixtures = native_fixtures()
        capture = os.environ.get("SEETHTRUTH_PAPER_TEST_MODEL_CAPTURE")
        self.model = json.loads(Path(capture).read_bytes()) if capture else runpy.run_path(
            str(ROOT / "tests" / "browser_real_model_lab.py")
        )["synthetic_test_only"]()
        profile_dir = os.environ.get("SEETHTRUTH_PAPER_TEST_GPU_PROFILES")
        if profile_dir:
            folder = Path(profile_dir)
            self.gpu_profiles = [json.loads(path.read_bytes()) for path in sorted(folder.glob("sdpa-*-profile.json"))]
            self.assertEqual(len(self.gpu_profiles), 2)
        else:
            gpu_fixture = json.loads(json.dumps(self.fixtures["profiler"]))
            gpu_fixture["operators"][1]["self_device_ms"] = 1.0
            self.gpu_profiles = [gpu_fixture]
        handler = partial(QuietHandler, directory=ROOT)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}/portal/dist/"
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(args=["--no-proxy-server"])
                    try:
                        for width in (1440, 390, 320):
                            with self.subTest(width=width):
                                self.check_width(browser, base, width)
                    finally:
                        browser.close()
            finally:
                server.shutdown()
                thread.join()

    def check_width(self, browser, base, width):
        page = browser.new_page(viewport={"width": width, "height": 900}, is_mobile=width < 600)
        errors, non_get = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: non_get.append(request.method) if request.method != "GET" else None)
        try:
            page.goto(base + "observatory/")
            page.locator("#local-records").get_by_role("link", name="PagedAttention", exact=True).click()
            expect(page.get_by_role("heading", name="PagedAttention 的本地记录")).to_be_visible()
            expect(page.locator("[data-empty]")).to_be_visible()

            self.put(page, "invalid.json", {"schema": "other"})
            expect(page.get_by_role("status")).to_contain_text("导入失败")
            expect(page.locator("[data-list] li")).to_have_count(0)

            self.put(page, "state.json", self.fixtures["state"])
            expect(page.get_by_role("status")).to_contain_text("记录已关联")
            expect(page.locator("[data-reading]")).to_contain_text("原引擎复跑一致")
            scope = page.locator(".evidence-state")
            current = scope.locator(".sm-step").nth(2)
            expect(current).to_have_attribute("aria-current", "step")
            self.assertTrue(current.evaluate("""node => {
              const item = node.getBoundingClientRect(), rail = node.parentElement.getBoundingClientRect();
              return item.left >= rail.left - 1 && item.right <= rail.right + 1;
            }"""))
            expect(scope.get_by_text("变化前", exact=True)).to_be_visible()
            expect(scope.get_by_text("变化后", exact=True)).to_be_visible()
            step = scope.locator(".sm-step").nth(1)
            step.press("Enter")
            expect(scope.locator(".sm-step[aria-current=step]")).to_be_focused()

            self.put(page, "model.json", self.model)
            reading = page.locator("[data-reading]")
            expect(reading).to_contain_text(self.model["provenance"]["modulePath"])
            expect(reading).to_contain_text(self.model["provenance"]["modelId"])
            expect(reading).to_contain_text("来源由采集文件声明")
            expect(page.get_by_role("heading", name="状态显微镜")).not_to_be_visible()
            expect(page.locator("[data-list] li")).to_have_count(2)

            with page.expect_download() as download:
                page.get_by_role("button", name="导出论文记录").click()
            exported = json.loads(Path(download.value.path()).read_bytes())
            self.assertEqual(exported["paperId"], "paper:paged-attention")
            self.assertEqual(exported["record"], self.model)
            self.put(page, "duplicate.json", exported)
            expect(page.get_by_role("button", name="model", exact=True)).to_have_count(1)

            page.reload()
            expect(page.get_by_role("button", name="model", exact=True)).to_be_visible()
            expect(reading).to_contain_text(self.model["provenance"]["modelId"])

            self.put(page, "profiler.json", self.fixtures["profiler"])
            expect(reading).to_contain_text("合成遥测")
            expect(reading.get_by_role("table")).to_contain_text("自身 CPU（ms）")
            expect(reading.get_by_role("table")).to_contain_text("aten::mm")
            self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)

            screenshot_dir = os.environ.get("SEETHTRUTH_EVIDENCE_SCREENSHOTS")
            if screenshot_dir:
                dest = Path(screenshot_dir)
                dest.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=dest / f"profiler-{width}.png", full_page=True)
                page.get_by_role("button", name="state", exact=True).click()
                expect(scope).to_be_visible()
                page.screenshot(path=dest / f"state-{width}.png", full_page=True)

            page.get_by_role("button", name="model", exact=True).click()
            page.get_by_role("button", name="移除记录").click()
            dialog = page.get_by_role("dialog", name="移除记录")
            expect(dialog).to_contain_text("「model」")
            dialog.get_by_role("button", name="取消").click()
            expect(page.get_by_role("button", name="model", exact=True)).to_be_visible()
            page.get_by_role("button", name="移除记录").click()
            dialog.get_by_role("button", name="移除", exact=True).click()
            expect(page.get_by_role("button", name="model", exact=True)).not_to_be_visible()

            page.get_by_role("link", name="返回 PagedAttention").click()
            expect(page.get_by_role("heading", name="PagedAttention", exact=True)).to_be_visible()
            expect(page.locator("#paper-records")).to_be_visible()
            page.goto(base + "papers/lora/records/")
            expect(page.locator("[data-empty]")).to_be_visible()
            self.put(page, "wrong-paper.json", exported)
            expect(page.get_by_role("status")).to_contain_text("另一篇论文")
            expect(page.locator("[data-list] li")).to_have_count(0)
            page.goto(base + "papers/flash-attention/records/")
            for index, profiler in enumerate(self.gpu_profiles):
                self.put(page, f"gpu-profile-{index}.json", profiler)
                expect(page.get_by_role("status")).to_contain_text("记录已关联")
                expect(reading.get_by_role("caption")).to_have_text("按算子自身设备时间排序，最多显示前 12 项")
                top = max(profiler["operators"], key=lambda op: op["self_device_ms"] or 0)
                expect(reading.locator("tbody tr").first).to_contain_text(top["name"])
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)
            self.assertEqual(errors, [])
            self.assertEqual(non_get, [])
        finally:
            page.close()

    def put(self, page, name, data):
        upload = page.get_by_label("选择 JSON 文件")
        expect(upload).to_be_enabled()
        upload.set_input_files({
            "name": name, "mimeType": "application/json", "buffer": json.dumps(data).encode("utf8")
        })


if __name__ == "__main__":
    unittest.main(verbosity=2)
