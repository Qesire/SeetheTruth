"""Exercise a built reader, its selected evidence engine and the native link."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread
import unittest

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[2]


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


class Reader(unittest.TestCase):
    def test_reader_and_native_lab(self):
        handler = partial(QuietHandler, directory=ROOT)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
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
        page = browser.new_page(
            viewport={"width": width, "height": 900}, is_mobile=width < 600, has_touch=width < 600
        )
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            response = page.goto(base + "/portal/dist/")
            self.assertTrue(response.ok)
            page.get_by_role("link", name="读 FlashAttention", exact=True).click()
            expect(page.get_by_role("heading", name="FlashAttention", exact=True)).to_be_visible()
            expect(page.locator(".katex-display")).to_have_count(2)
            expect(page.locator(".katex-error")).to_have_count(0)
            self.assertTrue(page.locator(".katex-display").evaluate_all(
                "(formulas) => formulas.every(node => node.scrollWidth <= node.clientWidth)"
            ))
            self.assertLessEqual(
                page.evaluate("document.documentElement.scrollWidth"), width
            )

            trigger = page.get_by_role("button", name="Log-Sum-Exp", exact=True)
            trigger.focus()
            page.keyboard.press("Enter")
            drawer = page.get_by_role("dialog", name="Log-Sum-Exp")
            expect(drawer).to_be_visible()
            self.assertIn("/concepts/log-sum-exp/", drawer.get_by_role("link").get_attribute("href"))
            if width == 1440:
                page.keyboard.press("Escape")
            else:
                drawer.get_by_role("button", name="关闭").tap()
            expect(drawer).not_to_be_visible()
            expect(trigger).to_be_focused()

            lab = page.locator("online-attention-lab").first
            run = lab.get_by_role("button", name="运行", exact=True)
            select = lab.get_by_role("combobox", name="Key 块长")
            status = lab.get_by_role("status")
            rows = lab.locator("tbody tr")
            run.click()
            expect(status).to_contain_text("3 块")
            expect(rows).to_have_count(3)
            output = rows.last.locator("td").last.inner_text()
            select.select_option("6")
            expect(rows).to_have_count(0)
            run.click()
            expect(status).to_contain_text("1 块")
            expect(rows.last.locator("td").last).to_have_text(output)

            select.select_option("2")
            lab.get_by_role("checkbox", name="放大分数").check()
            run.click()
            first, second = json.loads(rows.last.locator("td").last.inner_text())
            self.assertLess(abs(first), 1e-290)
            self.assertEqual(second, 5)
            self.assertTrue(lab.locator(".table-scroll").evaluate(
                "node => node.scrollWidth <= node.clientWidth"
            ))
            lab.get_by_role("button", name="复跑").click()
            expect(status).to_contain_text("复跑一致")

            with page.expect_popup() as popup:
                lab.get_by_role("link", name="在新标签页打开原生实验").click()
            native = popup.value
            expect(native.locator("#title")).to_contain_text("FlashAttention-2")
            expect(native.locator("#numeric")).to_contain_text('"runningMax"')
            native.close()
            expect(status).to_contain_text("复跑一致")

            if width == 1440:
                self.check_three_instances(lab, page)

            screenshot_dir = os.environ.get("SEETHTRUTH_PORTAL_SCREENSHOTS")
            if screenshot_dir:
                directory = Path(screenshot_dir)
                directory.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=directory / f"flash-attention-{width}.png", full_page=True)

            lab.get_by_role("button", name="重置").click()
            expect(rows).to_have_count(0)
            expect(lab.get_by_role("button", name="复跑")).to_be_disabled()
            expect(select).to_have_value("2")
            self.assertEqual(errors, [])
        finally:
            page.close()

    def check_three_instances(self, lab, page):
        page.evaluate("""() => {
          const original = document.querySelector('online-attention-lab');
          const parent = document.createElement('div');
          parent.id = 'instance-test';
          parent.append(original.cloneNode(true), original.cloneNode(true));
          original.after(parent);
        }""")
        copies = page.locator("#instance-test online-attention-lab")
        for index, chunk in enumerate(("1", "6")):
            instance = copies.nth(index)
            instance.get_by_role("button", name="重置").click()
            instance.get_by_role("combobox").select_option(chunk)
            instance.get_by_role("button", name="运行", exact=True).click()
        expect(copies.nth(0).locator("tbody tr")).to_have_count(6)
        expect(copies.nth(1).locator("tbody tr")).to_have_count(1)
        expect(lab.get_by_role("status")).to_contain_text("复跑一致")
        copies.nth(0).get_by_role("button", name="复跑").click()
        expect(copies.nth(0).get_by_role("status")).to_contain_text("复跑一致")
        copies.nth(1).get_by_role("button", name="重置").click()
        expect(copies.nth(1).locator("tbody tr")).to_have_count(0)
        expect(copies.nth(0).locator("tbody tr")).to_have_count(6)
        page.locator("#instance-test").evaluate("element => element.remove()")


if __name__ == "__main__":
    unittest.main(verbosity=2)
