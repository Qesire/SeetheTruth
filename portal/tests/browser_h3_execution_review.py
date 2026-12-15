"""Check the built H3 lesson against its stated teaching examples.

Requires Playwright Chromium and a completed portal build.
H3_REVIEW_HTML optionally exercises the exported single-file lesson too.
H3_REVIEW_SCREENSHOTS optionally records desktop/mobile teaching views.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import os
import shutil
import unittest

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[2]
TOPIC = "/portal/dist/questions/multimodal-diffusion-blocks/"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


class H3ExecutionReview(unittest.TestCase):
    def test_lesson_and_export(self):
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(QuietHandler, directory=ROOT)
        ) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(
                        executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
                        args=["--no-proxy-server"],
                    )
                    try:
                        base = f"http://127.0.0.1:{server.server_port}"
                        for width in (1440, 360):
                            with self.subTest(surface="portal", width=width):
                                self.check_lesson(browser, base + TOPIC, width)
                                self.check_tower(browser, base + "/portal/dist/questions/wan-h3-tower/", width)
                                self.check_spectrum(browser, base + "/portal/dist/questions/wan-h3-research-spectrum/", width)
                                self.check_phase_recovery(browser, base + "/portal/dist/questions/wan-h3-phase-recovery/", width)
                                self.check_receiver_lookahead(browser, base + "/portal/dist/questions/h3-receiver-lookahead/", width)
                        exported = os.getenv("H3_REVIEW_HTML")
                        if exported:
                            url = Path(exported).resolve().as_uri()
                            for width in (1440, 360):
                                with self.subTest(surface="export", width=width):
                                    self.check_lesson(
                                        browser, url + "#h3-mechanism-review", width, True
                                    )
                                    self.check_tower(browser, url + "#wan-h3-tower", width)
                                    self.check_spectrum(browser, url + "#wan-h3-research-spectrum", width)
                                    self.check_phase_recovery(browser, url + "#wan-h3-phase-recovery", width)
                                    self.check_receiver_lookahead(browser, url + "#h3-receiver-lookahead", width)
                            self.check_export_chapters(browser, url)
                        self.check_supporting_pages(browser, base)
                    finally:
                        browser.close()
            finally:
                server.shutdown()
                thread.join()

    def no_overflow(self, page, width):
        self.assertLessEqual(
            page.evaluate("document.documentElement.scrollWidth"), width
        )
        expect(page.locator(".katex-error")).to_have_count(0)

    def screenshot(self, page, lab, width, view, exported):
        directory = os.getenv("H3_REVIEW_SCREENSHOTS")
        if directory:
            folder = Path(directory)
            folder.mkdir(parents=True, exist_ok=True)
            name = f'{"export" if exported else "portal"}-{width}-{view}.png'
            lab.screenshot(path=str(folder / name))

    def check_lesson(self, browser, url, width, exported=False):
        page = browser.new_page(viewport={"width": width, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url)
            lab = page.locator("h3-execution-flow")
            expect(lab).to_be_visible()
            expect(lab.locator("[data-step]")).to_have_count(12)
            expect(lab.locator(".hf-request [data-step]")).to_have_count(3)
            expect(lab.locator(".hf-layer-loop [data-step]")).to_have_count(7)
            lab.locator('[data-step="rope"]').click()
            expect(lab.locator("[data-stage-title]")).to_contain_text("原位置")
            self.assertIn("7e46c94", lab.locator("[data-stage-source]").get_attribute("href"))
            lab.locator('[data-action="next-step"]').focus()
            page.keyboard.press("Enter")
            expect(lab.locator("[data-stage-title]")).to_contain_text("允许边")
            self.no_overflow(page, width)
            self.screenshot(page, lab, width, "flow", exported)

            lab.locator('[data-view="layout"]').click()
            expect(lab.locator("[data-token-id]")).to_have_text("V:1:0:4")
            expect(lab.locator("[data-original-index]")).to_have_text("276")
            expect(lab.locator("[data-new-index]")).to_have_text("288")
            original = lab.locator("[data-original-position]").inner_text()
            self.assertEqual(original, lab.locator("[data-used-position]").inner_text())
            lab.locator('[name="positionPolicy"]').select_option("renumber")
            self.assertNotEqual(original, lab.locator("[data-used-position]").inner_text())
            expect(lab.locator("[data-position-verdict]")).to_contain_text("破坏")
            lab.locator('[name="positionPolicy"]').select_option("carry")
            lab.locator('[name="layout"]').select_option("raster")
            expect(lab.locator("[data-new-index]")).to_have_text("276")
            expect(lab.locator("[data-used-position]")).to_have_text(original)
            boundary = lab.locator("[data-audio-boundary]")
            expect(boundary).to_contain_text("36")
            expect(boundary).to_contain_text("28")
            lab.locator('[name="audioPerChannel"]').select_option("128")
            expect(lab.locator("[data-audio-boundary-note]")).to_contain_text("不同块")
            lab.locator('[name="tileOrigin"]').select_option("global")
            expect(boundary).to_contain_text("56")
            expect(lab.locator("[data-audio-boundary-note]")).to_contain_text("同块")
            lab.locator('[name="audioPerChannel"]').select_option("100")
            lab.locator('[name="tileOrigin"]').select_option("local")
            lab.locator('[name="layout"]').select_option("cube")
            self.no_overflow(page, width)
            self.screenshot(page, lab, width, "layout", exported)

            lab.locator('[data-view="softmax"]').click()
            expect(lab.locator("[data-current-denominator]")).to_have_text("12")
            lab.locator('[name="attentionCase"]').select_option("prune_video")
            expect(lab.locator("[data-current-denominator]")).to_have_text("8")
            expect(lab.locator("[data-dense-audio]")).to_contain_text("33.3")
            expect(lab.locator("[data-current-audio]")).to_have_text("50%")
            lab.locator('[name="attentionCase"]').select_option("drop_source_mass")
            expect(lab.locator("[data-share-caption]")).to_contain_text("权重和为 3")
            lab.locator('[name="attentionCase"]').select_option("pooled_score")
            expect(lab.locator("[data-attention-size]")).to_contain_text("7 个 Key")
            expect(lab.locator("[data-proxy-comparison]")).to_be_visible()
            lab.locator(".hf-axis-details summary").click()
            self.assertAlmostEqual(
                float(lab.locator("[data-axis-difference]").inner_text().replace("−", "-")),
                -0.5,
            )
            self.assertAlmostEqual(
                float(lab.locator("[data-axis-control-difference]").inner_text()), 0
            )
            self.no_overflow(page, width)
            self.screenshot(page, lab, width, "softmax", exported)
            self.assertEqual(errors, [])
        finally:
            page.close()

    def check_spectrum(self, browser, url, width):
        page = browser.new_page(viewport={"width": width, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url)
            lab = page.locator("research-spectrum")
            expect(lab).to_be_visible()
            expect(lab.locator("[data-opportunity]:visible")).to_have_count(24)
            lab.locator('[name="model"]').select_option("H3")
            expect(lab.locator('[data-opportunity="S17"]')).not_to_be_visible()
            lab.locator('[name="kind"]').select_option("exact")
            expect(lab.locator('[data-opportunity="S11"]')).not_to_be_visible()
            lab.locator('[data-view="paths"]').click()
            expect(lab.locator('[data-panel="paths"]')).to_be_visible()
            lab.locator('[data-panel="paths"] [data-related="S09"]').click()
            expect(lab.locator('[data-opportunity="S09"]')).to_have_attribute("open", "")
            expect(lab.locator('[data-view="tree"]')).to_have_attribute("aria-pressed", "true")
            lab.locator('[data-view="lifetime"]').click()
            expect(lab.locator(".rs-life")).to_have_count(12)
            self.no_overflow(page, width)
            self.assertEqual(errors, [])
        finally:
            page.close()

    def check_supporting_pages(self, browser, base):
        page = browser.new_page(viewport={"width": 360, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            for slug in ("geometry", "attention", "hardware", "timeline"):
                self.assertTrue(page.goto(base + TOPIC + slug + "/").ok)
                expect(page.locator("h1")).to_be_visible()
                self.no_overflow(page, 360)
            self.assertEqual(errors, [])
        finally:
            page.close()

    def check_export_chapters(self, browser, url):
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url + "#h3-mechanism-review")
            expect(page.locator("article[data-chapter]")).to_have_count(20)
            for chapter in ("h3-geometry-review", "h3-attention-review", "h3-timeline-review",
                            "wan-h3-tower", "wan-model-tower", "h3-model-tower",
                            "wan-h3-research-spectrum", "wan-h3-literature-audit", "wan-h3-phase-recovery",
                            "h3-receiver-lookahead",
                            "h3-input-loop", "wan-self-attention", "h3-hardware-review"):
                page.locator(f'.book-chapter[href="#{chapter}"]').click()
                expect(page.locator(f"article#{chapter}")).to_be_visible()
                expect(page.locator("article[data-chapter]:visible")).to_have_count(1)
            page.locator("#h3-hardware-review summary").click()
            bit_lab = page.locator("attention-bit-lab")
            bit_lab.get_by_role("button", name="运行这一行").click()
            expect(bit_lab.locator("[data-results]")).to_be_visible()
            self.assertAlmostEqual(float(bit_lab.locator("[data-output]").inner_text()), 2.7283507, places=6)
            self.assertEqual(errors, [])
            unresolved = page.locator('a[href]').evaluate_all(
                """links => links.filter(a => a.getAttribute('href').startsWith('#'))
                .filter(a => !document.getElementById(decodeURIComponent(a.hash.slice(1))))
                .map(a => a.getAttribute('href'))"""
            )
            self.assertEqual(unresolved, [])
        finally:
            page.close()

    def check_phase_recovery(self, browser, url, width):
        page = browser.new_page(viewport={"width": width, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url)
            evidence = page.locator("phase-recovery-evidence:visible")
            expect(evidence).to_have_count(1)
            expect(evidence.locator("[data-query-panel]")).to_have_count(9)
            expect(evidence.locator("[data-query-select]")).to_be_enabled()
            evidence.locator("[data-query-select]").select_option("7")
            panel = evidence.locator('[data-query-panel][data-q="2"]')
            expect(panel).to_be_visible()
            expect(evidence.locator("[data-query-panel]:visible")).to_have_count(1)
            self.assertAlmostEqual(float(panel.locator('[data-method="dense"]').get_attribute("data-o")), 0.9640275800758169, places=12)
            self.assertGreater(float(panel.locator('[data-method="dense"]').get_attribute("data-response")), 0)
            self.assertLess(float(panel.locator('[data-method="taylor2"]').get_attribute("data-response")), 0)
            expect(evidence.locator("[data-cubature-count]")).to_have_attribute("data-cubature-count", "18")
            self.no_overflow(page, width)
            self.assertEqual(errors, [])
        finally:
            page.close()

    def check_receiver_lookahead(self, browser, url, width):
        page = browser.new_page(viewport={"width": width, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url)
            evidence = page.locator("receiver-lookahead-evidence:visible")
            expect(evidence).to_have_count(1)
            expect(evidence.locator("[data-refinement-panel]")).to_have_count(8)
            select = evidence.locator("[data-refinement-select]")
            expect(select).to_be_enabled()
            select.select_option("5")
            panel = evidence.locator('[data-refinement-panel][data-set-id="six_alternating"]')
            expect(panel).to_be_visible()
            expect(evidence.locator("[data-refinement-panel]:visible")).to_have_count(1)
            self.assertAlmostEqual(float(panel.get_attribute("data-block-error")), 0.3412274179933181, places=12)
            expect(panel.locator('[data-group="audio_L"]')).to_have_count(1)
            expect(panel.locator('[data-group="audio_R"]')).to_have_count(1)
            select.select_option("7")
            all_rows = evidence.locator('[data-refinement-panel][data-set-id="all"]')
            expect(all_rows).to_be_visible()
            self.assertLess(float(all_rows.get_attribute("data-block-error")), 1e-12)
            self.no_overflow(page, width)
            self.assertEqual(errors, [])
        finally:
            page.close()

    def check_tower(self, browser, url, width):
        page = browser.new_page(viewport={"width": width, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url)
            lab = page.locator("model-tower:visible")
            expect(lab).to_have_count(1)
            expect(lab.locator('[data-floor-model="h3"]')).to_have_count(50)
            expect(lab.locator('[data-floor-model="wan"]')).to_have_count(40)
            lab.locator('[data-floor-model="h3"][data-floor="0"]').focus()
            page.keyboard.press("End")
            expect(lab.locator('[data-floor-parameter]')).to_have_text('transformer_blocks.49')
            expect(lab.locator('[data-action="next-floor"]')).to_be_disabled()
            lab.locator('[data-model-choice="wan"]').click()
            lab.locator('[data-expert="low"]').click()
            expect(lab.locator('[data-floor-parameter]')).to_have_text('low_noise_model.blocks.0')
            lab.locator('input[name="floor"]').fill('39')
            lab.get_by_role('button', name='定位', exact=True).click()
            expect(lab.locator('[data-floor-parameter]')).to_have_text('low_noise_model.blocks.39')
            lab.locator('[data-operator="cross"] summary').click()
            expect(lab.locator('[data-operator="cross"]')).to_have_attribute('open', '')
            lab.locator('[data-model-choice="h3"]').click()
            expect(lab.locator('[data-floor-parameter]')).to_have_text('transformer_blocks.49')
            lab.locator('[data-floor-model="h3"][data-floor="49"]').focus()
            page.keyboard.press('Home')
            expect(lab.locator('[data-floor-parameter]')).to_have_text('transformer_blocks.0')
            self.no_overflow(page, width)
            self.assertEqual(errors, [])
        finally:
            page.close()


if __name__ == "__main__":
    unittest.main()
