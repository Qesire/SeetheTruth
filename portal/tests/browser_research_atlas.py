"""Exercise the built dual-root atlas through its real reader interactions.

Run after ``npm run build --prefix portal`` with Playwright Chromium installed.
CHROMIUM_PATH optionally selects a local Chromium binary. Set
ATLAS_REVIEW_SCREENSHOTS to keep the overview, selected theme, detail and phone
views for visual review. No browser availability is inferred from static tests.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
from threading import Thread
import unittest
from xml.etree import ElementTree
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[2]
ATLAS_PATH = "/portal/dist/research-tree/"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


class ResearchAtlas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(QuietHandler, directory=ROOT)
        )
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.playwright = sync_playwright().start()
        options = {"args": ["--no-proxy-server"]}
        if os.environ.get("CHROMIUM_PATH"):
            options["executable_path"] = os.environ["CHROMIUM_PATH"]
        try:
            cls.browser = cls.playwright.chromium.launch(**options)
        except Exception:
            cls.playwright.stop()
            cls.server.shutdown()
            cls.thread.join()
            cls.server.server_close()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def setUp(self):
        self.contexts = []
        self.pages = []
        self.errors = []

    def tearDown(self):
        result = self._outcome.result
        failed = any(test is self for test, _ in result.failures + result.errors)
        if failed:
            for index, page in enumerate(self.pages):
                if not page.is_closed():
                    self.screenshot(page, f"failure-{self._testMethodName}-{index}")
        for context in self.contexts:
            context.close()

    def page(self, width=1440, height=1000, javascript=True):
        context = self.browser.new_context(
            viewport={"width": width, "height": height},
            is_mobile=width < 600,
            has_touch=width < 600,
            reduced_motion="reduce",
            java_script_enabled=javascript,
        )
        self.contexts.append(context)
        page = context.new_page()
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.pages.append(page)
        return page

    def open_atlas(self, page, path=ATLAS_PATH):
        response = page.goto(self.base + path)
        self.assertTrue(response.ok)
        atlas = page.locator("[data-rt]")
        expect(atlas).to_have_attribute("data-rt-ready", "true")
        return atlas, json.loads(atlas.locator("[data-rt-data]").text_content())

    def screenshot(self, page, name, viewport=False):
        location = os.environ.get("ATLAS_REVIEW_SCREENSHOTS")
        if not location:
            return
        folder = Path(location)
        folder.mkdir(parents=True, exist_ok=True)
        atlas = page.locator("[data-rt]")
        if viewport:
            page.screenshot(path=str(folder / f"{name}.png"), full_page=False)
        elif atlas.count() and atlas.is_visible():
            atlas.screenshot(path=str(folder / f"{name}.png"))
        else:
            page.screenshot(path=str(folder / f"{name}.png"), full_page=True)

    def no_overflow(self, page):
        self.assertLessEqual(
            page.evaluate("document.documentElement.scrollWidth"),
            page.viewport_size["width"],
        )

    @staticmethod
    def node(atlas, node_id):
        return atlas.locator(f'[data-node-id="{node_id}"]')

    @staticmethod
    def camera(atlas):
        return atlas.evaluate(
            "el => ({x: Number(el.dataset.cameraX), y: Number(el.dataset.cameraY), "
            "z: Number(el.dataset.cameraScale)})"
        )

    def assert_finite_camera(self, camera):
        self.assertTrue(all(math.isfinite(value) for value in camera.values()))
        self.assertGreater(camera["z"], 0)

    @staticmethod
    def after_frame(atlas):
        # Reduced-motion mode makes the view settle without a timed animation.
        # Read layout after paint, not inside the control's click handler.
        atlas.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(null))))")

    def reset(self, atlas):
        atlas.locator('[data-rt-act="all"]').click()
        self.after_frame(atlas)
        expect(atlas).to_have_attribute("data-detail", "overview")
        expect(atlas).to_have_attribute("data-selection-kind", "none")
        self.assertFalse(atlas.get_attribute("data-selected"))

    def zoom_to_topics(self, atlas):
        for _ in range(12):
            if atlas.get_attribute("data-detail") != "overview":
                break
            atlas.locator('[data-rt-act="in"]').click()
            self.after_frame(atlas)
        self.assertIn(atlas.get_attribute("data-detail"), ("topics", "detail"))

    def assert_overview_floor(self, atlas):
        scale = self.camera(atlas)["z"]
        for _ in range(10):
            atlas.locator('[data-rt-act="out"]').click()
            self.after_frame(atlas)
        self.assertAlmostEqual(self.camera(atlas)["z"], scale, places=5)
        expect(atlas).to_have_attribute("data-detail", "overview")
        viewport = atlas.locator('[data-rt-viewport]')
        viewport.scroll_into_view_if_needed()
        box = viewport.bounding_box()
        before = self.camera(atlas)
        atlas.page.mouse.move(box['x'] + box['width'] * 0.32, box['y'] + box['height'] * 0.42)
        atlas.page.mouse.wheel(0, 2000)
        self.after_frame(atlas)
        after = self.camera(atlas)
        for key in ('x', 'y', 'z'):
            self.assertAlmostEqual(after[key], before[key], delta=0.001)

    def assert_chinese_font(self, page):
        # A browser can pass text assertions while drawing every Chinese glyph
        # as a missing-character box. Verify the font that painted a real label.
        session = page.context.new_cdp_session(page)
        try:
            session.send("DOM.enable")
            session.send("CSS.enable")
            document = session.send("DOM.getDocument")
            node = session.send("DOM.querySelector", {
                "nodeId": document["root"]["nodeId"],
                "selector": '[data-node-id="stage-wan-encode"] .rt-node-title',
            })
            fonts = session.send("CSS.getPlatformFontsForNode", {"nodeId": node["nodeId"]})["fonts"]
            # 字体栈里的中文字体不一定带 CJK 字样：按家族名里的中文字体标记判断。
            cjk_marks = ("CJK", "Noto Serif SC", "Noto Sans SC", "Source Han", "YaHei", "PingFang",
                         "SimSun", "SimHei", "Heiti", "Songti", "KaiTi")
            self.assertTrue(
                any(font["glyphCount"] >= 4 and any(mark in font["familyName"] for mark in cjk_marks)
                    for font in fonts),
                fonts,
            )
        finally:
            session.detach()

    def assert_card_text(self, atlas):
        metrics = atlas.evaluate("""root => {
          // 屏幕上的实际放大倍数是相机比例乘以框的放大倍数。
          const scale = Number(root.dataset.cameraScale) * Number(root.dataset.growth || 1);
          return [...root.querySelectorAll('[data-rt-canvas] .rt-node-title, [data-rt-canvas] .rt-node-summary, [data-rt-canvas] .rt-node-links')]
            .filter(el => el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden')
            .map(el => {
              const style = getComputedStyle(el), rect = el.getBoundingClientRect();
              const node = el.closest('[data-node-id]'), card = node.getBoundingClientRect();
              const local = style.transform === 'none' ? 1 : new DOMMatrix(style.transform).a;
              return {id: node.dataset.nodeId, kind: el.className, tier: Number(node.dataset.tier),
                screenFont: parseFloat(style.fontSize) * scale * local,
                height: rect.height, line: parseFloat(style.lineHeight) * scale * local,
                overflow: Math.max(card.left - rect.left, rect.right - card.right,
                  card.top - rect.top, rect.bottom - card.bottom),
              };
            });
        }""")
        self.assertTrue(metrics)
        for metric in metrics:
            self.assertLessEqual(metric["overflow"], 1, metric)
            # 升到第二档以上的段落，屏幕字号不低于降档阈值 11.4px。
            if metric["tier"] >= 2:
                self.assertGreaterEqual(metric["screenFont"], 11.4 - 0.15, metric)
            if metric["kind"] == "rt-node-title":
                self.assertGreaterEqual(metric["height"] + 1, metric["line"], metric)

    def assert_topics_follow_selection(self, atlas, data):
        expanded = set((atlas.get_attribute("data-expanded-stages") or "").split())
        visible = set(
            atlas.locator('[data-rt-canvas] [data-kind="topic"]:visible').evaluate_all(
                "els => els.map(el => el.dataset.nodeId)"
            )
        )
        allowed = {
            node["id"]
            for node in data["nodes"]
            if node["kind"] == "topic" and node.get("parentId") in expanded
        }
        self.assertTrue(visible, "A focused branch should reveal its lecture topics.")
        self.assertTrue(visible.issubset(allowed), (visible, allowed))
        hidden = atlas.locator('[data-rt-canvas] [data-kind="topic"][data-shown="false"]')
        self.assertGreater(hidden.count(), 0, "Collapsed branches must keep their topics hidden.")
        self.assertTrue(
            hidden.evaluate_all("els => els.every(el => el.tabIndex === -1)"),
            "Semantic zoom must remove hidden topics from keyboard navigation.",
        )

    def test_shared_type_scale_and_fill(self):
        for width, height in [(1440, 1000), (390, 844)]:
            page = self.page(width, height)
            atlas, _ = self.open_atlas(page)
            expect(atlas).to_have_attribute("data-rt-fits", "true", timeout=15000)
            # Zoom both ways. Compare actual painted title scales, including
            # the local transform, and use the padded content box as the limit.
            samples = atlas.evaluate("""async root => {
              const samples = [];
              for (const action of [null, ...Array(11).fill('in'), ...Array(11).fill('out')]) {
                if (action) root.querySelector('[data-rt-act=' + action + ']').click();
                await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
                const cards = [...root.querySelectorAll('.rt-node[data-shown=true]')];
                samples.push(cards.map(node => {
                  const {nodeId, kind, tier} = node.dataset;
                  const area = node.querySelector('.rt-content').getBoundingClientRect();
                  const title = node.querySelector('.rt-node-title');
                  const head = title.getBoundingClientRect();
                  const text = node.querySelector('[data-layout="' + tier + '"]');
                  const bottom = text ? text.getBoundingClientRect().bottom : head.bottom;
                  const style = getComputedStyle(title);
                  const sizes = [parseFloat(style.fontSize) * new DOMMatrix(style.transform).a];
                  if (text) for (const part of text.children) sizes.push(parseFloat(getComputedStyle(part).fontSize));
                  return {nodeId, kind, tier, sizes, fill: (bottom - head.top) / area.height,
                    imbalance: Math.abs((head.top - area.top) - (area.bottom - bottom)),
                    overflow: [title, ...(text ? [text] : [])].some(el => el.scrollWidth > el.clientWidth + 1)};
                }));
              }
              return samples;
            }""")
            tiers = set()
            for sample in samples:
                groups = {}
                for card in sample:
                    tiers.add(card["tier"])
                    peer = groups.setdefault(card["kind"], card)
                    self.assertEqual(card["tier"], peer["tier"], card)
                    self.assertEqual(card["sizes"], peer["sizes"], card)
                    self.assertFalse(card["overflow"], card)
                    self.assertLessEqual(card["imbalance"], 0.5, card)
                    self.assertLessEqual(card["fill"], 1.005, card)
                    if card["tier"] != "1":
                        self.assertGreater(card["fill"], 0.75, card)
            self.assertEqual(tiers, {"1", "2", "3"})
            page.reload()
            expect(atlas).to_have_attribute("data-rt-fits", "true")
            self.assert_card_text(atlas)
            self.assertFalse(self.errors)

    def test_motion_and_note_geometry(self):
        page = self.page()
        page.emulate_media(reduced_motion="no-preference")
        atlas, _ = self.open_atlas(page)
        page.wait_for_selector('[data-rt-fits="true"]:not([data-rt-intro])')
        atlas.evaluate("""root => {
          window.pathReads = 0;
          for (const key of ['getTotalLength', 'getPointAtLength']) {
            const original = SVGGeometryElement.prototype[key];
            SVGGeometryElement.prototype[key] = function (...args) {
              window.pathReads++;
              return original.apply(this, args);
            };
          }
          window.titleSizes = [...root.querySelectorAll('.rt-node-title')].map(el => el.style.fontSize);
          for (let i = 0; i < 4; i++) root.querySelector('[data-rt-act="in"]').click();
        }""")
        page.wait_for_selector('.rt-edge-note[data-note="true"]')
        page.wait_for_function("""() => !document.querySelector('[data-rt-canvas]').getAnimations({subtree:true})
          .some(a => a instanceof CSSTransition && a.playState === 'running')""")
        result = atlas.evaluate("""root => {
          const titles = [...root.querySelectorAll('.rt-node-title')];
          const cards = [...root.querySelectorAll('.rt-node[data-shown=true]')].map(el => el.getBoundingClientRect());
          const notes = [...root.querySelectorAll('[data-note=true] rect')].map(el => el.getBoundingClientRect());
          const overlaps = (a,b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
          return {
            fixed: titles.every((el, i) => el.style.fontSize === window.titleSizes[i]),
            moved: titles.some(el => new DOMMatrix(getComputedStyle(el).transform).a < 0.99),
            transitions: [...root.querySelectorAll('[data-block]')].map(el => getComputedStyle(el).transitionProperty),
            pathReads: window.pathReads,
            clear: notes.length > 0 && notes.every((n,i) => n.width > 0 && n.height > 0 &&
              !cards.some(c => overlaps(c,n)) && !notes.slice(0,i).some(c => overlaps(c,n)))
          };
        }""")
        self.assertTrue(result["fixed"] and result["moved"] and result["clear"], result)
        self.assertEqual(result["pathReads"], 0)
        self.assertTrue(all(p in ("transform", "all") for p in result["transitions"]))
        self.assert_card_text(atlas)
        self.assertFalse(self.errors)

    def test_operation_tree_and_experiment(self):
        page = self.page()
        atlas, _ = self.open_atlas(page)
        self.reset(atlas)
        before = self.camera(atlas)
        self.node(atlas, "model-wan").click()
        flow = atlas.locator("[data-rt-flow]")
        expect(flow.locator('[data-op="q"]')).to_have_attribute("aria-pressed", "true")
        expect(flow.locator('[data-read="conditioned/q"]')).to_have_count(1)
        original = flow.locator('[data-drawing] svg[data-figure="ops"]').element_handle()
        overlay = flow.locator('[data-drawing] svg[data-figure="math"]').element_handle()
        flow.locator('[data-op="k"]').click()
        self.assertTrue(original.evaluate("svg => svg.isConnected"))
        self.assertTrue(overlay.evaluate("svg => svg.isConnected"))
        expect(flow.locator('[data-read="conditioned/k"]')).to_have_attribute("data-tracing", "")
        expect(flow.locator('[data-read="conditioned/q"][data-tracing]')).to_have_count(0)
        self.assertFalse(page.evaluate("performance.getEntriesByType('resource').some(e=>e.name.endsWith('runtime/micro-graph.js'))"))
        flow.locator("[data-more]").click()
        expect(flow.locator("[data-fit]")).to_have_text("120%")
        flow.locator("[data-fit]").click()
        self.assertTrue(original.evaluate("svg => svg.isConnected"))
        self.assertTrue(overlay.evaluate("svg => svg.isConnected"))
        flow.locator("[data-fold=attention]").click()
        expect(flow.locator('[data-op="q"]')).to_have_count(0)
        flow.locator('[data-op="attention"]').press("Enter")
        flow.locator("[data-run]").click()
        expect(flow.locator("[data-feedback]")).to_contain_text("已比较", timeout=15000)
        expect(flow.locator("[data-readout]")).to_contain_text("2.35787")
        expect(flow.locator("[data-observation-figure=rows]")).to_be_visible()
        self.screenshot(page, "wan-block-intervention")
        flow.locator("[data-measure=norm]").click()
        expect(flow.locator("[data-value=norm]")).to_have_count(1)
        flow.locator('[data-op="conditioned"]').click()
        flow.locator("[data-trace] summary").click()
        expect(flow.locator("[data-observe] pre").first).to_contain_text('"stepId": "conditioned"')
        flow.locator("[data-edit]").select_option("row")
        expect(flow.locator("[data-readout]")).to_be_empty()
        flow.locator("[data-run]").click()
        expect(flow.locator("[data-feedback]")).to_contain_text("整行")
        with page.expect_download() as svg:
            flow.locator("[data-svg]").click()
        figure = ElementTree.parse(svg.value.path())
        ns = {"s": "http://www.w3.org/2000/svg"}
        metadata = json.loads(figure.find(".//s:metadata", ns).text)
        self.assertEqual(metadata["experiment"]["id"], "row")
        self.assertEqual(metadata["experiment"]["shape"]["kind"], "rows")
        self.assertTrue(any(n.get("lifetime", {}).get("count") == 80 for n in metadata["leaves"]))
        self.assertTrue(all(n.get("tabindex") is None for n in figure.findall(".//s:g", ns)))
        self.assertEqual({g.get("data-op") for g in figure.findall(".//s:g[@data-op]", ns)},
                         {n["id"] for n in metadata["operations"]})
        self.assertEqual(len(figure.findall(".//s:g[@data-lifespan]", ns)), 1)
        self.assertAlmostEqual(next(n["probe"]["max"] for n in metadata["operations"] if n["id"] == "afterSelf"), 1)
        flow.locator("[data-step]").select_option("2")
        expect(flow.locator("[data-scope]")).to_contain_text("低噪声")
        expect(flow.locator("[data-readout]")).to_be_empty()
        flow.locator('[data-op="after"]').click()
        flow.locator('[data-op="layer39"]').click()
        expect(flow.locator("[data-layer]")).to_have_value("39")
        expect(flow.locator("[data-explain]")).to_contain_text("low_noise_model.blocks.39")
        page.keyboard.press("Escape")
        expect(flow).to_be_hidden()
        self.assertEqual(before, self.camera(atlas))
        self.node(atlas, "stage-wan-write").click()
        atlas.locator("[data-execute=wan]").click()
        expect(flow.locator("[data-edit]")).to_have_value("ffn")
        expect(flow.locator('[data-op="up"]')).to_have_attribute("aria-pressed", "true")
        flow.locator("[data-flow-exit]").click()
        expect(atlas).to_have_attribute("data-selected", "stage-wan-write")
        self.assertFalse(self.errors)

    def test_joint_read_on_phone(self):
        page = self.page(390, 844)
        atlas, _ = self.open_atlas(page, "/portal/dist/")
        self.node(atlas, "model-h3").tap()
        flow = atlas.locator("[data-rt-flow]")
        expect(flow.locator('[data-op="q"]')).to_be_visible()
        flow.locator("[data-lab]").tap()
        flow.locator("[data-run]").tap()
        expect(flow.locator("[data-readout]")).to_contain_text("0.33333 → 0.5")
        expect(flow.locator("[data-observation-figure=simplex]")).to_be_visible()
        expect(flow.locator('[data-op="context"]')).to_contain_text("3.5")
        self.screenshot(page, "h3-joint-read-phone")
        flow.locator("[data-clear]").tap()
        flow.locator("[data-step]").select_option("48")
        flow.locator("[data-layer]").select_option("49")
        flow.locator("[data-locate]").select_option("head")
        expect(flow.locator('[data-read="nextV/decode"]')).to_have_count(1)
        expect(flow.locator('[data-read="nextA/sound"]')).to_have_count(1)
        flow.locator("[data-locate]").select_option("encode")
        flow.locator('[data-op="language"]').tap()
        expect(flow.locator('[data-read="lang49/condition"]')).to_have_count(1)
        expect(flow.locator('[data-read="lang63/condition"]')).to_have_count(0)
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
        flow.locator("[data-flow-exit]").tap()
        expect(flow).to_be_hidden()
        self.assertFalse(self.errors)

    def test_layer_handoffs_and_lifetimes(self):
        page = self.page()
        atlas, _ = self.open_atlas(page)
        self.reset(atlas)
        atlas.locator('[data-rt-structure="layers"][data-math-model="h3"]').click()
        flow = atlas.locator("[data-rt-flow]")
        sheet = flow.locator("[data-drawing]")
        expect(sheet).to_have_attribute("data-level", "continuity")
        expect(flow.locator("[data-layer]")).to_have_value("20")
        expect(flow.locator("[data-field=main]")).to_contain_text("N × 5376")
        expect(sheet.locator("[data-reuse]")).to_have_count(2)
        expect(sheet.locator("[data-carry]")).to_have_count(2)
        self.screenshot(page, "h3-layers")
        flow.locator("[data-lifetime]").last.click()
        expect(flow.locator("[data-layer]")).to_have_value("21")
        expect(flow.locator("[data-value=residual]")).to_have_attribute("data-read-count", "2")
        flow.locator("[data-lifetime]").first.click()
        expect(flow.locator("[data-layer]")).to_have_value("20")
        expect(flow.locator("[data-value=afterFFN]")).to_have_count(1)
        # Both the continuation button and the forward clock reach layer 22.
        index = int(flow.locator("[data-clock]").input_value())
        flow.locator("[data-next-op]").click()
        expect(flow.locator("[data-clock]")).to_have_value(str(index + 1))
        expect(flow.locator("[data-layer]")).to_have_value("21")
        flow.locator("[data-prev-op]").click()
        expect(flow.locator("[data-clock]")).to_have_value(str(index))
        flow.locator("[data-continuity]").click()
        flow.locator("[data-journey=block21-ffn-video]").click()
        expect(flow.locator("[data-field=video]")).to_be_visible()
        expect(flow.locator("[data-layer]")).to_have_value("21")
        flow.locator("[data-journey=update-audio]").click()
        expect(flow.locator("[data-field=audio]")).to_be_visible()
        readers = flow.locator("[data-value=nextA] > button")
        expect(readers).to_have_count(2)
        expect(readers.first).to_contain_text("音频投影")
        expect(readers.last).to_contain_text("更新音频")
        flow.locator("[data-journey=continue-audio]").click()
        expect(flow.locator("[data-step]")).to_have_value("1")
        expect(flow.locator("[data-value=audio]")).to_have_count(1)
        flow.locator("[data-step]").select_option("48")
        flow.locator("[data-layer]").select_option("49")
        expect(sheet.locator("[data-reuse]")).to_have_count(0)
        flow.locator("[data-journey=continue-audio]").press("Enter")
        expect(flow.locator("[data-value=mono]")).to_have_count(1)
        expect(flow.locator("[data-stamp]")).to_contain_text("末步 49 之后")
        with page.expect_download() as download:
            flow.locator("[data-svg]").click()
        doc = ElementTree.parse(download.value.path())
        meta = json.loads(doc.find("{http://www.w3.org/2000/svg}metadata").text)
        self.assertEqual(meta["projection"], "continuity")
        self.assertEqual((meta["start"], meta["end"], meta["step"]), (47, 49, 48))
        self.assertTrue(all(n["step"] < 49 for n in meta["operations"]))
        self.assertFalse(self.errors)

    def test_intermediate_read_and_unfolded_condition(self):
        page = self.page()
        atlas, _ = self.open_atlas(page)
        atlas.locator('[data-rt-structure=layers][data-math-model=h3]').click()
        flow = atlas.locator("[data-rt-flow]")
        flow.locator("[data-layer-scope]").select_option("unit-lang49")
        expect(flow.locator("[data-drawing]")).to_have_attribute("data-level", "ops")
        expect(flow.locator("[data-field=unit-lang49]")).to_contain_text("5120")
        expect(flow.locator("[data-op=lang49]")).to_have_attribute("aria-pressed", "true")
        self.screenshot(page, "h3-saved-condition")
        saved = page.url
        page.reload()
        expect(flow.locator("[data-layer-scope]")).to_have_value("unit-lang49")
        self.assertEqual(page.url, saved)
        readers = flow.locator("[data-value=lang49] > button")
        expect(readers.first).to_contain_text("图文层 51")
        expect(readers.last).to_contain_text("取图文条件")
        readers.last.click()
        expect(flow.locator("[data-value=condition]")).to_have_attribute("data-read-count", "49")
        flow.locator("[data-value=condition] > button").last.click()
        expect(flow.locator("[data-step]")).to_have_value("48")
        expect(flow.locator("[data-value=embed]")).to_have_count(1)
        flow.locator("[data-layer-scope]").select_option("unit-amp6")
        expect(flow.locator("[data-field=unit-amp6]")).to_contain_text("2T × 8")
        flow.locator("[data-layer-scope]").select_option("main")
        expect(flow.locator("[data-drawing]")).to_have_attribute("data-level", "continuity")
        flow.locator("[data-flow-exit]").click()
        self.assertNotIn("field=", page.url)
        self.assertFalse(self.errors)

    def test_module_scope_math_guides_and_scale(self):
        page = self.page()
        atlas, _ = self.open_atlas(page)
        self.reset(atlas)
        atlas.locator("[data-cover=modules]").click()
        atlas.locator("[data-rt-structure=modules][data-math-model=wan]").click()
        flow = atlas.locator("[data-rt-flow]")
        expect(flow.locator("[data-field=attention]")).to_be_visible()
        flow.locator("[data-compare-scope]").select_option("qkv")
        expect(flow.locator("[data-comparison] summary")).to_contain_text("共同 10 个操作")
        expect(flow.locator("[data-comparison] [data-to-op]")).to_have_count(6)
        flow.locator("[data-from-op=vheads][data-to-op=vPacked]").click()
        expect(flow.locator('[data-read="vheads/vPacked"][data-tracing]')).to_have_count(1)
        view = flow.locator("[data-drawing]").bounding_box()
        for op in ["vheads", "vPacked"]:
            box = flow.locator(f"[data-op={op}]").bounding_box()
            self.assertGreaterEqual(box["y"], view["y"])
            self.assertLessEqual(box["y"] + box["height"], view["y"] + view["height"])
        self.screenshot(page, "wan-nested-modules")
        flow.locator("[data-swap-fields]").click()
        expect(flow.locator("[data-module-scope]")).to_have_value("qkv")
        self.assertIn("compare=attention", page.url)
        page.reload()
        expect(flow.locator("[data-compare-scope]")).to_have_value("attention")
        flow.locator("[data-swap-fields]").click()
        flow.locator("[data-compare-scope]").select_option("")
        flow.locator("[data-semantic]").click()
        flow.locator("[data-boundaries] [data-essay]").click()
        expect(flow.locator("[data-boundaries] [data-article]")).to_have_attribute("data-loaded", "modules")
        flow.locator("[data-module-scope]").select_option("cross")
        expect(flow.locator("[data-field=cross]")).to_contain_text("N × 512")
        flow.locator("[data-compare-scope]").select_option("ffn")
        expect(flow.locator("[data-from-op=afterCross]")).to_have_count(2)
        flow.locator("[data-only=cross]").click()
        expect(flow.locator("[data-comparison]")).to_have_count(0)
        expect(flow.locator("[data-toggle-field][aria-pressed=true]")).to_have_count(1)
        flow.locator("[data-toggle-field=text]").click()
        expect(flow.locator("[data-toggle-field][aria-pressed=true]")).to_have_count(2)
        flow.locator("[data-all-fields]").click()
        expect(flow.locator("[data-toggle-field][aria-pressed=true]")).to_have_count(5)
        self.screenshot(page, "wan-cross-module")
        flow.locator("[data-close-field]").click()
        flow.locator("[data-math-index]").select_option("mass")
        canvas = flow.locator("[data-drawing]")
        svgs = canvas.locator("svg[data-figure]").element_handles()
        self.assertEqual(len(svgs), 3)
        expect(canvas).to_have_attribute("data-level", "math")
        expect(flow.locator("[data-member]")).to_have_value("prob")
        flow.locator("[data-structure] [data-essay]").click()
        expect(flow.locator("[data-structure] [data-article]")).to_have_attribute("data-loaded", "mass")
        expect(flow.locator("[data-structure] .katex").first).to_be_visible()
        self.screenshot(page, "wan-abstract")
        # Ctrl+wheel switches the semantic level in place. An inactive SVG
        # cannot capture clicks, keyboard focus, or announce a second label.
        rect = canvas.bounding_box()
        page.mouse.move(rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2)
        page.keyboard.down("Control")
        page.mouse.wheel(0, 200)
        page.keyboard.up("Control")
        expect(canvas).to_have_attribute("data-level", "continuity")
        flow.locator("[data-fit]").click()
        expect(canvas).to_have_attribute("data-level", "ops")
        for svg in svgs:
            self.assertTrue(svg.evaluate("s=>s.isConnected"))
        expect(canvas.locator('svg[data-live=true]')).to_have_count(1)
        expect(canvas.locator('svg[data-live=false][aria-hidden=true][inert]')).to_have_count(2)
        expect(canvas.locator('svg[data-live=false] [tabindex="0"]')).to_have_count(0)
        flow.locator("[data-math-index]").select_option("relay")
        flow.locator("[data-follow=relay]").click()
        flow.locator("[data-guide-next]").click()
        expect(flow.locator("[data-layer]")).to_have_value("21")
        flow.locator("[data-stop-guide]").click()
        flow.locator("[data-counterpart]").click()
        expect(atlas).to_have_attribute("data-executing", "h3")
        flow.locator("[data-counterpart]").click()
        expect(atlas).to_have_attribute("data-executing", "wan")
        expect(flow.locator("[data-layer]")).to_have_value("21")
        self.assertFalse(self.errors)

    def test_root_structure_labels_and_phone_pinch(self):
        for width, height in [(390, 844), (1440, 1000)]:
            page = self.page(width, height)
            atlas, _ = self.open_atlas(page)
            self.reset(atlas)
            atlas.locator("[data-cover=modalities]").click()
            badges = atlas.locator("[data-rt-structure]")
            expect(badges).to_have_count(20)
            overlaps = badges.evaluate_all("""els => {
              const boxes=els.map(el=>el.querySelector('rect').getBoundingClientRect());
              return boxes.flatMap((r,i)=>boxes.slice(i+1).filter(o =>
                o.left < r.right-1 && o.right > r.left+1 && o.top < r.bottom-1 && o.bottom > r.top+1
              ).map(o=>i));
            }""")
            self.assertEqual(overlaps, [])
            self.assertEqual(badges.locator("rect:visible").count(), 20)
            self.screenshot(page, f"atlas-modalities-{width}")
            if width > 600:
                continue
            atlas.locator("[data-rt-structure=modalities][data-math-model=h3]").tap()
            flow = atlas.locator("[data-rt-flow]")
            expect(flow.locator("[data-field=audio]")).to_be_visible()
            flow.locator("[data-boundaries] [data-essay]").tap()
            expect(flow.locator("[data-boundaries] [data-article]")).to_have_attribute("data-loaded", "modalities")
            canvas = flow.locator("[data-drawing]")
            canvas.scroll_into_view_if_needed()
            rect = canvas.bounding_box()
            cx, cy = rect["x"] + rect["width"]/2, rect["y"] + rect["height"]/2
            touch = page.context.new_cdp_session(page)
            for action, delta in [("touchStart", 26), ("touchMove", 45), ("touchEnd", 0)]:
                touch.send("Input.dispatchTouchEvent", {"type": action, "touchPoints": [
                    {"id": 0, "x": cx-delta, "y": cy}, {"id": 1, "x": cx+delta, "y": cy}
                ] if delta else []})
            expect(canvas).to_have_attribute("data-level", "math")
            expect(flow.locator("[data-member]")).to_have_value("prob")
            flow.locator("[data-member]").select_option("context")
            flow.locator("[data-drill]").tap()
            expect(canvas).to_have_attribute("data-level", "ops")
            expect(flow.locator("[data-op=context]")).to_have_attribute("aria-pressed", "true")
            flow.locator("[data-domain-run]").tap()
            expect(flow.locator("[data-feedback]")).to_contain_text("已比较")
            self.no_overflow(page)
        self.assertFalse(self.errors)

    def test_articles_link_to_live_occurrences(self):
        page = self.page(390, 844)
        names = ["reuse", "address", "projection", "norm", "mass", "gate", "relay",
                 "advance", "support", "layers", "modules", "modalities"]
        for i, name in enumerate(names):
            response = page.goto(self.base + f"/portal/dist/questions/atlas-{name}/")
            self.assertTrue(response.ok)
            article = page.locator(f"[data-math-article={name}]")
            expect(article).to_be_visible()
            expect(article.locator(".katex-display").first).to_be_visible()
            expect(article.locator(".katex-error")).to_have_count(0)
            expect(page.locator(".math-entry a")).to_have_count(2)
            expect(page.locator(".math-next a")).to_have_count(1 if i in (0, len(names)-1) else 2)
            self.no_overflow(page)
        page.locator('.math-entry a[href*="model=wan"]').tap()
        flow = page.locator("[data-rt-flow]")
        expect(flow.locator("[data-field=text]")).to_be_visible()
        expect(flow.locator("[data-op=crossprob]")).to_have_attribute("aria-pressed", "true")
        expect(flow.locator("[data-drawing]")).to_have_attribute("data-level", "continuity")
        self.assertFalse(self.errors)

    def test_source_zoom_and_fused_projection(self):
        page = self.page()
        query = "?model=h3&math=projection&level=ops&op=q&step=3&layer=21&keep=1"
        root, _ = self.open_atlas(page, ATLAS_PATH + query)
        flow = root.locator("[data-rt-flow]")
        paper = flow.locator("[data-drawing]")
        operations = paper.locator("svg[data-figure=ops]").element_handle()
        source = paper.locator("svg[data-figure=source]")
        expect(source).to_have_count(0)
        flow.locator("[data-more]").click()
        expect(source).to_have_attribute("data-live", "false")
        expect(source).to_have_attribute("aria-hidden", "true")
        expect(source.locator("[tabindex='0']")).to_have_count(0)
        preview = source.element_handle()
        flow.locator("[data-more]").click()
        self.assertTrue(preview.evaluate("el=>el.isConnected"))
        expect(source).to_have_attribute("data-live", "true")
        expect(source).to_have_attribute("data-site", "qkv")
        expect(source).to_have_attribute("data-mode", "normal")
        self.assertTrue(operations.evaluate("el => el.isConnected"))
        self.assertIn("#L179", flow.locator("[data-code-line]").get_attribute("href"))
        self.assertEqual(source.locator("[data-at='1']").count(), 1)
        flow.locator("[data-variant=fused]").click()
        expect(source).to_have_attribute("data-mode", "fused")
        expect(source.locator("[data-at='2']")).to_have_count(3)
        self.assertEqual(source.locator("[data-at='2']").evaluate_all(
            "a=>new Set(a.map(n=>n.getBoundingClientRect().top)).size"), 1)
        split = flow.locator('[data-gauge="split"]')
        expect(split.locator('[data-features="7168"]')).to_have_count(3)
        self.assertEqual(split.evaluate("""svg=>{
          const bar=i=>+i.getAttribute('width');
          return bar(svg.querySelector('[data-features="21504"]')) -
            [...svg.querySelectorAll('[data-features="7168"]')].reduce((s,n)=>s+bar(n),0);
        }"""), 0)
        picker = flow.locator("[data-local-index]").element_handle()
        flow.locator("[data-local-index]").select_option("i3")
        expect(flow.locator("[data-now=i3]")).to_contain_text("取出 V")
        self.assertTrue(picker.evaluate("el=>el.isConnected && el.value==='i3'"))
        saved = page.url
        self.assertIn("line=i3", saved)
        self.assertIn("op=v", saved)
        self.assertIn("qkv=fused", saved)
        self.screenshot(page, "h3-source-fused")
        page.reload()
        expect(source).to_have_attribute("data-mode", "fused")
        expect(flow.locator("[data-now=i3]")).to_be_visible()
        self.assertEqual(page.url, saved)
        with page.expect_download() as download:
            flow.locator("[data-svg]").click()
        fig = ElementTree.parse(download.value.path())
        ns = {"s": "http://www.w3.org/2000/svg"}
        metadata = json.loads(fig.find(".//s:metadata", ns).text)
        self.assertEqual((metadata["projection"], metadata["site"]["key"], metadata["variant"],
                          metadata["selected"]), ("source", "qkv", "fused", "i3"))
        self.assertEqual(len(metadata["steps"]), source.locator("[data-instruction]").count())
        self.assertGreater(len(fig.findall(".//s:a", ns)), 10)
        self.assertTrue(any(a.get("href", "").endswith("#L177") for a in fig.findall(".//s:a", ns)))
        flow.locator("[data-next-op]").click()
        paper.press("ArrowRight")
        flow.locator("[data-inside]").click()
        expect(paper).to_have_attribute("data-level", "ops")
        expect(paper.locator("[data-op=kheads]")).to_have_attribute("aria-pressed", "true")
        self.assertNotIn("line=", page.url)
        flow.locator("[data-flow-exit]").click()
        self.assertEqual(urlsplit(page.url).query, "keep=1")
        self.assertFalse(self.errors)

    def test_landscape_keeps_all_projection_lanes_and_clock(self):
        for width, height in [(844, 390), (932, 430)]:
            with self.subTest(width=width):
                context = self.browser.new_context(viewport={"width": width, "height": height},
                                                   is_mobile=True, has_touch=True, reduced_motion="reduce")
                self.contexts.append(context)
                page = context.new_page()
                self.pages.append(page)
                page.on("pageerror", lambda error: self.errors.append(str(error)))
                path = "?model=h3&math=projection&op=v&level=source&line=i3&variant=fused&qkv=fused"
                root, _ = self.open_atlas(page, ATLAS_PATH + path)
                flow = root.locator("[data-rt-flow]")
                drawing = flow.locator("[data-drawing]")
                source = drawing.locator("[data-figure=source]")
                with page.expect_download() as download:
                    flow.locator("[data-svg]").tap()
                exported = ElementTree.parse(download.value.path())
                self.assertEqual(exported.getroot().get("viewBox"), source.get_attribute("viewBox"))
                for key in ["i3", "i1", "i2"]:
                    flow.locator("[data-local-index]").select_option(key)
                    expect(flow.locator("[data-now=" + key + "]")).to_be_visible()
                    self.assertTrue(drawing.evaluate("""el=>{
                      const canvas=el.getBoundingClientRect();
                      const figure=el.querySelector('[data-live=true]');
                      const members=Array.from(figure.querySelectorAll('[data-at="2"]'));
                      const tick=Array.from(figure.querySelectorAll(':scope > text')).find(n=>n.textContent==='#2');
                      return tick && members.length===3 && [tick,...members].every(n=>{
                        const b=n.getBoundingClientRect();
                        return b.left>=canvas.left && b.right<=canvas.right && b.top>=canvas.top && b.bottom<=canvas.bottom;
                      });
                    }"""))
                flow.locator("[data-variant=normal]").tap()
                expect(flow.locator("[data-figure=source]")).to_have_attribute("data-mode", "normal")
                self.assertFalse(self.errors)

    def test_cache_source_handoff_on_landscape_phone(self):
        context = self.browser.new_context(viewport={"width": 844, "height": 390},
                                           is_mobile=True, has_touch=True, reduced_motion="reduce")
        self.contexts.append(context)
        page = context.new_page()
        self.pages.append(page)
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=wan&math=support&op=decode9&level=source")
        expect(root.locator("[data-step]")).to_have_value("3")
        expect(root.locator("[data-layer]")).to_have_value("39")
        flow = root.locator("[data-rt-flow]")
        source = flow.locator("[data-figure=source]")
        expect(source).to_have_attribute("data-site", "decode9")
        panel = flow.locator("[data-micro-panel]")
        self.assertEqual(panel.locator("[data-variant]").count(), 3)
        panel.locator("[data-local-index]").select_option(label="#2 · 写入首片标记")
        dock = flow.locator("[data-dock]").element_handle()
        panel.locator("[data-local-step]").first.tap()
        self.assertTrue(dock.evaluate("el => el.isConnected"))
        panel.locator("[data-local-index]").select_option(label="#2 · 写入首片标记")
        panel.locator("[data-cache-hop]").first.tap()
        expect(source).to_have_attribute("data-mode", "next")
        expect(panel.locator(".af-micro-value")).to_contain_text("Rep")
        expect(source).to_contain_text("短片生成零帧")
        self.assertNotIn("接入旧槽", source.text_content())
        picker = panel.locator("[data-local-index]")
        key = picker.locator("option").filter(has_text="替换历史").get_attribute("value")
        picker.select_option(key)
        panel.locator("[data-cache-hop]").first.tap()
        expect(source).to_have_attribute("data-mode", "later")
        expect(panel.locator(".af-micro-heading")).to_contain_text("读取旧槽张量")
        expect(source).to_contain_text("接入旧槽")
        self.assertNotIn("短片生成零帧", source.text_content())
        self.assertTrue(flow.locator("[data-panel]").evaluate("el=>el.scrollWidth<=el.clientWidth+1"))
        self.assertTrue(flow.locator("[data-drawing]").evaluate("""el=>{
          const r=el.getBoundingClientRect(), b=el.querySelector('[data-live=true] [aria-pressed=true]').getBoundingClientRect();
          return r.width>500 && r.height>235 && r.bottom<=innerHeight+1 && b.top>=r.top && b.bottom<=r.bottom;
        }"""))
        self.screenshot(page, "wan-source-cache-landscape", viewport=True)
        panel.locator("[data-cache-hop]").first.tap()
        expect(source).to_have_attribute("data-mode", "next")
        expect(panel.locator(".af-micro-heading")).to_contain_text("替换历史")
        self.assertFalse(self.errors)

    def test_play_source_times_and_interrupt(self):
        page = self.page()
        query = "?model=h3&math=projection&op=q&level=source&variant=fused&qkv=fused&line=i0"
        root, _ = self.open_atlas(page, ATLAS_PATH + query)
        flow = root.locator("[data-rt-flow]")
        source = flow.locator("svg[data-figure=source]")
        replay = flow.locator("[data-play-source]")
        expect(flow.locator("[data-now=i0]")).to_be_visible()
        replay.click()
        expect(replay).to_have_attribute("aria-pressed", "true")
        expect(flow.locator("[data-now=i1]")).to_be_visible()
        replay.click()
        expect(replay).to_have_attribute("aria-pressed", "false")
        expect(source.locator("[data-together]")).to_have_count(2)
        self.assertEqual(source.locator("[data-together]").evaluate_all(
            "ns=>ns.map(n=>n.dataset.instruction)"), ["i2", "i3"])
        replay.click()
        expect(flow.locator("[data-now=i4]")).to_be_visible()
        expect(source.locator("[data-together]")).to_have_count(0)
        flow.locator("[data-drawing]").press("ArrowRight")
        expect(replay).to_have_attribute("aria-pressed", "false")
        expect(flow.locator("[data-now=i5]")).to_be_visible()
        flow.locator("[data-local-index]").select_option("i29")
        replay.click()
        expect(flow.locator("[data-now=i30]")).to_be_visible()
        expect(replay).to_have_attribute("aria-pressed", "false")
        expect(source).to_have_attribute("data-site", "qkv")
        self.assertFalse(self.errors)

    def test_retained_across_modality_handoff(self):
        page = self.page()
        query = "?model=h3&math=support&op=rgb&level=ops&step=3&layer=21"
        root, _ = self.open_atlas(page, ATLAS_PATH + query)
        flow = root.locator("[data-rt-flow]")
        held = flow.locator("[data-retained]")
        expect(flow.locator("[data-step]")).to_have_value("48")
        expect(flow.locator("[data-layer]")).to_have_value("49")
        expect(flow.locator("[data-scope]")).to_contain_text("最后一次更新之后")
        held.locator("summary").click()
        expect(held.locator("[data-retained-id]")).to_have_count(2)
        expect(held.locator("[data-retained-id=mono]")).to_contain_text("声道解码投影")
        frame = held.locator("[data-retained-id=rgb]")
        expect(frame).to_contain_text("交付音画")
        self.screenshot(page, "h3-held")
        frame.locator("button").last.click()
        expect(flow.locator("[data-op=delivery]")).to_have_attribute("aria-pressed", "true")
        expect(held.locator("[data-retained-id]")).to_have_count(0)
        expect(held).to_contain_text("0 项")
        flow.locator("[data-locate]").select_option("prompt")
        expect(flow.locator("[data-step]")).to_have_value("0")
        expect(flow.locator("[data-layer]")).to_have_value("0")
        expect(flow.locator("[data-scope]")).to_contain_text("首次预测之前")
        flow.locator("[data-step]").select_option("2")
        expect(flow.locator("[data-op=clock]")).to_have_attribute("aria-pressed", "true")
        self.assertFalse(self.errors)

    def test_valid_rows_experiment_and_interface(self):
        page = self.page()
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=wan&math=address&op=kPacked&level=ops")
        flow = root.locator("[data-rt-flow]")
        expect(flow.locator("[data-op=kPacked]")).to_have_attribute("aria-pressed", "true")
        flow.locator("[data-explain] [data-domain-run=padding]").click()
        expect(flow.locator("[data-readout]")).to_contain_text("3.5 → 3")
        expect(flow.locator("[data-op=prob]")).to_contain_text("首行补位份额")
        expect(flow.locator("[data-op=context]")).to_contain_text("首行读出 3")
        chart = flow.locator("[data-observation-figure=padding]")
        expect(chart.locator("[data-cell=padding]")).to_have_count(16)
        expect(chart).to_contain_text("2.625")
        self.screenshot(page, "wan-effective-rows")
        flow.locator("[data-pad-count]").select_option("8")
        expect(chart.locator("[data-cell=padding]")).to_have_count(0)
        expect(chart.locator("[data-cell=valid]")).to_have_count(64)
        expect(flow.locator("[data-readout]")).to_contain_text("4.5 → 4.5")
        flow.locator("[data-pad-count]").select_option("6")
        with page.expect_download() as download:
            flow.locator("[data-svg]").click()
        fig = ElementTree.parse(download.value.path())
        metadata = json.loads(fig.find("{http://www.w3.org/2000/svg}metadata").text)
        shape = metadata["experiment"]["shape"]
        self.assertEqual([shape["m"], shape["n"], shape["rows"][1]["after"]], [6, 8, 2.625])
        flow.locator("[data-slot]").select_option("vPacked/context")
        expect(flow.locator("[data-gauge=contract]")).to_contain_text("对齐键轴 M")
        flow.locator("[data-trial]").select_option("vheads")
        expect(flow.locator("[data-dock] [data-match=axes]").first).to_be_visible()
        flow.locator("[data-edit]").select_option("ffn")
        expect(flow.locator("[data-pad-count]")).to_be_hidden()
        expect(chart).to_have_count(0)
        self.assertFalse(self.errors)

    def test_knowledge_download(self):
        page = self.page(javascript=False)
        page.goto(self.base + ATLAS_PATH)
        with page.expect_download() as event:
            page.locator('a[download="knowledge.gexf"]').click()
        graph = ElementTree.parse(event.value.path())
        ns = {"g": "http://gexf.net/1.3"}
        nodes = graph.findall(".//g:node", ns)
        edges = graph.findall(".//g:edge", ns)
        ids = {n.get("id") for n in nodes}
        self.assertEqual(len(ids), len(nodes))
        self.assertEqual(len([key for key in ids if key.startswith("lecture:")]), 40)
        self.assertTrue({"links_to", "requires", "comparison"} <= {e.get("label") for e in edges})
        self.assertTrue(all({e.get("source"), e.get("target")} <= ids for e in edges))

    def test_hierarchy_and_semantic_zoom(self):
        page = self.page()
        atlas, data = self.open_atlas(page)
        self.reset(atlas)
        nodes = {node["id"]: node for node in data["nodes"]}
        self.assertEqual(len(nodes), len(data["nodes"]), "Node identities are unique.")
        models = {node["model"]: node for node in nodes.values() if node["kind"] == "model"}
        self.assertEqual(set(models), {"wan", "h3"})
        stages = [node for node in nodes.values() if node["kind"] == "stage"]
        self.assertEqual(len(stages), 12)
        self.assertEqual(
            {node["stageKey"] for node in stages if node["model"] == "wan"},
            {node["stageKey"] for node in stages if node["model"] == "h3"},
        )
        for edge in data["edges"]:
            self.assertIn(edge["source"], nodes)
            self.assertIn(edge["target"], nodes)

        left = self.node(atlas, models["wan"]["id"]).bounding_box()
        right = self.node(atlas, models["h3"]["id"]).bounding_box()
        self.assertLess(left["x"] + left["width"], right["x"])
        shared = [node for node in nodes.values() if node["kind"] == "shared"]
        self.assertGreaterEqual(len(shared), 3)
        for node in shared:
            bridges = [
                edge for edge in data["edges"]
                if edge["type"] == "bridge" and node["id"] in (edge["source"], edge["target"])
            ]
            sides = set()
            for edge in bridges:
                neighbor = edge["target"] if edge["source"] == node["id"] else edge["source"]
                sides.add(nodes[neighbor]["model"])
                self.assertTrue(edge.get("reason", "").strip(), edge)
            self.assertTrue({"wan", "h3"}.issubset(sides), node["id"])
            box = self.node(atlas, node["id"]).bounding_box()
            self.assertGreater(box["x"], left["x"])
            self.assertLess(box["x"], right["x"])

        expect(atlas.locator('[data-rt-canvas] [data-kind="topic"]:visible')).to_have_count(0)
        self.assert_overview_floor(atlas)
        self.assert_card_text(atlas)
        self.assert_chinese_font(page)
        self.no_overflow(page)
        self.screenshot(page, "overview-1440")

        selected = next(
            stage for stage in stages
            if stage["model"] == "wan" and stage["stageKey"] == "attention"
        )
        initial_camera = self.camera(atlas)
        self.node(atlas, selected["id"]).focus()
        page.keyboard.press("Enter")
        self.after_frame(atlas)
        expect(atlas).to_have_attribute("data-selected", selected["id"])
        expect(atlas.locator("[data-rt-inspector]")).to_be_visible()
        self.assertIn(selected["id"], atlas.get_attribute("data-expanded-stages"))
        self.assert_topics_follow_selection(atlas, data)
        for _ in range(7):
            if atlas.get_attribute("data-detail") == "detail":
                break
            atlas.locator('[data-rt-act="in"]').click()
            self.after_frame(atlas)
        expect(atlas).to_have_attribute("data-detail", "detail")
        self.assert_topics_follow_selection(atlas, data)
        self.assert_card_text(atlas)
        self.screenshot(page, "detail-1440")
        self.no_overflow(page)

        atlas.locator('[data-rt-act="back"]').click()
        self.assert_finite_camera(self.camera(atlas))
        # The full-view action is available even after panning into a branch.
        self.reset(atlas)
        restored = self.camera(atlas)
        self.assertAlmostEqual(restored["z"], initial_camera["z"], places=3)
        expect(atlas.locator('[data-rt-canvas] [data-kind="topic"]:visible')).to_have_count(0)
        self.open_atlas(page, "/portal/dist/")
        expect(page.get_by_role("heading", name="模型解析", exact=True)).to_be_visible()
        self.screenshot(page, "home-1440", viewport=True)
        self.assertEqual(self.errors, [])

    def test_shared_theme_search_and_reading_return(self):
        page = self.page()
        atlas, data = self.open_atlas(page)
        self.reset(atlas)
        theme = next(
            node for node in data["nodes"]
            if node["kind"] == "shared" and node.get("stageKey") == "attention"
        )
        self.node(atlas, theme["id"]).click()
        self.after_frame(atlas)
        expect(atlas).to_have_attribute("data-selected", theme["id"])
        expect(atlas.locator("[data-rt-title]")).to_have_text(theme["title"])
        self.assertEqual(len(atlas.get_attribute("data-expanded-stages").split()), 2)
        relation_text = atlas.locator("[data-rt-relations]").inner_text()
        for edge in data["edges"]:
            if edge["type"] == "bridge" and theme["id"] in (edge["source"], edge["target"]):
                self.assertIn(edge["reason"], relation_text)
        self.screenshot(page, "theme-1440")
        self.zoom_to_topics(atlas)
        self.assert_topics_follow_selection(atlas, data)
        self.assert_card_text(atlas)

        topic = next(
            node for node in data["nodes"]
            if node["kind"] == "topic" and (node.get("href") or "").startswith("/portal/dist/")
        )
        search = atlas.locator("[data-rt-search]")
        search.fill(topic["title"])
        results = atlas.locator("[data-rt-results]")
        expect(results).to_be_visible()
        results.locator(f'[data-rt-search-target="{topic["id"]}"]').click()
        self.after_frame(atlas)
        expect(atlas).to_have_attribute("data-selected", topic["id"])
        expect(atlas.locator("[data-rt-title]")).to_have_text(topic["title"])
        self.assert_topics_follow_selection(atlas, data)
        camera = self.camera(atlas)
        link = atlas.locator("[data-rt-open]")
        expect(link).to_be_visible()
        self.assertEqual(urlsplit(link.get_attribute("href")).path, urlsplit(topic["href"]).path)
        if link.get_attribute("target") == "_blank":
            with page.expect_popup() as opened:
                link.click()
            lesson = opened.value
            lesson.wait_for_load_state("domcontentloaded")
            expect(lesson.locator("h1").first).to_be_visible()
            lesson.close()
        else:
            link.click()
            expect(page).to_have_url(self.base + topic["href"])
            expect(page.locator("h1").first).to_be_visible()
            page.go_back()
            atlas = page.locator("[data-rt]")
            expect(atlas).to_have_attribute("data-rt-ready", "true")
        expect(atlas).to_have_attribute("data-selected", topic["id"])
        returned = self.camera(atlas)
        self.assertAlmostEqual(returned["z"], camera["z"], places=3)
        self.assertAlmostEqual(returned["x"], camera["x"], delta=2)
        self.assertAlmostEqual(returned["y"], camera["y"], delta=2)
        atlas.locator("[data-rt-viewport]").focus()
        page.keyboard.press("Escape")
        expect(atlas.locator("[data-rt-inspector]")).not_to_be_visible()
        self.no_overflow(page)
        self.assertEqual(self.errors, [])

    def test_pointer_touch_and_small_screen(self):
        page = self.page()
        atlas, _ = self.open_atlas(page)
        self.reset(atlas)
        viewport = atlas.locator("[data-rt-viewport]")
        viewport.scroll_into_view_if_needed()
        box = viewport.bounding_box()
        # 缩放锚在指针下的那张框上：框心在缩放前后都留在指针下。
        target = self.node(atlas, "stage-wan-encode")
        target_box = target.bounding_box()
        anchor = {"x": target_box["x"] + target_box["width"] / 2, "y": target_box["y"] + target_box["height"] / 2}
        before = self.camera(atlas)
        page.mouse.move(anchor["x"], anchor["y"])
        page.mouse.wheel(0, -180)
        page.wait_for_function(
            "z => Number(document.querySelector('[data-rt]').dataset.cameraScale) > z", arg=before["z"]
        )
        self.after_frame(atlas)
        after = self.camera(atlas)
        self.assertGreater(after["z"], before["z"])
        moved = target.bounding_box()
        self.assertAlmostEqual(moved["x"] + moved["width"] / 2, anchor["x"], delta=2)
        self.assertAlmostEqual(moved["y"] + moved["height"] / 2, anchor["y"], delta=2)
        page.mouse.move(box["x"] + 12, box["y"] + 12)
        page.mouse.down()
        page.mouse.move(box["x"] + 84, box["y"] + 52, steps=5)
        page.mouse.up()
        panned = self.camera(atlas)
        self.assertGreater(abs(panned["x"] - after["x"]), 20)
        expect(atlas).to_have_attribute("data-selection-kind", "none")
        viewport.focus()
        page.keyboard.press("Home")
        expect(atlas).to_have_attribute("data-detail", "overview")

        mobile = self.page(390, 844)
        atlas, data = self.open_atlas(mobile)
        mobile.evaluate("""() => {
          window.__atlasTouchTrace = [];
          for (const type of ['pointerdown', 'pointerup', 'pointercancel',
              'lostpointercapture', 'click', 'dblclick']) {
            document.addEventListener(type, event => {
              const root = document.querySelector('[data-rt]');
              const target = event.target.closest('[data-node-id], [data-rt-act], [data-rt-viewport]');
              if (!target) return;
              const entry = {type, pointerId: event.pointerId, pointerType: event.pointerType,
                detail: event.detail, x: event.clientX, y: event.clientY,
                target: target.dataset.nodeId || target.dataset.rtAct || 'viewport'};
              window.__atlasTouchTrace.push(entry);
              if (window.__atlasTouchTrace.length > 90) window.__atlasTouchTrace.shift();
              setTimeout(() => Object.assign(entry, {prevented: event.defaultPrevented,
                dragging: root.dataset.dragging, selected: root.dataset.selected,
                inspector: root.dataset.inspector}), 0);
            }, true);
          }
        }""")
        self.reset(atlas)
        self.no_overflow(mobile)
        self.assert_overview_floor(atlas)
        self.assert_card_text(atlas)
        viewport = atlas.locator("[data-rt-viewport]")
        viewport.scroll_into_view_if_needed()
        box = viewport.bounding_box()
        cy = max(box["y"], 0) + min(box["height"], 844 - max(box["y"], 0)) * 0.55
        cx = box["x"] + box["width"] / 2
        touch = mobile.context.new_cdp_session(mobile)
        before = self.camera(atlas)
        # Browser-generated touch input exercises pointer capture and gesture
        # cancellation, which dispatching JavaScript events would not verify.
        touch.send("Input.dispatchTouchEvent", {
            "type": "touchStart", "touchPoints": [
                {"id": 0, "x": cx - 24, "y": cy}, {"id": 1, "x": cx + 24, "y": cy}
            ]
        })
        touch.send("Input.dispatchTouchEvent", {
            "type": "touchMove", "touchPoints": [
                {"id": 0, "x": cx - 72, "y": cy}, {"id": 1, "x": cx + 72, "y": cy}
            ]
        })
        touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        mobile.wait_for_function(
            "z => Number(document.querySelector('[data-rt]').dataset.cameraScale) > z", arg=before["z"]
        )
        pinched = self.camera(atlas)
        self.assert_finite_camera(pinched)
        touch.send("Input.dispatchTouchEvent", {
            "type": "touchStart", "touchPoints": [{"id": 0, "x": cx, "y": cy}]
        })
        touch.send("Input.dispatchTouchEvent", {
            "type": "touchMove", "touchPoints": [{"id": 0, "x": cx + 35, "y": cy + 28}]
        })
        touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        mobile.wait_for_function(
            "x => Math.abs(Number(document.querySelector('[data-rt]').dataset.cameraX) - x) > 10", arg=pinched["x"]
        )
        expect(atlas).to_have_attribute("data-selection-kind", "none")
        self.reset(atlas)
        theme = next(node for node in data["nodes"] if node["kind"] == "shared")
        self.node(atlas, theme["id"]).tap()
        self.after_frame(atlas)
        try:
            expect(atlas.locator("[data-rt-inspector]")).to_be_visible()
        except AssertionError:
            print("ATLAS_TOUCH_DIAGNOSTIC " + json.dumps(mobile.evaluate("""() => ({
              events: window.__atlasTouchTrace,
              state: {...document.querySelector('[data-rt]').dataset}
            })"""), ensure_ascii=False))
            raise
        print("ATLAS_TOUCH_EVENTS " + json.dumps(
            mobile.evaluate("window.__atlasTouchTrace.slice(-8)"), ensure_ascii=False))
        self.assertEqual(len(atlas.get_attribute("data-expanded-stages").split()), 2)
        self.no_overflow(mobile)
        inspector = atlas.locator("[data-rt-inspector]").bounding_box()
        self.assertGreaterEqual(inspector["x"], -1)
        self.assertLessEqual(inspector["x"] + inspector["width"], 391)
        self.screenshot(mobile, "theme-390")
        self.zoom_to_topics(atlas)
        self.assert_topics_follow_selection(atlas, data)
        atlas.locator('[data-rt-act="close"]').tap()
        expect(atlas.locator("[data-rt-inspector]")).not_to_be_visible()
        self.reset(atlas)
        self.screenshot(mobile, "overview-390")
        narrow = self.page(360, 844)
        narrow_atlas, _ = self.open_atlas(narrow)
        self.reset(narrow_atlas)
        self.assert_overview_floor(narrow_atlas)
        self.assert_card_text(narrow_atlas)
        self.no_overflow(narrow)
        self.screenshot(narrow, "overview-360")
        self.assertEqual(self.errors, [])

    def test_directory_without_javascript(self):
        page = self.page(390, 844, javascript=False)
        response = page.goto(self.base + ATLAS_PATH)
        self.assertTrue(response.ok)
        index = page.locator('.rt-reading-index')
        index.locator(':scope > summary').click()
        link = index.locator('a[href^="/portal/dist/questions/"]').first
        expect(link).to_be_visible()
        href = link.get_attribute('href')
        self.no_overflow(page)
        link.click()
        expect(page).to_have_url(self.base + href)
        expect(page.locator('h1').first).to_be_visible()


if __name__ == "__main__":
    unittest.main(verbosity=2)
