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
        self.documents = {}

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
        self.documents[page] = []
        page.on("request", lambda req: self.documents[page].append(req.url) if req.is_navigation_request() else None)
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

    def test_idle_runtime_and_online_recovery(self):
        page = self.page()
        page.add_init_script("""{
          const watch = new MutationObserver(() => {
            if (document.querySelector('[data-rt-ready=true]')) {
              performance.mark('atlas-ready');
              requestAnimationFrame(() => performance.mark('atlas-first-frame'));
              watch.disconnect();
            }
          });
          watch.observe(document, {subtree:true, attributes:true, attributeFilter:['data-rt-ready']});
        }""")
        tries = []
        def lab(route):
            tries.append(route.request.url)
            if len(tries) == 1:
                route.abort("connectionreset")
            else:
                route.continue_()
        page.route("**/runtime/micro-graph.js*", lab)
        root, _ = self.open_atlas(page)
        page.wait_for_function("performance.getEntriesByType('resource').some(e => e.name.includes('micro-graph.js?atlas-retry='))")
        self.assertEqual(len(set(tries)), 2)
        self.assertEqual(len(tries), 2)
        page.wait_for_function("performance.getEntriesByType('resource').filter(e=>e.name.includes('/runtime/')).length>=4")
        warm = page.evaluate("""() => {
          const first = performance.getEntriesByName('atlas-first-frame')[0].startTime;
          return performance.getEntriesByType('resource').filter(e => e.name.includes('/runtime/'))
            .map(e=>[e.name.split('/').pop().split('?')[0], e.startTime >= first]);
        }""")
        self.assertCountEqual([row[0] for row in warm], ['micro-graph.js'] * 2 + ['atlas-readings.js','atlas-workbench.js'])
        self.assertTrue(all(row[1] for row in warm), warm)
        self.node(root, "model-h3").click()
        flow = root.locator("[data-rt-flow]")
        flow.locator("[data-run]").click()
        expect(flow.locator("[data-feedback]")).to_contain_text("已比较")
        flow.locator("[data-flow-exit]").click()
        self.node(root, "model-wan").click()
        flow.locator("[data-run]").click()
        expect(flow.locator("[data-feedback]")).to_contain_text("已比较")
        self.assertEqual(len(tries), 2)
        self.assertFalse(self.errors)

    def test_inflight_experiment_survives_drop_and_offline(self):
        page = self.page()
        requests = []
        def failure(route):
            requests.append(route.request.url)
            if len(requests) == 1:
                route.fulfill(status=503, body="temporarily unavailable")
            else:
                route.continue_()
        page.route("**/runtime/micro-graph.js*", failure)
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=projection&op=q&level=ops&step=3&layer=21")
        run = root.locator("[data-run]")
        expect(run).to_be_visible()
        page.context.set_offline(True)
        run.click()
        expect(root.locator("[data-feedback]")).to_contain_text("网络已断开", timeout=5500)
        page.context.set_offline(False)
        expect(root.locator("[data-feedback]")).to_contain_text("已比较", timeout=10000)
        self.assertEqual(len(requests), len(set(requests)))
        self.assertGreaterEqual(len(requests), 2)
        self.assertIn("layer=21", page.url)
        self.assertEqual(len(self.documents[page]), 1)
        self.assertFalse(self.errors)

    def test_workbench_recovers_on_same_address(self):
        page = self.page()
        calls = []
        def first(route):
            calls.append(route.request.url)
            if len(calls) == 1:
                route.abort("failed")
            else:
                route.continue_()
        page.route("**/runtime/atlas-workbench.js*", first)
        root,_=self.open_atlas(page,ATLAS_PATH+"?model=wan&math=mass&op=prob&level=ops&step=2&layer=13")
        expect(root.locator("[data-op=prob]")).to_have_attribute("aria-pressed","true",timeout=10000)
        self.assertIn("layer=13",page.url)
        self.assertEqual(len(set(calls)),2)
        self.assertFalse(self.errors)

    def test_full_lecture_scroll_and_reverse_selection(self):
        page = self.page(1540, 1000)
        requests = []
        page.on("request", lambda r: requests.append(r.url) if "/atlas-books/" in r.url else None)
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=mass&op=prob&step=3&layer=21&level=ops")
        flow = root.locator("[data-rt-flow]")
        reader = flow.locator("[data-folio]")
        expect(flow.locator("[data-read-full]")).to_be_visible()
        self.assertEqual(requests, [])
        flow.locator("[data-read-full]").click()
        expect(reader).to_have_attribute("data-volume-id", "05B_H3_SINGLE_STREAM")
        article = reader.locator("article").element_handle()
        guide = flow.locator("[data-operation-reading]").element_handle()
        for line, op in [(51, "context"), (56, "prob"), (76, "gate")]:
            row = reader.locator(f'[data-paragraph="{line}"]')
            row.evaluate("""el => {
                const s = el.closest('[data-book-scroll]');
                s.scrollTop += el.getBoundingClientRect().top - s.getBoundingClientRect().top
                    - Math.min(116,s.clientHeight * .25) + 4;
            }""")
            expect(row).to_have_attribute("aria-current", "step")
            expect(reader).to_have_attribute("data-book-focus", op)
            expect(flow.locator(f'[data-live=true] [data-op="{op}"]')).to_have_attribute("aria-pressed", "true")
            if line == 56:
                expect(row.locator("math")).to_have_count(1)
                self.assertTrue(row.evaluate("e => e.scrollWidth <= e.clientWidth + 1"))
                for wire, side in [("scaled/prob", "input"), ("prob/context", "output")]:
                    link = flow.locator(f'[data-live=true] [data-wire="{wire}"]')
                    expect(link).to_have_attribute("data-reading-edge", side)
                    expect(link.locator("[data-tracing]")).to_have_count(1)
                expect(reader.locator("[data-read-hop=context]")).to_be_visible()
                self.screenshot(page, "h3-lecture-group-mass")
        reader.locator("[data-chapter-index]").select_option("41")
        for op, line in [("scores", "43"), ("context", "51")]:
            flow.locator(f"[data-op={op}]").click()
            expect(reader).to_have_attribute("data-book-line", line)
            expect(reader.locator("[aria-current=step]")).to_be_in_viewport()
            self.assertIn("at=" + line, page.url)
            self.assertTrue(article.evaluate("a => a.isConnected"))
            self.assertTrue(guide.evaluate("a => a.isConnected"))
        self.assertIn("layer=21", page.url)
        self.assertIn("step=3", page.url)
        self.assertEqual(len(requests), 1)
        self.assertEqual(len(self.documents[page]), 1)
        page.reload()
        expect(reader).to_have_attribute("data-book-line", "51")
        expect(reader).to_have_attribute("data-book-focus", "context")
        reader.locator("[data-read-hop=prob]").click()
        expect(reader).to_have_attribute("data-book-op", "prob")
        reader.locator("[data-read-hop=context]").click()
        expect(reader).to_have_attribute("data-book-focus", "context")
        other = reader.locator("[data-more-hops][data-edge-side=input]")
        peer = other.locator("option").nth(1).get_attribute("value")
        other.select_option(peer)
        expect(reader).to_have_attribute("data-book-focus", peer)
        expect(flow.locator(f"[data-op={peer}]")).to_have_attribute("aria-pressed", "true")
        reader.locator("[data-book-lab]").click()
        expect(reader).to_be_hidden()
        self.assertNotIn("book=", page.url)
        expect(root.locator("[data-run]")).to_be_in_viewport()
        self.assertFalse(self.errors)

    def test_full_lecture_equation_rows_and_boundary_restore(self):
        page = self.page()
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=wan&math=mass&op=prob&step=3&layer=21&level=ops"
                                  "&book=07A_WAN_WHOLE_MODEL&at=21")
        flow = root.locator("[data-rt-flow]")
        reader = flow.locator("[data-folio]")
        for line, op in [(21, "conditioned"), (26, "afterSelf"), (29, "afterCross"),
                         (32, "affine"), (35, "afterFFN")]:
            if line != 21:
                reader.locator("[data-book-next]").click()
            expect(reader).to_have_attribute("data-book-line", str(line))
            expect(reader).to_have_attribute("data-book-focus", op)
            expect(reader.locator("[aria-current=step] .katex-display")).to_have_count(1)
            expect(flow.locator(f"[data-op={op}]")).to_have_attribute("aria-pressed", "true")
        self.screenshot(page, "wan-lecture-residual")
        for line, op in [(236, "tokenize"), (272, "rgb"), (26, "afterSelf")]:
            reader.locator(f'[data-paragraph="{line}"]').evaluate("e=>e.click()")
            expect(reader).to_have_attribute("data-book-focus", op)
            expect(flow.locator(f"[data-op={op}]")).to_have_attribute("aria-pressed", "true")
        self.assertIn("layer=21", page.url)
        self.assertIn("step=3", page.url)
        self.assertFalse(self.errors)

    def test_full_lecture_landscape_topic_pause_and_chapters(self):
        page = self.page(932, 460)
        root, data = self.open_atlas(page)
        self.reset(root)
        topic = next(n for n in data["nodes"] if n["kind"] == "topic" and
                     any(s.get("lecture") == "04_SELF_ATTENTION_LAB" for s in n["sources"]))
        root.locator("[data-rt-search]").fill(topic["title"])
        root.locator('[data-rt-search-target="' + topic["id"] + '"]').click()
        note = root.locator("[data-rt-reading]")
        expect(note.locator("[data-read-heading]")).to_be_visible()
        if note.get_attribute("data-reading") != "04_SELF_ATTENTION_LAB":
            note.locator("[data-read-book]").select_option("04_SELF_ATTENTION_LAB")
        for _ in range(2):
            note.locator("[data-read-next]").click()
        note.locator("[data-read-full]").first.click()
        reader = root.locator("[data-folio]")
        expect(reader).to_have_attribute("data-volume-id", "04_SELF_ATTENTION_LAB")
        self.assertIn(int(reader.get_attribute("data-book-line")), range(77,91))
        reader.locator("[data-volume]").select_option("atlas-mass")
        expect(reader).to_have_attribute("data-book-focus", "prob")
        reader.locator("[data-book-sync]").click()
        reader.locator("[data-chapter-index]").select_option("15")
        expect(reader).to_have_attribute("data-book-line", "15")
        expect(reader).to_have_attribute("data-book-op", "scores")
        expect(reader).to_have_attribute("data-book-focus", "prob")
        reader.locator("[data-book-sync]").click()
        expect(reader).to_have_attribute("data-book-focus", "scores")
        self.assertTrue(reader.evaluate("e=>e.scrollWidth<=e.clientWidth+1"))
        expect(reader.locator("[aria-current=step]")).to_be_in_viewport()
        self.screenshot(page, "proof-reading-landscape", viewport=True)
        reader.locator("[data-book-home]").click()
        expect(reader).to_have_attribute("data-book-line", "1")
        expect(reader.locator("[data-book-prev]")).to_be_disabled()
        reader.locator("[data-book-close]").click()
        root.locator("[data-flow-exit]").click()
        expect(note).to_have_attribute("data-page", "2")
        self.assertEqual(len(self.documents[page]), 1)
        self.assertFalse(self.errors)

    def test_full_lecture_retry_and_late_response(self):
        page = self.page()
        requests, held = [], []
        def unavailable(route):
            requests.append(route.request.url)
            if len(requests) == 1:
                route.fulfill(status=503, body="temporary")
            else:
                route.continue_()
        page.route("**/runtime/atlas-books/05B_H3_SINGLE_STREAM.json*", unavailable)
        page.route("**/runtime/atlas-books/05C_H3_SPARSE_ROPE_TRANSFER.json*", held.append)
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=mass&op=prob&step=3&layer=21&level=ops"
                                  "&book=05B_H3_SINGLE_STREAM&at=56")
        reader = root.locator("[data-folio]")
        expect(reader).to_have_attribute("data-book-line", "56", timeout=11000)
        self.assertEqual(len(requests), 2)
        self.assertIn("atlas-retry=1", requests[1])
        with page.expect_request("**/runtime/atlas-books/05C_H3_SPARSE_ROPE_TRANSFER.json*"):
            reader.locator("[data-volume]").select_option("05C_H3_SPARSE_ROPE_TRANSFER")
        expect(reader).to_have_attribute("aria-busy", "true")
        reader.locator("[data-volume]").select_option("atlas-mass")
        expect(reader).to_have_attribute("data-volume-id", "atlas-mass")
        with page.expect_response("**/runtime/atlas-books/05C_H3_SPARSE_ROPE_TRANSFER.json*") as response:
            held[0].continue_()
        response.value.finished()
        page.evaluate("() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
        expect(reader).to_have_attribute("data-volume-id", "atlas-mass")
        reader.locator("[data-volume]").select_option("05B_H3_SINGLE_STREAM")
        expect(reader).to_have_attribute("data-book-line", "56")
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(self.documents[page]), 1)
        self.assertFalse(self.errors)

    def test_full_lecture_links_keep_chapter_and_return_across_models(self):
        page = self.page()
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=mass&op=prob&step=3&layer=21&level=ops"
                                  "&book=05B_H3_SINGLE_STREAM&at=56")
        reader = root.locator("[data-folio]")
        expect(reader).to_have_attribute("data-book-line", "56")
        expect(reader.locator("[data-book-back]")).to_be_hidden()
        reader.locator('[data-volume-link="04_SELF_ATTENTION"]').first.evaluate("a=>a.click()")
        expect(reader).to_have_attribute("data-volume-id", "04_SELF_ATTENTION")
        self.assertIn("model=wan", page.url)
        reader.locator("[data-book-back]").click()
        expect(reader).to_have_attribute("data-volume-id", "05B_H3_SINGLE_STREAM")
        expect(reader).to_have_attribute("data-book-line", "56")
        for fragment in ("model=h3", "layer=21", "step=3", "op=prob"):
            self.assertIn(fragment, page.url)
        reader.locator("[data-volume]").select_option("05F_H3_NATIVE_GEOMETRY_AND_LAYOUT")
        expect(reader).to_have_attribute("data-volume-id", "05F_H3_NATIVE_GEOMETRY_AND_LAYOUT")
        reader.locator('[data-volume-link="05G_H3_EXECUTION_MECHANISM_REVIEW"][href*="#"]').first.evaluate("a=>a.click()")
        expect(reader).to_have_attribute("data-volume-id", "05G_H3_EXECUTION_MECHANISM_REVIEW")
        expect(reader).to_have_attribute("data-book-line", "270")
        expect(reader.locator("[aria-current=step]")).to_contain_text("原生网格")
        reader.locator("[data-book-back]").click()
        expect(reader).to_have_attribute("data-volume-id", "05F_H3_NATIVE_GEOMETRY_AND_LAYOUT")
        reader.locator("[data-book-back]").click()
        expect(reader).to_have_attribute("data-book-line", "56")
        self.assertEqual(len(self.documents[page]), 1)
        self.assertFalse(self.errors)

    def test_full_lecture_toolbar_starts_at_the_selected_bubble(self):
        page = self.page()
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=projection&op=q&step=3&layer=21&level=ops")
        flow = root.locator("[data-rt-flow]")
        reader = flow.locator("[data-folio]")
        expect(flow.locator("[data-operation-reading]")).to_be_visible()
        flow.locator("[data-open-volume]").click()
        expect(reader).to_have_attribute("data-book-op", "q")
        expect(reader).to_have_attribute("data-book-focus", "q")
        expect(flow.locator("[data-op=q]")).to_have_attribute("aria-pressed", "true")
        reader.locator("[data-volume]").select_option("05B_H3_SINGLE_STREAM")
        expect(reader).to_have_attribute("data-volume-id", "05B_H3_SINGLE_STREAM")
        reader.locator('[data-paragraph="56"]').evaluate("e=>e.click()")
        reader.locator("[data-book-close]").click()
        flow.locator("[data-open-volume]").click()
        expect(reader).to_have_attribute("data-volume-id", "05B_H3_SINGLE_STREAM")
        expect(reader).to_have_attribute("data-book-line", "56")
        expect(reader.locator("[aria-current=step]")).to_be_in_viewport()
        self.assertFalse(self.errors)

    def test_reading_follows_topic_and_operation_without_navigation(self):
        page = self.page()
        root, data = self.open_atlas(page)
        self.reset(root)
        topic = next(n for n in data["nodes"] if n["kind"] == "topic" and
                     any(s.get("lecture") == "04_SELF_ATTENTION_LAB" for s in n["sources"]))
        root.locator("[data-rt-search]").fill(topic["title"])
        root.locator('[data-rt-search-target="' + topic["id"] + '"]').click()
        note = root.locator("[data-rt-reading]")
        expect(note.locator("[data-read-heading]")).to_be_visible()
        if note.get_attribute("data-reading") != "04_SELF_ATTENTION_LAB":
            note.locator("[data-read-book]").select_option("04_SELF_ATTENTION_LAB")
        expect(note.locator("[data-read-prev]")).to_be_disabled()
        for _ in range(2):
            note.locator("[data-read-next]").click()
        expect(note.locator("[data-read-heading]")).to_contain_text("牵动整行")
        self.assertTrue(note.locator("[data-read-source]").get_attribute("href").endswith(".md#L77-L90"))
        expect(note.locator("[data-read-formula]")).to_contain_text("exp")
        self.screenshot(page, "root-lesson")
        note.locator("[data-read-op]").click()
        flow = root.locator("[data-rt-flow]")
        expect(flow.locator("[data-op=prob]")).to_have_attribute("aria-pressed", "true")
        card = flow.locator("[data-operation-reading]")
        expect(card).to_have_attribute("data-reading", "04_SELF_ATTENTION_LAB")
        expect(card).to_have_attribute("data-page", "2")
        self.screenshot(page, "operation-lesson")
        card.locator("[data-read-prev]").click()
        card.locator("[data-read-op]").click()
        expect(flow.locator("[data-op=qrope]")).to_have_attribute("aria-pressed", "true")
        expect(card.locator("[data-read-heading]")).to_contain_text("复算")
        flow.locator("[data-op=k]").click()
        expect(card).to_have_attribute("data-reading", "04_SELF_ATTENTION")
        flow.locator("[data-op=prob]").click()
        expect(card).to_have_attribute("data-reading", "04_SELF_ATTENTION_LAB")
        expect(card).to_have_attribute("data-page", "1")
        flow.locator("[data-flow-exit]").click()
        expect(note).to_have_attribute("data-page", "2")
        self.assertEqual(len(self.documents[page]), 1)
        self.assertFalse(self.errors)

    def test_reading_retry_keeps_latest_selection(self):
        page = self.page(932, 460)
        seen = []
        def notes(route):
            seen.append(route.request.url)
            if len(seen) == 1:
                route.fulfill(status=503, body="temporary")
            else:
                route.continue_()
        page.route("**/runtime/atlas-readings.js*", notes)
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=projection&op=q&level=ops&step=3&layer=21")
        root.locator("[data-op=prob]").click()
        card = root.locator("[data-operation-reading]")
        expect(card).to_have_attribute("data-reading", "05B_H3_SINGLE_STREAM", timeout=10000)
        expect(card.locator("[data-read-heading]")).to_contain_text("删掉视频键")
        expect(card.locator("[data-read-book]")).to_be_visible()
        card.locator("[data-read-book]").select_option("05C_H3_SPARSE_ROPE_TRANSFER")
        expect(card.locator("[data-read-heading]")).to_contain_text("两种来源")
        self.assertTrue(card.evaluate("el => el.scrollWidth <= el.clientWidth+1"))
        self.assertEqual(len(set(seen)), 2)
        self.assertIn("layer=21", page.url)
        root.locator("[data-read-jump]").click()
        expect(card).to_be_focused()
        expect(card.locator("[data-read-body]")).to_be_in_viewport(ratio=.9)
        self.screenshot(page, "h3-lesson-landscape", viewport=True)
        root.locator("[data-lab-jump]").click()
        expect(root.locator("[data-run]")).to_be_in_viewport()
        self.assertFalse(self.errors)

    def test_runtime_retry_exhaustion_keeps_controls_and_selection(self):
        page = self.page()
        seen = []
        def fail(route):
            seen.append(route.request.url)
            if len(seen) <= 4:
                route.fulfill(status=503, body="temporary")
            else:
                route.continue_()
        page.route("**/runtime/micro-graph.js*", fail)
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=wan&math=projection&op=q&level=ops&step=2&layer=14")
        flow = root.locator("[data-rt-flow]")
        flow.locator("[data-edit]").select_option("rope")
        run = flow.locator("[data-run]")
        run.click()
        expect(flow.locator("[data-feedback]")).to_contain_text("选择已保留", timeout=12500)
        self.assertEqual(len(set(seen)), 4)
        expect(run).to_be_enabled()
        expect(flow.locator("[data-edit]")).to_have_value("rope")
        run.click()
        expect(flow.locator("[data-feedback]")).to_contain_text("已比较")
        self.assertEqual(len(set(seen)), 5)
        self.assertIn("layer=14", page.url)
        self.assertEqual(len(self.documents[page]), 1)
        self.assertFalse(self.errors)

    def test_stalled_preload_and_late_response_cannot_replace_result(self):
        page = self.page()
        page.clock.install(time=1710601000)
        page.clock.pause_at(1710601005)
        waiting = []
        def hang(route):
            if not waiting:
                waiting.append(route)
            else:
                route.continue_()
        page.route("**/runtime/micro-graph.js*", hang)
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=projection&op=q&level=ops")
        run = root.locator("[data-run]")
        expect(run).to_be_enabled()
        with page.expect_request("**/runtime/micro-graph.js"):
            run.evaluate("el=>el.click()")
        page.clock.fast_forward(45100)
        status = root.locator("[data-feedback]")
        expect(status).to_contain_text("即将自动重试")
        page.clock.fast_forward(700)
        expect(status).to_contain_text("已比较")
        result = status.inner_text()
        waiting[0].fulfill(status=200, content_type='text/javascript', body="export const core = null")
        page.clock.run_for(100)
        expect(status).to_have_text(result)
        run.evaluate("el=>el.click()")
        expect(status).to_contain_text("已比较")
        self.assertEqual(len(self.documents[page]), 1)
        self.assertFalse(self.errors)

    def test_supplementary_derivation_retries_in_the_same_panel(self):
        page = self.page()
        attempts = []
        def serve(route):
            attempts.append(route.request.url)
            if len(attempts) == 1:
                route.fulfill(status=503, body='temporarily unavailable')
            else:
                route.continue_()
        page.route("**/questions/**", serve)
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=projection&op=q&level=ops")
        body = root.locator("[data-structure] [data-article]")
        root.locator("[data-structure] [data-essay]").click()
        expect(body).to_have_attribute("data-loaded", "projection")
        self.assertEqual(len(set(attempts)), 2)
        self.assertGreater(body.locator(".katex").count(), 0)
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
        page.wait_for_function("performance.getEntriesByType('resource').some(e=>e.name.endsWith('runtime/micro-graph.js'))")
        expect(flow.locator('[data-readout]')).to_be_empty()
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
        self.assertEqual(len(svgs), 4)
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
        for _ in range(5):
            page.mouse.wheel(0, 100)
        page.keyboard.up("Control")
        expect(canvas).to_have_attribute("data-level", "continuity")
        flow.locator("[data-fit]").click()
        expect(canvas).to_have_attribute("data-level", "ops")
        for svg in svgs:
            self.assertTrue(svg.evaluate("s=>s.isConnected"))
        expect(canvas.locator('svg[data-live=true]')).to_have_count(1)
        expect(canvas.locator('svg[data-live=false][aria-hidden=true][inert]')).to_have_count(3)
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

    def test_root_measurement_waits_for_workbench_exit(self):
        page = self.page()
        root, _ = self.open_atlas(page, ATLAS_PATH + '?model=h3&math=projection&op=q&level=source&timing=cuda')
        expect(root.locator('[data-time-strip]')).to_be_visible()
        # A cold deep link should not measure the invisible overview's
        # summary/body groups under the cursor. Give idle work a turn.
        page.evaluate("""()=>new Promise(resolve=>{
            if (window.requestIdleCallback) requestIdleCallback(()=>resolve(),{timeout:600});
            else setTimeout(resolve,100);
        })""")
        self.assertFalse(root.get_attribute('data-rt-fits'))
        self.assertFalse(root.get_attribute('data-rt-intro'))
        expect(root.locator('.rt-measure')).to_have_count(0)
        self.assertFalse(page.evaluate("Object.keys(localStorage).some(k=>k.startsWith('rt-fits-'))"))
        root.locator('[data-flow-exit]').click()
        expect(root).to_have_attribute('data-rt-fits', 'true', timeout=15000)
        expect(root.locator('.rt-measure > *')).to_have_count(0)
        self.assert_finite_camera(self.camera(root))
        self.assertTrue(page.evaluate("Object.keys(localStorage).some(k=>k.startsWith('rt-fits-'))"))
        self.assertFalse(self.errors)

    def test_overview_defers_hidden_titles_and_keeps_partial_body_measurements(self):
        page = self.page()
        page.add_init_script("""{
          window.idleTrials = [];
          window.originalIdle = window.requestIdleCallback;
          window.requestIdleCallback = fn => idleTrials.push(fn);
          window.advanceIdle = () => idleTrials.shift()({timeRemaining: () => 0});
        }""")
        root, _ = self.open_atlas(page)
        topics = root.locator('[data-rt-canvas] [data-kind=topic] .rt-node-title')
        self.assertTrue(topics.evaluate_all("els => els.length > 0 && els.every(e => !e.style.fontSize)"))
        expect(root.locator('[data-rt-canvas] .rt-body[data-fitted]')).to_have_count(0)
        expect(root.locator('[data-rt-canvas] .rt-edge-note')).to_have_count(0)
        page.evaluate("advanceIdle()")
        probe = root.locator('.rt-measure [data-layout="2"]').first.element_handle()
        self.node(root, "stage-wan-encode").click()
        expect(root.locator('[data-kind=topic][data-shown=true]').first).to_be_visible()
        self.assertTrue(topics.evaluate_all("els => els.every(e => parseFloat(e.style.fontSize) > 0)"))
        self.assertTrue(probe.evaluate("el=>el.isConnected"))
        page.evaluate("""() => {
          window.requestIdleCallback = window.originalIdle;
          idleTrials.splice(0).forEach(fn => fn({timeRemaining: () => 2}));
        }""")
        expect(root).to_have_attribute("data-rt-fits", "true", timeout=15000)
        self.assertFalse(probe.evaluate("el=>el.isConnected"))
        expect(root.locator('.rt-measure > *')).to_have_count(0)
        self.assert_card_text(root)
        self.assertFalse(self.errors)

    def test_incomplete_root_tier_pauses_and_resumes(self):
        page = self.page()
        # Force an idle turn to expire after its first trial. A workbench
        # visit must neither commit half a tier nor restart the whole job.
        page.add_init_script("""{
          window.idleTurns = [];
          window.restoreIdle = window.requestIdleCallback;
          window.requestIdleCallback = fn => idleTurns.push(fn);
          window.idleStep = () => idleTurns.shift()({timeRemaining: () => 0});
        }""")
        root, _ = self.open_atlas(page)
        page.evaluate("idleStep()")
        sample = root.locator('.rt-measure [data-layout="2"]').first.element_handle()
        self.assertFalse(root.get_attribute('data-rt-fits'))
        self.node(root, 'model-wan').click()
        expect(root.locator('[data-rt-flow] [data-op="q"]')).to_be_visible()
        # The atlas also schedules a single post-paint preload. Drain each
        # outstanding callback once. Neither may requeue a measurement.
        page.evaluate("idleTurns.splice(0).forEach(fn => fn({timeRemaining: () => 0}))")
        self.assertEqual(page.evaluate("idleTurns.length"), 0)
        self.assertTrue(sample.evaluate("e => e.isConnected"))
        self.assertFalse(root.get_attribute('data-rt-fits'))
        root.locator('[data-flow-exit]').click()
        self.assertTrue(sample.evaluate("""e => {
          window.requestIdleCallback = window.restoreIdle;
          idleStep();
          return e.isConnected;
        }"""))
        expect(root).to_have_attribute('data-rt-fits', 'true', timeout=15000)
        self.assertFalse(sample.evaluate("e => e.isConnected"))
        self.assert_card_text(root)
        self.assertFalse(self.errors)

    def test_overview_bookmarks_depth_and_zoom_round_trip(self):
        page = self.page()
        page.set_default_timeout(6400)
        root,_ = self.open_atlas(page, ATLAS_PATH+'?model=h3&level=stack&step=3&layer=21&math=projection&op=q')
        flow=root.locator('[data-rt-flow]')
        sheet=flow.locator('[data-drawing]')
        live=sheet.locator('[data-live=true]')
        sheet.evaluate('d=>d.scrollIntoView({block:"center"})')
        expect(sheet).to_have_attribute('data-level','stack')
        expect(flow.locator('[data-overview]')).to_have_attribute('aria-pressed','true')
        expect(live.locator('[data-stack-node=stack-self]')).to_have_attribute('aria-pressed','true')
        expect(live.locator('[data-stack-node=stack-parameters]')).to_contain_text('transformer_blocks.20')
        expect(live.locator('[data-bookmark]')).to_have_count(13)
        expect(live.locator('[data-stack-read]')).to_have_count(7)
        expect(live.locator('[data-leader][marker-end]')).to_have_count(0)
        self.screenshot(page, 'h3-stack-overview')
        ruler=sheet.locator('[data-stack-depth]')
        ruler.press('ArrowRight')
        expect(flow.locator('[data-layer]')).to_have_value('21')
        expect(ruler).to_be_focused()
        ruler.press('End')
        expect(live.locator('[data-stack-node=stack-parameters]')).to_contain_text('transformer_blocks.49')
        expect(live.locator('[data-stack-node=stack-write]')).to_contain_text('r[50]')
        self.assertIn('layer=50',page.url)
        # The dial remains one focusable control even with fifty addresses.
        point=ruler.evaluate("""e=>{
            const p=new DOMPoint(58+4*18,22).matrixTransform(e.getScreenCTM());
            return [p.x,p.y]}""")
        page.mouse.move(*point)
        expect(live.locator('[data-depth-caption]')).to_have_text('第 15 层')
        page.mouse.click(*point)
        expect(flow.locator('[data-layer]')).to_have_value('14')
        expect(flow.locator('[data-step]')).to_have_value('2')
        expect(ruler).to_have_attribute('aria-valuenow','15')
        expect(sheet).to_have_attribute('data-level','stack')
        self.assertIn('level=stack',page.url)
        with page.expect_download() as download:
            flow.locator('[data-svg]').click()
        svg=ElementTree.parse(download.value.path())
        meta=json.loads(svg.find('{*}metadata').text)
        self.assertEqual((meta['projection'],meta['parameterScope']),('stack','transformer_blocks.14'))
        self.assertEqual(len(meta['bookmarks']),13)
        self.assertIsNone(svg.find('.//*[@tabindex]'))
        self.assertIsNone(svg.find('.//*[@data-wire-hit]'))
        # Enter a genuine tap; the next fifty-layer label belongs to a
        # different stack and must not accidentally change the backbone.
        live.locator('[data-stack-node=stack-tap1]').click()
        expect(sheet).to_have_attribute('data-level','ops')
        expect(live.locator('[data-op=tap1]')).to_have_attribute('aria-pressed','true')
        expect(live.locator('[data-read="vision16/tap1"]')).to_have_count(1)
        expect(live.locator('[data-op=tap1]')).to_contain_text('视觉 17 → 图文 2')
        flow.locator('[data-overview]').click()
        expect(live.locator('[data-stack-node=stack-tap1]')).to_have_attribute('aria-pressed','true')
        live.locator('[data-stack-node=stack-take]').press('Enter')
        expect(live.locator('[data-op=lang49]')).to_have_attribute('aria-pressed','true')
        expect(live.locator('[data-read="lang49/condition"]')).to_have_count(1)
        expect(live.locator('[data-read="lang49/lang50"]')).to_have_count(1)
        expect(live.locator('[data-read="lang50/condition"]')).to_have_count(0)
        expect(live.locator('[data-op=lang3] [data-run-count]')).to_have_attribute('data-run-count','46')
        self.assertLess(live.locator('[data-op^=lang]').count(),11)
        self.screenshot(page,'h3-stack-readout')
        flow.locator('[data-light-wire="lang48/lang49"]').click()
        expect(live.locator('[data-op=lang48]')).to_have_attribute('data-sender','')
        expect(live.locator('[data-read="lang48/lang49"]')).to_have_attribute('data-transfer','')
        expect(live.locator('[data-op=lang3] [data-run-count]')).to_have_attribute('data-run-count','45')
        live.locator('[data-op=lang3]').click()
        picker=flow.locator('[data-repeat-dialog]')
        expect(picker).to_be_visible()
        picker.locator('[data-repeat-choice]').select_option('lang32')
        picker.locator('button[value=open]').click()
        expect(live.locator('[data-op=lang32]')).to_have_attribute('aria-pressed','true')
        self.assertIn('op=lang32',page.url)
        expect(live.locator('[data-op=lang3] [data-run-count]')).to_have_attribute('data-run-count','29')
        expect(live.locator('[data-op=lang33] [data-run-count]')).to_have_attribute('data-run-count','16')
        flow.locator('[data-overview]').click()
        live.locator('[data-stack-node=stack-last]').click()
        expect(flow.locator('[data-layer]')).to_have_value('49')
        expect(live.locator('[data-op=afterFFN]')).to_have_attribute('aria-pressed','true')
        self.assertFalse(self.errors)

    def test_wheel_zoom_panel_drag_and_retained_source_line(self):
        page=self.page()
        page.set_default_timeout(6500)
        root,_=self.open_atlas(page,ATLAS_PATH+'?model=h3&math=address&op=qrope&level=source&line=i10&step=3&layer=21')
        flow=root.locator('[data-rt-flow]')
        sheet=flow.locator('[data-drawing]')
        sheet.evaluate('d=>d.scrollIntoView({block:"center"})')
        live=sheet.locator('[data-live=true]')
        expect(live.locator('[data-instruction=i10]')).to_have_attribute('aria-pressed','true')
        for button,level in [('overview','stack'),('continuity','continuity'),('semantic','math'),
                             ('op-level','ops'),('inside','source')]:
            flow.locator('[data-'+button+']').click()
            expect(sheet).to_have_attribute('data-level',level)
            expect(live).to_have_count(1)
            expect(sheet.locator('[data-live=false] [tabindex="0"]')).to_have_count(0)
            expect(flow.locator('[data-layer]')).to_have_value('20')
            self.assertIn('op=qrope',page.url)
        expect(live.locator('[data-instruction=i10]')).to_have_attribute('aria-pressed','true')
        self.assertIn('line=i10',page.url)
        rect=sheet.bounding_box()
        x,y=rect['x']+rect['width']*.24, rect['y']+rect['height']*.6
        previous=sheet.evaluate('s=>s.scrollTop')
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x,y-120,steps=8)
        page.mouse.up()
        self.assertGreater(sheet.evaluate('s=>s.scrollTop'),previous+90)
        expect(live.locator('[data-instruction=i10]')).to_have_attribute('aria-pressed','true')
        for _ in range(22):
            page.mouse.wheel(0,120)
        expect(sheet).to_have_attribute('data-level','stack')
        expect(flow.locator('[data-fit]')).to_have_text('20%')
        # The pointer over the readout addresses the encoder, not the
        # selected joint-attention block. It can cross several levels.
        live.locator('[data-stack-node=stack-take]').hover()
        for _ in range(17):
            page.mouse.wheel(0,-120)
        expect(sheet).to_have_attribute('data-level','ops')
        expect(live.locator('[data-op=lang49]')).to_have_attribute('aria-pressed','true')
        flow.locator('[data-wheel-mode]').click()
        expect(flow.locator('[data-wheel-mode]')).to_have_attribute('aria-pressed','false')
        page.mouse.move(x,y)
        previous=sheet.evaluate('s=>s.scrollTop')
        page.mouse.wheel(0,200)
        page.wait_for_function("p=>document.querySelector('[data-drawing]').scrollTop>p",arg=previous)
        expect(sheet).to_have_attribute('data-level','ops')
        self.assertFalse(self.errors)

    def bloom_sheet(self, level):
        page = self.page()
        page.emulate_media(reduced_motion="no-preference")
        root, _ = self.open_atlas(page, ATLAS_PATH + f"?model=h3&math=projection&op=q&level={level}&step=3&layer=21")
        sheet = root.locator("[data-drawing]")
        expect(sheet).to_have_attribute("data-level", level)
        sheet.evaluate("d=>d.scrollIntoView({block:'center'})")
        page.clock.install(time=1710601000)
        page.clock.pause_at(1710601005)
        sheet.evaluate(Path(__file__).with_name("atlas-bloom-probe.js").read_text(encoding="utf-8"))
        return page, sheet

    def bloom_frames(self, page, pin, dy, limit=80):
        page.evaluate("([p,dy])=>bloomProbe.wheel(p,dy)", [pin,dy])
        frames=[]
        for _ in range(limit):
            # Sample every fourth frame over the longer transition.
            page.clock.run_for(64)
            frames.append(page.evaluate("p=>bloomProbe.frame(p)",pin))
            if len(frames)>=3 and not frames[-1]['moving']:
                break
        self.assertFalse(self.errors)
        return frames

    def test_wheel_detents_and_focus_transition(self):
        page,sheet=self.bloom_sheet("ops")
        pin=page.evaluate("()=>bloomProbe.point('[aria-pressed=true]',.57,.43)")
        def turn(delta):
            page.evaluate("""([p,dy])=>document.elementFromPoint(p.x,p.y).dispatchEvent(
              new WheelEvent('wheel',{clientX:p.x,clientY:p.y,deltaY:dy,bubbles:true,cancelable:true}))""",[pin,delta])
        for dy in (-900,-100,-100):
            turn(dy)
            page.clock.run_for(300)
            expect(sheet).to_have_attribute("data-level","ops")
            expect(sheet.locator(".af-bloom")).to_have_count(0)
        turn(-110)
        page.clock.run_for(850)
        bloom=sheet.locator(".af-bloom")
        self.assertTrue(bloom.locator("[data-emerging]").evaluate("el=>el.style.filter.startsWith('blur(')"))
        self.assertLess(page.evaluate("p=>bloomProbe.frame(p).error",pin),.65)
        page.clock.run_for(970)
        expect(sheet.locator(".af-paper[data-moving]")).to_have_count(1)
        page.clock.run_for(260)
        expect(sheet).to_have_attribute("data-level","source")
        expect(sheet.locator(".af-paper[data-moving],.af-bloom")).to_have_count(0)
        self.assertLess(page.evaluate("p=>bloomProbe.frame(p).error",pin),.65)
        self.assertFalse(self.errors)

    def test_bloom_fractional_anchor_and_clock_across_four_levels(self):
        page,sheet=self.bloom_sheet("math")
        pin=page.evaluate("()=>bloomProbe.point('[aria-pressed=true]',.712,.653)")
        title=page.evaluate("p=>bloomProbe.frame(p).lifetime",pin)
        self.assertTrue(title)
        frames=self.bloom_frames(page,pin,-77)
        expect(sheet.locator('[data-sprout=m-qkv]')).to_have_count(1)
        self.assertFalse(frames[-1]['moving'])
        self.assertEqual(frames[-1]['level'],'math')
        for dy,level in [(-86,'ops'),(-144,'source'),(720,'stack'),(-680,'source')]:
            part=self.bloom_frames(page,pin,dy)
            frames.extend(part)
            self.assertEqual(part[-1]['level'],level)
            self.assertFalse(part[-1]['moving'])
            if level=='stack':
                pairs=list(dict.fromkeys(f['pair'] for f in part if f.get('pair')))
                self.assertEqual(pairs,['ops/source','math/ops','continuity/math','stack/continuity'])
        for f in frames:
            self.assertLess(f['error'],.65,f)
            self.assertEqual(f['lifetime'],title)
            if 'axes' in f:
                self.assertEqual(f['axes'],1,f)
                self.assertEqual(f['marks'],sorted(set(f['marks'])),f)
            if f.get('pair'):
                self.assertEqual(f.get('opacity'),1,f)
        code=[f for f in frames if 'readError' in f]
        self.assertGreater(len(code),3)
        for f in code:
            self.assertLess(f['writeError'],.02,f)
            self.assertLess(f['readError'],.02,f)
        splits=[f for f in frames if f.get('pair')=='math/ops' and .1<f['phase']<.9]
        self.assertGreater(len(splits),6)
        self.assertEqual({(f['parent'],f['child']) for f in splits},{('m-qkv','q')})
        self.assertTrue(any(set(f['branches'])=={'conditioned/q','conditioned/k'} for f in splits))
        periods={(f.get('birth'),f.get('last')) for f in frames if f.get('pair')}
        self.assertEqual(len(periods),1)
        self.assertTrue(all(next(iter(periods))))
        expect(sheet.locator('.af-bloom')).to_have_count(0)
        expect(sheet.locator('[data-live=true]')).to_have_count(1)
        expect(sheet.locator('[data-live=false] [tabindex="0"]')).to_have_count(0)

    def test_bloom_label_width_and_inactive_projections(self):
        page,sheet=self.bloom_sheet('ops')
        pin=page.evaluate("()=>bloomProbe.point('[aria-pressed=true]',.41,.61)")
        page.evaluate("()=>document.fonts.ready")
        def labels():
            return sheet.evaluate("""d=>{
                const g=d.querySelector('[data-live=true]');
                const texts=[...g.querySelectorAll('[data-op] > text')];
                return {
                    scale:g.getScreenCTM().a,
                    mode:getComputedStyle(texts[0]).textRendering.toLowerCase(),
                    widths:texts.map(el=>el.getBoundingClientRect().width/el.getScreenCTM().a)
                };
            }""")
        initial=labels()
        self.assertEqual(initial['mode'],'geometricprecision')
        self.assertGreater(len(initial['widths']),10)
        for dy in [42,-84,42]:
            self.bloom_frames(page,pin,dy)
            reading=labels()
            self.assertEqual(len(initial['widths']),len(reading['widths']))
            for a,b in zip(initial['widths'],reading['widths']):
                self.assertAlmostEqual(a,b,delta=.02)
            if dy<0:
                self.assertGreater(reading['scale'],initial['scale'])
        for dy in [-170,280,490,-520]:
            self.bloom_frames(page,pin,dy)
            self.assertTrue(sheet.evaluate("""d=>[...d.querySelectorAll('[data-live=false]')].every(g=>
                g.hasAttribute('inert') && g.getAttribute('aria-hidden')==='true' &&
                getComputedStyle(g).visibility==='hidden' && !g.querySelector('[tabindex="0"]'))"""))

    def test_bloom_resize_keeps_the_material_point_and_progress(self):
        page,sheet=self.bloom_sheet('math')
        pin=page.evaluate("()=>bloomProbe.point('[aria-pressed=true]',.29,.41)")
        part=self.bloom_frames(page,pin,-163,9)
        self.assertEqual(part[-1].get('pair'),'math/ops')
        before=part[-1]['phase']
        # A resize notification also occurs when a scrollbar comes and
        # goes. Resuming from the selected centre would skip to the end.
        page.set_viewport_size({'width':1320,'height':975})
        width=sheet.evaluate('el=>el.clientWidth')
        expect(sheet.locator('.af-bloom')).to_have_attribute('width',str(width))
        page.clock.run_for(32)
        live=page.evaluate("p=>bloomProbe.frame(p)",pin)
        self.assertGreater(live['phase'],before)
        self.assertLess(live['phase'],.90)
        self.assertLess(live['error'],.65,live)
        page.clock.run_for(2200)
        end=page.evaluate("p=>bloomProbe.frame(p)",pin)
        self.assertEqual(end['level'],'ops')
        self.assertLess(end['error'],.65,end)
        self.assertFalse(self.errors)

    def test_bloom_refits_only_after_the_fold_and_preserves_the_return(self):
        page,sheet=self.bloom_sheet('ops')
        sheet.locator('[data-op=write]').evaluate("el=>el.scrollIntoView({block:'center'})")
        pin=page.evaluate("()=>bloomProbe.point('[data-op=write]',.29,.41)")
        first=self.bloom_frames(page,pin,-163,7)[-1]
        self.assertEqual(first['pair'],'ops/ops')
        self.assertGreater(sheet.evaluate('el=>el.clientWidth'),620)
        page.set_viewport_size({'width':976,'height':850})
        width=sheet.evaluate('el=>el.clientWidth')
        self.assertLess(width,620)
        expect(sheet.locator('.af-bloom')).to_have_attribute('width',str(width))
        page.clock.run_for(32)
        live=page.evaluate('p=>bloomProbe.frame(p)',pin)
        self.assertEqual(live.get('pair'),'ops/ops',live)
        self.assertGreater(live['phase'],first['phase'])
        self.assertLess(live['phase'],.80)
        self.assertLess(live['error'],.65,live)
        page.clock.run_for(4200)
        end=page.evaluate('p=>bloomProbe.frame(p)',pin)
        self.assertEqual(end['level'],'source')
        self.assertLess(end['error'],.65,end)
        back=self.bloom_frames(page,pin,163)
        self.assertIn('ops/ops',[f.get('pair') for f in back])
        self.assertLess(max(f['error'] for f in back),.65)
        expect(sheet.locator('[data-op=write]')).to_have_attribute('aria-pressed','true')

    def test_bloom_pinned_rail_and_mid_gesture_reversal(self):
        page,sheet=self.bloom_sheet('math')
        pin=page.evaluate("()=>bloomProbe.rail('m-phase/m-rotate',.39)")
        page.mouse.click(pin['x'],pin['y'])
        page.clock.run_for(50)
        live=sheet.locator('[data-live=true]')
        # The rotation table and a later use share this rail. Resolve
        # the intended witness exactly as a reader would before zoom.
        if live.locator('[data-wire="m-phase/m-tail"][data-lit=wire]').count():
            page.keyboard.press(']')
            page.clock.run_for(16)
        expect(live.locator('[data-wire="m-phase/m-rotate"]')).to_have_attribute('data-lit','wire')
        expect(page.locator('.af-wire-tray')).to_have_attribute('data-pinned','true')
        # A native scroll notification may still be queued from centring
        # this long wire when the animation starts.
        sheet.evaluate("el=>requestAnimationFrame(()=>el.dispatchEvent(new Event('scroll')))")
        frames=self.bloom_frames(page,pin,-163,11)
        self.assertTrue(frames[-1]['moving'])
        frames.extend(self.bloom_frames(page,pin,163))
        self.assertEqual(frames[-1]['level'],'math')
        expect(live.locator('[data-wire="m-phase/m-rotate"]')).to_have_attribute('data-lit','wire')
        frames.extend(self.bloom_frames(page,pin,-163))
        self.assertEqual(frames[-1]['level'],'ops')
        self.assertEqual(live.locator('[data-lit=wire]').evaluate_all('a=>a.map(g=>g.dataset.wire)'),['entry/qrope'],frames[-1])
        frames.extend(self.bloom_frames(page,pin,163))
        expect(live.locator('[data-wire="m-phase/m-rotate"]')).to_have_attribute('data-lit','wire')
        self.assertGreater(len([f for f in frames if f.get('pair')]),8)
        for f in frames:
            self.assertLess(f['error'],1.25,f)
            if f.get('pair'):
                self.assertEqual(f.get('tracked'),'entry/qrope',f)
        expect(sheet.locator('.af-bloom')).to_have_count(0)

    def test_bloom_preview_drills_into_the_pointed_child(self):
        page,sheet=self.bloom_sheet('math')
        first=page.evaluate("()=>bloomProbe.point('[aria-pressed=true]',.55,.53)")
        self.bloom_frames(page,first,-77)
        cell=sheet.locator('[data-sprout=m-qkv] [data-sprout-step=k]')
        point=cell.evaluate("""el=>{
            const r=el.getBoundingClientRect();
            const x=Math.round(r.left+r.width*.65),y=Math.round(r.top+r.height*.5);
            return {x,y,fx:(x-r.left)/r.width,fy:(y-r.top)/r.height}
        }""")
        frames=self.bloom_frames(page,point,-83)
        self.assertEqual(frames[-1]['level'],'ops')
        expect(sheet.locator('[data-op=k]')).to_have_attribute('aria-pressed','true')
        self.assertIn('op=k',page.url)
        for frame in frames:
            if frame.get('pair'):
                self.assertEqual(frame.get('child'),'k')
                self.assertLess(frame['error'],.65)
        self.assertLess(frames[-1]['error'],.65)
        # A reading pause must not discard the K cell's address.
        page.clock.fast_forward(60000)
        self.bloom_frames(page,point,83)
        error=cell.evaluate("""(el,p)=>{
            const r=el.getBoundingClientRect();
            return Math.hypot(r.left+p.fx*r.width-p.x,r.top+p.fy*r.height-p.y)
        }""",point)
        self.assertLess(error,.65)

    def touch_bloom(self,level):
        context=self.browser.new_context(viewport={'width':932,'height':430},
                                         has_touch=True,is_mobile=True,reduced_motion='no-preference')
        self.contexts.append(context)
        page=context.new_page()
        self.pages.append(page)
        page.on('pageerror',lambda e:self.errors.append(str(e)))
        touch=context.new_cdp_session(page)
        root,_=self.open_atlas(page,ATLAS_PATH+f'?model=wan&math=projection&op=q&level={level}&step=3&layer=21')
        sheet=root.locator('[data-drawing]')
        sheet.evaluate("d=>d.scrollIntoView({block:'center'})")
        sheet.evaluate(Path(__file__).with_name('atlas-bloom-probe.js').read_text(encoding='utf-8'))
        return page,sheet,touch

    def test_bloom_pinch_moves_with_both_fingers(self):
        page,sheet,touch=self.touch_bloom('math')
        pin=page.evaluate("()=>bloomProbe.point('[aria-pressed=true]',.62,.55)")
        for i,(radius,dx,dy) in enumerate([(54,0,0),(62,9,-3),(71,19,0),(85,24,7),(85,36,13)]):
            x,y=pin['x']+dx,pin['y']+dy
            touch.send('Input.dispatchTouchEvent',{'type':'touchStart' if not i else 'touchMove',
                'touchPoints':[{'id':1,'x':x-radius,'y':y},{'id':2,'x':x+radius,'y':y}]})
        touch.send('Input.dispatchTouchEvent',{'type':'touchEnd','touchPoints':[]})
        expect(sheet).to_have_attribute('data-level','ops')
        page.wait_for_function("!document.querySelector('.af-paper[data-moving]')")
        end=page.evaluate('p=>bloomProbe.frame(p)',dict(pin,x=x,y=y))
        self.assertLess(end['error'],.75,end)
        self.assertEqual(page.evaluate('visualViewport.scale'),1)
        self.assertFalse(self.errors)

    def test_bloom_pinch_moves_the_fold_on_the_first_packet(self):
        page,sheet,touch=self.touch_bloom('ops')
        page.clock.install(time=1710601000)
        page.clock.pause_at(1710601005)
        sheet.locator('[data-op=write]').evaluate("el=>el.scrollIntoView({block:'center'})")
        pin=page.evaluate("()=>bloomProbe.point('[data-op=write]',.623,.46)")
        moves=[(58,0,0),(77,17,6),(83,21,8),(99,30,12),(85,39,12),(58,45,13)]
        for i,(r,dx,dy) in enumerate(moves):
            x,y=pin['x']+dx,pin['y']+dy
            touch.send('Input.dispatchTouchEvent',{'type':'touchStart' if not i else 'touchMove',
                'touchPoints':[{'id':1,'x':x-r,'y':y},{'id':2,'x':x+r,'y':y}]})
            page.clock.run_for(48)
            if i:
                current=page.evaluate('p=>bloomProbe.frame(p)',dict(pin,x=x,y=y))
                self.assertEqual(current.get('pair'),'ops/ops',current)
                self.assertLess(current['error'],.75,current)
        touch.send('Input.dispatchTouchEvent',{'type':'touchEnd','touchPoints':[]})
        page.clock.run_for(900)
        end=page.evaluate('p=>bloomProbe.frame(p)',dict(pin,x=x,y=y))
        self.assertFalse(end['moving'])
        self.assertLess(end['error'],.75,end)
        expect(sheet.locator('[data-op=write]')).to_have_attribute('aria-pressed','true')
        self.assertFalse(self.errors)

    def test_bloom_opens_folded_module_before_source(self):
        page,sheet=self.bloom_sheet('ops')
        sheet.locator('[data-op=write]').evaluate("el=>el.scrollIntoView({block:'center'})")
        pin=page.evaluate("()=>bloomProbe.point('[data-op=write]',.693,.36)")
        frames=self.bloom_frames(page,pin,-159)
        pairs=list(dict.fromkeys(f['pair'] for f in frames if f.get('pair')))
        self.assertEqual(pairs,['ops/ops','ops/source'])
        self.assertEqual(frames[-1]['level'],'source')
        for f in frames:
            self.assertLess(f['error'],.65,f)
        self.assertIn('op=norm2',page.url)
        expect(sheet.locator('.af-bloom')).to_have_count(0)
        back=self.bloom_frames(page,pin,159)
        self.assertEqual(list(dict.fromkeys(f['pair'] for f in back if f.get('pair'))),['ops/source','ops/ops'])
        self.assertEqual(back[-1]['level'],'ops')
        for f in back:
            self.assertLess(f['error'],.65,f)
        expect(sheet.locator('[data-op=write]')).to_have_attribute('aria-pressed','true')
        expect(sheet.locator('[data-op=norm2]')).to_have_count(0)

    def test_bloom_reverses_a_fold_without_restarting_the_branch(self):
        page,sheet=self.bloom_sheet('ops')
        sheet.locator('[data-op=write]').evaluate("el=>el.scrollIntoView({block:'center'})")
        pin=page.evaluate("()=>bloomProbe.point('[data-op=write]',.693,.36)")
        first=self.bloom_frames(page,pin,-159,8)
        self.assertEqual(first[-1]['pair'],'ops/ops')
        path=sheet.locator('.af-bloom [data-bloom-wire]').first.element_handle()
        inward=self.bloom_frames(page,pin,159,2)
        outward=self.bloom_frames(page,pin,-159,2)
        self.assertLess(inward[-1]['phase'],first[-1]['phase'])
        self.assertGreater(outward[-1]['phase'],inward[-1]['phase'])
        self.assertTrue(path.evaluate('e=>e.isConnected'))
        back=self.bloom_frames(page,pin,159)
        for f in first+inward+outward+back:
            self.assertLess(f['error'],.65,f)
        expect(sheet.locator('[data-op=write]')).to_have_attribute('aria-pressed','true')
        expect(sheet.locator('[data-op=norm2]')).to_have_count(0)
        expect(sheet.locator('.af-bloom')).to_have_count(0)
        self.assertIn('op=write',page.url)
        page.emulate_media(reduced_motion='reduce')
        for dy,level in [(-159,'source'),(320,'math')]:
            frames=self.bloom_frames(page,pin,dy)
            self.assertEqual(frames[-1]['level'],level)
            self.assertTrue(all(not f.get('pair') and f['error']<.65 for f in frames),frames)
        expect(sheet.locator('[data-op=write]')).to_have_count(1)

    def test_bloom_reopens_on_the_way_back_and_folds_before_math(self):
        page,sheet=self.bloom_sheet('ops')
        sheet.locator('[data-op=write]').evaluate("el=>el.scrollIntoView({block:'center'})")
        pin=page.evaluate("()=>bloomProbe.point('[data-op=write]',.693,.36)")
        self.assertEqual(self.bloom_frames(page,pin,-159)[-1]['level'],'source')
        page.evaluate('p=>bloomProbe.wheel(p,159)',pin)
        for _ in range(60):
            page.clock.run_for(64)
            f=page.evaluate('p=>bloomProbe.frame(p)',pin)
            self.assertLess(f['error'],.65,f)
            if f.get('pair')=='ops/ops' and f['phase']<.62:
                break
        else:
            self.fail('no intermediate fold frame')
        reopened=self.bloom_frames(page,pin,-159)
        self.assertEqual(reopened[0]['pair'],'ops/ops')
        self.assertGreater(reopened[0]['phase'],f['phase'])
        self.assertEqual(reopened[-1]['level'],'source')
        self.assertIn('op=norm2',page.url)
        across=self.bloom_frames(page,pin,320,105)
        pairs=list(dict.fromkeys(f['pair'] for f in across if f.get('pair')))
        self.assertEqual(pairs,['ops/source','ops/ops','math/ops'])
        self.assertEqual(across[-1]['level'],'math')
        self.assertFalse(across[-1]['moving'])
        expect(sheet.locator('[data-op=write]')).to_have_count(1)
        expect(sheet.locator('[data-op=norm2]')).to_have_count(0)
        for f in reopened+across:
            self.assertLess(f['error'],.65,f)

    def test_bloom_respects_manual_expansion_and_keyboard_focus(self):
        page,sheet=self.bloom_sheet('math')
        chosen=sheet.locator('[data-live=true] [aria-pressed=true]')
        chosen.focus()
        page.keyboard.press('=')
        page.clock.run_for(2200)
        expect(sheet).to_have_attribute('data-level','ops')
        expect(chosen).to_be_focused()
        group=sheet.locator('[data-op=write]')
        group.evaluate("el=>el.scrollIntoView({block:'center'})")
        pin=page.evaluate("()=>bloomProbe.point('[data-op=write]',.37,.44)")
        page.mouse.click(pin['x'],pin['y'])
        page.clock.run_for(2200)
        expect(sheet.locator('[data-op=up]')).to_have_attribute('aria-pressed','true')
        self.assertLess(page.evaluate("p=>bloomProbe.frame(p).error",pin),.65)
        frames=self.bloom_frames(page,pin,-215)
        self.assertEqual(frames[-1]['level'],'source')
        back=self.bloom_frames(page,pin,215)
        self.assertEqual(back[-1]['level'],'ops')
        self.assertNotIn('ops/ops',[f.get('pair') for f in back])
        expect(sheet.locator('[data-op=up]')).to_have_attribute('aria-pressed','true')
        self.assertLess(back[-1]['error'],.65)
        page.emulate_media(reduced_motion='reduce')
        instant=self.bloom_frames(page,pin,-215)
        self.assertEqual(instant[-1]['level'],'source')
        self.assertFalse(any(f.get('pair') or f['moving'] for f in instant))
        self.assertLess(instant[-1]['error'],.65)

    def test_wheel_anchor_survives_lazy_source_and_returns_to_same_block(self):
        page=self.page()
        root,_=self.open_atlas(page,ATLAS_PATH+'?model=h3&math=projection&op=q&level=ops&step=3&layer=21')
        sheet=root.locator('[data-drawing]')
        sheet.evaluate("d=>d.scrollIntoView({block:'center'})")
        op=sheet.locator('[data-op=q]')
        r=op.bounding_box()
        page.mouse.move(r['x']+r['width']/2,r['y']+r['height']/2)
        page.mouse.wheel(0,-100)
        expect(root.locator('[data-fit]')).to_have_text('108%')
        expect(sheet).to_have_attribute('data-level','ops')
        page.mouse.wheel(0,-103)
        expect(root.locator('[data-fit]')).to_have_text('118%')
        expect(sheet.locator('[data-figure=source]')).to_have_count(1)
        page.mouse.wheel(0,-22)
        expect(root.locator('[data-fit]')).to_have_text('120%')
        for _ in range(3):
            page.mouse.wheel(0,-104)
        expect(sheet).to_have_attribute('data-level','source')
        expect(sheet.locator('[data-live=true] [data-instruction=i0]')).to_have_attribute('aria-pressed','true')
        for _ in range(15):
            page.mouse.wheel(0,100)
        expect(sheet).to_have_attribute('data-level','continuity')
        expect(root.locator('[data-layer]')).to_have_value('20')
        self.assertIn('op=q&',page.url)
        self.assertFalse(self.errors)

    def test_stack_expert_and_landscape_bookmarks(self):
        page=self.page(844,390)
        page.set_default_timeout(6500)
        root,_=self.open_atlas(page,ATLAS_PATH+'?model=wan&math=mass&op=prob&level=stack&step=1&layer=9')
        flow=root.locator('[data-rt-flow]')
        sheet=flow.locator('[data-drawing]')
        live=sheet.locator('[data-live=true]')
        expect(live.locator('[data-stack-node=stack-cross]')).to_be_visible()
        expect(live.locator('[data-stack-node=stack-parameters]')).to_contain_text('blocks.8')
        self.assertEqual(sheet.evaluate("e=>e.scrollWidth-e.clientWidth"),0)
        self.screenshot(page,'wan-stack-landscape',viewport=True)
        live.locator('[data-stack-node=stack-low]').click()
        expect(flow.locator('[data-step]')).to_have_value('2')
        expect(live.locator('[data-op=clock]')).to_have_attribute('aria-pressed','true')
        flow.locator('[data-overview]').click()
        expect(live.locator('[data-stack-node=stack-parameters]')).to_contain_text('low_noise_model.blocks.0')
        live.locator('[data-stack-node=stack-last]').click()
        expect(flow.locator('[data-layer]')).to_have_value('39')
        flow.locator('[data-overview]').click()
        page.reload()
        expect(sheet).to_have_attribute('data-level','stack')
        expect(live.locator('[data-stack-node=stack-last]')).to_have_attribute('aria-pressed','true')
        self.assertFalse(self.errors)

    def test_pinch_preserves_the_bookmark_through_svg_replacement(self):
        context=self.browser.new_context(viewport={'width':844,'height':390},
                                         has_touch=True,is_mobile=True,reduced_motion='no-preference')
        self.contexts.append(context)
        page=context.new_page()
        self.pages.append(page)
        page.on('pageerror',lambda e:self.errors.append(str(e)))
        touch=context.new_cdp_session(page)
        root,_=self.open_atlas(page,ATLAS_PATH+'?model=h3&math=projection&op=q&level=stack&step=3&layer=21')
        sheet=root.locator('[data-drawing]')
        sheet.evaluate("d=>d.scrollIntoView({block:'center'})")
        live=sheet.locator('[data-live=true]')
        dial=live.locator('[data-stack-depth]')
        point=dial.evaluate("""e=>{
            const p=new DOMPoint(58+5*18,22).matrixTransform(e.getScreenCTM());
            return [p.x,p.y]}""")
        page.touchscreen.tap(*point)
        expect(root.locator('[data-layer]')).to_have_value('15')
        bookmark=live.locator('[data-stack-node=stack-take]')
        bookmark.scroll_into_view_if_needed()
        before=bookmark.element_handle()
        box=bookmark.bounding_box()
        x,y=box['x']+box['width']/2,box['y']+box['height']/2
        for span in [13,17,22,29,39,50,65]:
            touch.send('Input.dispatchTouchEvent',{'type':'touchStart' if span==13 else 'touchMove',
                'touchPoints':[{'id':1,'x':x-span,'y':y},{'id':2,'x':x+span,'y':y}]})
        touch.send('Input.dispatchTouchEvent',{'type':'touchEnd','touchPoints':[]})
        expect(sheet).to_have_attribute('data-level','ops')
        expect(root.locator('[data-fit]')).to_have_text('100%')
        self.assertFalse(before.evaluate('n=>n.isConnected'))
        expect(live.locator('[data-op=lang49]')).to_have_attribute('aria-pressed','true')
        self.assertEqual(page.evaluate('visualViewport.scale'),1)
        # The second finger also had a detached target. No stale pinch
        # should prevent the reader from locking the new branch.
        wire=live.locator('[data-read="lang49/condition"]')
        point=wire.evaluate("""e=>{
            const [x,a,b]=e.dataset.rail.split(' ').map(Number);
            const pt=new DOMPoint(x,(a+b)/2), d=e.closest('[data-drawing]'), r=d.getBoundingClientRect();
            d.scrollBy(0,pt.matrixTransform(e.getScreenCTM()).y-r.top-r.height/2);
            const p=pt.matrixTransform(e.getScreenCTM());return [p.x,p.y]
        }""")
        page.touchscreen.tap(*point)
        expect(live.locator('[data-wire="lang49/condition"]')).to_have_attribute('data-lit','wire')
        self.assertFalse(self.errors)

    def test_trace_fractional_pointer_at_fork_survives_pin_and_export(self):
        page = self.page()
        root, _ = self.open_atlas(page, ATLAS_PATH +
            "?model=h3&math=address&op=qrope&level=source&step=3&layer=21&line=i10")
        flow = root.locator("[data-rt-flow]")
        flow.evaluate("f=>f.scrollIntoView({block:'center'})")
        live = flow.locator('[data-live="true"]')
        # Just beyond the first split, a subpixel difference in the
        # click coordinates can land on the earlier (i11) branch.
        x, y = live.locator('[data-read="input1/i22"]').evaluate("""e=>{
            const d=e.closest('[data-drawing]'),r=d.getBoundingClientRect();
            const [x,a,b]=e.dataset.rail.split(' ').map(Number);
            const p=new DOMPoint(x,(a+b)/2);
            d.scrollBy(0,p.matrixTransform(e.getScreenCTM()).y-r.top-r.height/2);
            // Exercise a fixed subpixel offset even when the test host
            // uses different fonts or has overlay scrollbars.
            const at=p.matrixTransform(e.getScreenCTM());
            d.style.translate=(.45-at.x%1)+'px '+(.12-at.y%1)+'px';
            const q=p.matrixTransform(e.getScreenCTM());
            return [q.x,q.y];
        }""")
        page.mouse.move(x,y)
        edge = live.locator('[data-wire][data-lit=wire]')
        expect(edge).to_have_attribute('data-wire','input1/i22')
        page.mouse.click(x,y)
        expect(flow.locator('[data-dismiss]')).to_be_visible()
        expect(edge).to_have_attribute('data-wire','input1/i22')
        with page.expect_download() as download:
            flow.locator('[data-svg]').click()
        meta = json.loads(ElementTree.parse(download.value.path()).find('{*}metadata').text)
        self.assertEqual((meta['highlight']['from'],meta['highlight']['to']),('input1','i22'))
        self.assertFalse(self.errors)

    def test_trace_long_wire_clipping_and_shared_rail(self):
        page = self.page()
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=projection&op=q&level=source&line=i0")
        flow = root.locator("[data-rt-flow]")
        sheet = flow.locator("[data-drawing]")
        sheet.evaluate("d=>d.scrollIntoView({block:'center'})")
        live = sheet.locator('[data-live="true"]')
        wire = live.locator('[data-read="input1/i22"]')
        previews = page.locator("[data-preview]")
        where = """(e,ratio)=>{
            const d=e.closest('[data-drawing]'), r=d.getBoundingClientRect();
            const [x,y1,y2]=e.dataset.rail.split(' ').map(Number);
            const pt=new DOMPoint(x,y1+(y2-y1)*ratio);
            d.scrollBy(0,pt.matrixTransform(e.getScreenCTM()).y-r.top-r.height/2);
            const q=pt.matrixTransform(e.getScreenCTM());
            return [q.x,q.y];
        }"""
        # Sample either side of an actual split, at a fixed screen offset.
        # Its fraction along the shared path changes with source spacing.
        before_split = wire.evaluate("""e=>{
            const [,a,b]=e.dataset.rail.split(' ').map(Number);
            const fork=e.ownerSVGElement.querySelector('[data-read="input1/i11"]');
            return (Number(fork.dataset.rail.split(' ')[2])-a-21/e.getScreenCTM().d)/(b-a);
        }""")
        x,y = wire.evaluate(where, before_split)
        original = page.url
        scroll = sheet.evaluate("e=>[e.scrollLeft,e.scrollTop,e.scrollWidth,e.scrollHeight]")
        page.mouse.move(x,y)
        expect(previews).to_have_count(2)
        expect(previews.locator("svg")).to_have_count(2)
        expect(previews.locator("[data-location]")).to_have_text(["主干入口 · 旋转表","主干第 1 层 · 联合注意力"])
        # A fresh GPU cache can stall while rasterizing the first gradient
        # and preview shadow. Check the rendering path without a timing limit.
        self.assertEqual(previews.evaluate_all("""a=>[
            getComputedStyle(document.querySelector('.af-wire-tray'),'::before').backgroundImage,
            ...a.map(el=>getComputedStyle(el).boxShadow)]"""), ['none']*3)
        expect(previews.locator("[id],[tabindex],[data-op],[data-instruction],[data-plug]")).to_have_count(0)
        expect(live.locator('[data-wire="input1/i22"]')).to_have_attribute('data-lit','wire')
        expect(live.locator('[data-lit="from"][data-instruction]')).to_have_count(1)
        expect(live.locator('[data-lit="to"][data-instruction]')).to_have_count(1)
        self.assertEqual(scroll, sheet.evaluate("e=>[e.scrollLeft,e.scrollTop,e.scrollWidth,e.scrollHeight]"))
        self.assertEqual(page.url,original)
        self.assertTrue(previews.evaluate_all("""a=>{
            const [p,q]=a.map(b=>b.getBoundingClientRect());
            const d=document.querySelector('[data-drawing]').getBoundingClientRect();
            const edge=document.querySelector('[data-live=true] [data-read="input1/i22"]');
            const rail=new DOMPoint(Number(edge.dataset.rail.split(' ')[0]),0).matrixTransform(edge.getScreenCTM());
            return [p,q].every(r=>r.left>=d.left&&r.right<=d.right&&r.top>=d.top&&
                (r.right<rail.x || r.left>rail.x) &&
                r.bottom<=Math.min(innerHeight,d.bottom)) &&
                (p.bottom<=q.top||q.bottom<=p.top||p.right<=q.left||q.right<=p.left);
        }"""))
        # One reader leaves this rail at the i11 branch. Keep the
        # two existing previews as the branch count changes and on pin.
        cards = previews.element_handles()
        count = flow.locator('[data-cycle]').text_content()
        page.mouse.move(x, y + 42, steps=8)
        expect(flow.locator('[data-cycle]')).not_to_have_text(count)
        page.mouse.move(x, y, steps=8)
        expect(flow.locator('[data-cycle]')).to_have_text(count)
        page.mouse.click(x,y)
        expect(flow.locator('[data-dismiss]')).to_be_visible()
        self.assertTrue(all(card.evaluate('el=>el.isConnected') for card in cards))
        edge = live.locator('[data-wire][data-lit]')
        flow.locator('[data-cycle]').click()
        expect(edge).not_to_have_attribute('data-wire','input1/i22')
        pinned=edge.get_attribute('data-wire')
        with page.expect_download() as download:
            flow.locator('[data-svg]').click()
        figure=ElementTree.parse(download.value.path())
        meta=json.loads(figure.find('{*}metadata').text)
        self.assertEqual(pinned,meta['highlight']['from']+'/'+meta['highlight']['to'])
        self.assertEqual(figure.find('.//*[@data-lit="wire"]').get('data-wire'),pinned)
        self.assertEqual(len(figure.findall('.//*[@data-lit]')),3)
        self.assertIsNone(figure.find('.//*[@data-preview]'))
        self.assertIsNone(figure.find('.//*[@data-wire-hit]'))
        self.assertIsNotNone(figure.find('.//*[@data-lit="wire"]/{*}path[@data-direction]'))
        page.keyboard.press("[")
        expect(edge).to_have_attribute('data-wire','input1/i22')
        page.locator('[data-preview="to"]').click()
        expect(previews).to_have_count(1)
        expect(previews).to_have_attribute("data-endpoint","input1")
        expect(live.locator('[data-instruction="i22"]')).to_have_attribute("data-lit","to")
        page.locator('[data-preview="from"]').click()
        expect(previews).to_have_attribute("data-endpoint","i22")
        expect(live.locator('[data-instruction="input1"]')).to_have_attribute("data-lit","from")
        sheet.press('End')
        expect(previews).to_have_attribute("data-endpoint","input1")
        sheet.press('Home')
        expect(previews).to_have_attribute("data-endpoint","i22")
        self.assertEqual(page.url,original)
        page.keyboard.press("Escape")
        expect(previews).to_have_count(0)
        expect(live.locator('[data-instruction="i0"]')).to_have_attribute("aria-pressed","true")
        expect(flow).to_be_visible()
        # Two wide pointer targets overlap here. Resolve the closest
        # visible stroke, including when a neighbour is later in DOM order.
        positions=live.evaluate("""svg=>{
            const paths=['input0/i2','i0/i3'].map(key=>svg.querySelector('[data-read="'+key+'"]'));
            const rails=paths.map(el=>el.dataset.rail.split(' ').map(Number));
            const y=(Math.max(...rails.map(r=>r[1]))+Math.min(...rails.map(r=>r[2])))/2;
            return rails.map(([x],i)=>{
                const p=new DOMPoint(x+(i?-1:1),y).matrixTransform(svg.getScreenCTM());
                return [p.x,p.y];
            });
        }""")
        for key,xy in zip(['input0/i2','i0/i3'],positions):
            page.mouse.move(*xy)
            expect(edge).to_have_attribute('data-wire',key)
        # Both endpoints are on screen. No detached thumbnails.
        short = live.locator('[data-read="input0/i0"]')
        x,y = short.evaluate("""e=>{let p=e.getPointAtLength(e.getTotalLength()*.5).matrixTransform(e.getScreenCTM());
            return [p.x,p.y]}""")
        page.mouse.move(x,y)
        expect(live.locator('[data-wire="input0/i0"]')).to_have_attribute('data-lit','wire')
        expect(previews).to_have_count(0)
        expect(live.locator('[data-instruction][data-lit]')).to_have_count(2)
        page.mouse.move(1,1)
        expect(live.locator('[data-lit]')).to_have_count(0)
        # The keyboard can reach a path without adding a tab stop for every edge.
        sheet.press("]")
        expect(edge).to_have_count(1)
        sheet.press("Escape")
        expect(edge).to_have_count(0)
        live.locator('[data-instruction="i0"]').hover()
        expect(edge).to_have_count(2)
        flow.locator('[data-inside]').click()
        expect(previews).to_have_count(0)
        expect(sheet.locator('[data-isolate]')).to_have_count(0)
        self.assertFalse(self.errors)

    def test_pinned_wire_landscape_scroll_resize_and_disposal(self):
        context = self.browser.new_context(viewport={"width":844,"height":390},
                                           has_touch=True,is_mobile=True,reduced_motion="reduce")
        self.contexts.append(context)
        page = context.new_page()
        self.pages.append(page)
        page.on("pageerror",lambda e: self.errors.append(str(e)))
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=projection&op=q&level=source&line=i0")
        sheet = root.locator("[data-drawing]")
        wire = sheet.locator('[data-live="true"] [data-read="input1/i22"]')
        x,y = wire.evaluate("""e=>{
            const [x,a,b]=e.dataset.rail.split(' ').map(Number),d=e.closest('[data-drawing]');
            const p=new DOMPoint(x,(a+b)/2),r=d.getBoundingClientRect();
            d.scrollBy(0,p.matrixTransform(e.getScreenCTM()).y-r.top-r.height/2);
            const q=p.matrixTransform(e.getScreenCTM());
            return [q.x,q.y];
        }""")
        page.touchscreen.tap(x,y)
        previews = page.locator("[data-preview]")
        expect(previews).to_have_count(2)
        page.set_viewport_size({"width":932,"height":430})
        expect(sheet.locator('[data-figure="source"]')).to_have_attribute('width','896')
        expect(previews).to_have_count(2)
        page.locator('[data-preview="to"]').tap()
        expect(previews).to_have_count(1)
        page.locator('[data-preview="from"]').tap()
        expect(previews).to_have_attribute("data-endpoint","i22")
        sheet.evaluate("e=>e.scrollTop=1260")
        expect(previews).to_have_count(2)
        root.locator('[data-flow-exit]').tap()
        expect(previews).to_have_count(0)
        expect(page.locator('.af-previews')).to_have_count(0)
        root.locator('[data-node-id=model-h3]').tap()
        expect(root.locator('[data-drawing]')).to_be_visible()
        expect(root.locator('[data-isolate]')).to_have_count(0)
        self.assertFalse(self.errors)

    def test_touch_tap_uses_actual_rail_and_drag_keeps_pin(self):
        context = self.browser.new_context(viewport={"width":844,"height":390},
                                           has_touch=True,is_mobile=True,reduced_motion="reduce")
        self.contexts.append(context)
        page = context.new_page()
        self.pages.append(page)
        page.on("pageerror",lambda e: self.errors.append(str(e)))
        touch = context.new_cdp_session(page)
        for model in ("wan","h3"):
            root,_ = self.open_atlas(page,ATLAS_PATH+'?model='+model+
                                    '&math=projection&op=q&level=continuity&step=3&layer=21')
            sheet=root.locator('[data-drawing]')
            expect(sheet).to_have_attribute('data-level','continuity')
            reuse=sheet.locator('[data-reuse=text]')
            # The browser can adjust the compatibility click onto a nearby
            # button. This coordinate is on the uninterrupted reuse path.
            x,y=reuse.evaluate("""el=>{
                const d=el.closest('[data-drawing]'),r=d.getBoundingClientRect();
                const [x,a,b]=el.dataset.rail.split(' ').map(Number);
                const pt=new DOMPoint(x,a+(b-a)*.537);
                d.scrollBy(0,pt.matrixTransform(el.getScreenCTM()).y-r.y-r.height/2);
                const p=pt.matrixTransform(el.getScreenCTM());return [p.x,p.y];
            }""")
            original=page.url
            page.touchscreen.tap(x,y)
            wire=sheet.locator('[data-wire="origin-text/continue-text"]')
            expect(wire).to_have_attribute('data-lit','wire')
            expect(page.locator('[data-preview]')).to_have_count(2)
            source=page.locator('[data-preview=from]').bounding_box()
            target=page.locator('[data-preview=to]').bounding_box()
            self.assertLess(source['y']+source['height'],target['y'])
            start=sheet.evaluate("el=>el.scrollTop")
            for offset in (0,20,45,70):
                touch.send("Input.dispatchTouchEvent", {"type":"touchMove" if offset else "touchStart",
                    "touchPoints":[{"x":320,"y":310-offset,"id":1}]})
            touch.send("Input.dispatchTouchEvent", {"type":"touchEnd","touchPoints":[]})
            page.wait_for_function("top=>document.querySelector('[data-drawing]').scrollTop>top+5",arg=start)
            expect(wire).to_have_attribute('data-lit','wire')
            expect(sheet).to_have_attribute('data-level','continuity')
            self.assertEqual(page.url,original)
            root.locator('[data-dismiss]').tap()
            expect(page.locator('[data-preview]')).to_have_count(0)
        self.assertFalse(self.errors)

    def test_measured_strip_from_unrelated_operation_and_return(self):
        page=self.page()
        root,_=self.open_atlas(page)
        root.locator('[data-node-id=model-wan]').click()
        flow=root.locator('[data-rt-flow]')
        sheet=flow.locator('[data-drawing]')
        expect(sheet).to_be_visible()
        expect(flow.locator('[data-time-strip]')).to_have_count(0)
        # The default Q is already measured. Keep it on the operations view.
        expect(sheet.locator('[data-op=q]')).to_have_attribute('aria-pressed','true')
        flow.locator('[data-timing]').click()
        flow.locator('[data-sample=host]').click()
        expect(flow.locator('[data-time-event]')).to_have_count(70)
        expect(sheet).to_have_attribute('data-level','ops')
        expect(flow.locator('[data-time-focus]')).to_have_count(1)
        sheet.locator('[data-op=prob]').click()
        expect(flow.locator('[data-timing-read]')).to_have_text('此处未记录')
        # The probability calculation is outside this local sample.
        flow.locator('[data-timing]').click()
        flow.locator('[data-sample=host]').click()
        expect(sheet).to_have_attribute('data-level','source')
        expect(flow.locator('[data-local-index]')).to_have_value('i0')
        expect(flow.locator('[data-time-event]')).to_have_count(70)
        expect(flow.locator('[data-time-focus]')).to_have_count(1)
        self.assertIn('timing=host',page.url)
        flow.locator('[data-flow-exit]').click()
        self.assertNotIn('timing=',page.url)
        root.locator('[data-node-id=model-h3]').click()
        expect(sheet).to_be_visible()
        expect(flow.locator('[data-time-strip]')).to_have_count(0)
        self.assertFalse(self.errors)

    def test_measured_strip_sample_zoom_selection_and_export(self):
        page = self.page()
        root, _ = self.open_atlas(page, ATLAS_PATH + "?model=h3&math=projection&op=q&level=source&line=i0")
        flow=root.locator("[data-rt-flow]")
        sheet=flow.locator('[data-drawing]')
        strip=flow.locator('[data-time-strip]')
        initial = sheet.evaluate('d=>d.scrollHeight')
        expect(strip).to_have_count(0)
        flow.locator('[data-timing]').click()
        flow.locator('[data-sample=cuda]').click()
        expect(strip).to_be_visible()
        expect(strip.locator('[data-time-event]')).to_have_count(30)
        expect(flow.locator('[data-timing-label]')).to_contain_text('样例 · CUDA')
        self.assertIn('timing=cuda',page.url)
        self.assertLess(sheet.evaluate("d=>d.scrollHeight"),initial)
        bar=strip.locator('[data-time-event="1"] rect')
        bar.hover()
        expect(sheet.locator('[data-instruction=i1]')).to_have_attribute("data-lit","node")
        expect(sheet.locator('[data-instruction=i0]')).to_have_attribute("aria-pressed","true")
        bar.click()
        expect(flow.locator('[data-local-index]')).to_have_value('i1')
        flow.locator('[data-variant=fused]').click()
        expect(strip.locator('[data-time-event]')).to_have_count(29)
        expect(flow.locator('[data-timing-read]')).not_to_have_text('此处未记录')
        whole=float(strip.get_attribute('data-high'))
        flow.locator('[data-lens]').click()
        expect(flow.locator('[data-lens]')).to_have_attribute('aria-pressed','true')
        page.wait_for_function("""total=>{const s=document.querySelector('[data-time-strip]');
            return s && Number(s.dataset.high)-Number(s.dataset.low)<total}""",arg=whole)
        for level, button in [('source',None),('ops','inside'),('math','semantic')]:
            if button:
                flow.locator('[data-'+button+']').click()
            expect(sheet).to_have_attribute('data-level',level)
            expect(strip).to_be_visible()
            with page.expect_download() as download:
                flow.locator('[data-svg]').click()
            doc=ElementTree.parse(download.value.path())
            meta=json.loads(doc.find('{*}metadata').text)
            self.assertTrue(meta['timing']['example'])
            self.assertTrue(meta['timing']['fixture']['device'])
            self.assertEqual(meta['timing']['unit'],'us')
            self.assertEqual(meta['timing']['clock'],'cuda')
            self.assertAlmostEqual(meta['timing']['span'],whole)
            self.assertEqual(len(meta['timing']['events']),29)
            self.assertIsNotNone(doc.find('.//*[@data-time-strip]'))
            self.assertIsNone(doc.find('.//*[@data-wire-hit]'))
        page.reload()
        expect(strip).to_be_visible()
        flow.locator('[data-layer]').select_option('1')
        expect(strip).to_have_count(0)
        self.assertNotIn('timing=',page.url)
        self.assertFalse(self.errors)

    def test_local_timing_template_scope_and_error_recovery(self):
        page=self.page()
        root,_=self.open_atlas(page, ATLAS_PATH+"?model=wan&math=projection&op=q&level=source&line=i3&step=2&layer=3")
        flow=root.locator('[data-rt-flow]')
        menu=flow.locator('[data-timing-menu]')
        flow.locator('[data-timing]').click()
        with page.expect_download() as download:
            menu.locator('[data-timing-save]').click()
        obj=json.loads(download.value.path().read_text(encoding="utf-8"))
        self.assertEqual(obj['atlas']['layer'],3)
        self.assertEqual(obj['atlas']['step'],2)
        self.assertEqual(len(obj['traceEvents']),70)
        def upload():
            menu.locator('[data-timing-file]').set_input_files({'name':'timing.json','mimeType':'application/json',
                                                               'buffer':json.dumps(obj).encode()})
        upload()
        expect(menu.locator('[data-timing-error]')).to_contain_text('微秒')
        events=json.loads((ROOT/'portal/src/data/atlas-projection-timings.json').read_text(encoding='utf-8'))
        observed=next(s for s in events if s['atlas']['model']=='wan' and s['atlas']['clock']=='host')
        obj['traceEvents']=observed['traceEvents']
        obj['atlas']['layer']=4
        upload()
        expect(menu.locator('[data-timing-error]')).to_contain_text('不一致')
        obj['atlas']['layer']=3
        upload()
        expect(menu).to_be_hidden()
        expect(flow.locator('[data-timing-label]')).to_contain_text('导入 · 主机')
        expect(flow.locator('[data-local-index]')).to_have_value('i3')
        self.assertNotIn('timing=',page.url)
        flow.locator('[data-timing]').click()
        flow.locator('[data-timing-off]').click()
        expect(flow.locator('[data-timing-strip]')).to_be_hidden()
        expect(flow.locator('[data-local-index]')).to_have_value('i3')
        # A single record inside a collapsed module should reveal that
        # operation without assigning its duration to the entire module.
        flow.locator('[data-inside]').click()
        flow.locator('[data-timing]').click()
        with page.expect_download() as download:
            menu.locator('[data-timing-save]').click()
        obj=json.loads(download.value.path().read_text(encoding="utf-8"))
        obj['traceEvents']=[e for e in obj['traceEvents'] if e['name'].endswith('/up')]
        self.assertEqual(len(obj['traceEvents']),1)
        obj['traceEvents'][0].update(ts=343,dur=500)
        upload()
        expect(flow.locator('[data-op=up]')).to_have_attribute('aria-pressed','true')
        expect(flow.locator('[data-time-event]')).to_have_count(1)
        expect(flow.locator('[data-timing-read]')).to_contain_text('500 µs')
        expect(flow.locator('[data-lens]')).to_be_disabled()
        self.assertFalse(self.errors)

    def test_root_and_continuity_use_the_same_endpoint_rule(self):
        page=self.page()
        atlas,_=self.open_atlas(page)
        viewport=atlas.locator('[data-rt-viewport]')
        viewport.evaluate("v=>v.scrollIntoView({block:'center'})")
        def point(selector):
            return viewport.evaluate("""(v,selector)=>{
              const r=v.getBoundingClientRect();
              for(const p of v.querySelectorAll(selector)){
                if(!p.getAttribute('d')) continue;
                for(const f of [.5,.35,.65,.2,.8,.1,.9]){
                  const q=p.getPointAtLength(p.getTotalLength()*f).matrixTransform(p.getScreenCTM());
                  if(q.x<r.left+10||q.x>r.right-10||q.y<r.top+10||q.y>Math.min(innerHeight,r.bottom)-10) continue;
                  const g=document.elementFromPoint(q.x,q.y)?.closest('[data-edge-id],[data-ribbon-wire]');
                  if(g===p.parentElement) return [q.x,q.y];
                }
              }
            }""",selector)
        pos=point('[data-ribbon-wire] [data-shaft]')
        self.assertTrue(pos)
        page.mouse.move(*pos)
        expect(viewport.locator('[data-ribbon-wire][data-lit]')).to_have_count(1)
        expect(viewport.locator('[data-node-id][data-lit]')).to_have_count(2)
        expect(page.locator('[data-preview]')).to_have_count(0)
        for _ in range(2):
            atlas.locator('[data-rt-act=in]').first.click()
            page.wait_for_timeout(120)
        pos=point('[data-edge-id][data-shown=true] .rt-edge-line')
        self.assertTrue(pos)
        page.mouse.move(*pos)
        expect(viewport.locator('.rt-edge[data-lit]')).to_have_count(1)
        expect(viewport.locator('[data-node-id][data-lit]')).to_have_count(2)
        self.assertTrue(viewport.evaluate("""v=>{
          let r=v.getBoundingClientRect();
          let count=[...v.querySelectorAll('[data-node-id][data-lit]')].filter(el=>{
            const a=el.getBoundingClientRect();
            return a.right<=r.left||a.bottom<=r.top||a.left>=r.right||a.top>=r.bottom;
          }).length;
          return count===document.querySelectorAll('[data-preview]').length;
        }"""))
        page.mouse.move(8,8)
        expect(page.locator('[data-preview]')).to_have_count(0)
        root,_=self.open_atlas(page,ATLAS_PATH+'?model=h3&math=projection&op=q&level=continuity&step=3&layer=21')
        sheet=root.locator('[data-drawing]')
        expect(sheet).to_have_attribute('data-level','continuity')
        sheet.evaluate('d=>d.scrollIntoView({block:"center"})')
        carry=sheet.locator('[data-carry=video]')
        midpoint="""p=>{
          const d=p.closest('[data-drawing]'),r=d.getBoundingClientRect();
          const m=p.getPointAtLength(p.getTotalLength()*.5);
          d.scrollBy(0,m.matrixTransform(p.getScreenCTM()).y-r.top-r.height/2);
          const q=m.matrixTransform(p.getScreenCTM());return [q.x,q.y]}"""
        page.mouse.move(*carry.evaluate(midpoint))
        expect(sheet.locator('[data-wire="origin-video/update-video"]')).to_have_attribute("data-lit","wire")
        expect(sheet.locator('[data-journey][data-lit]')).to_have_count(2)
        expect(page.locator('[data-preview]')).to_have_count(0)
        page.set_viewport_size({'width':844,'height':390})
        expect(sheet.locator('[data-figure=ops]')).to_have_attribute("width","706")
        page.mouse.move(*carry.evaluate(midpoint))
        expect(sheet.locator('[data-wire="origin-video/update-video"]')).to_have_attribute("data-lit","wire")
        expect(page.locator('[data-preview]')).to_have_count(2)
        expect(page.locator('[data-preview] svg rect')).to_have_count(2)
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
