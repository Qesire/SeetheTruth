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
            expect(page.get_by_role("heading", name="模型解析", exact=True)).to_be_visible()
            page.get_by_role("link", name="注意力路由", exact=True).click()
            for title in ("Transformer Explainer", "BertViz", "FlashAttention", "PagedAttention"):
                expect(page.get_by_role("link", name=title, exact=True)).to_be_visible()
            page.get_by_role("link", name="FlashAttention", exact=True).click()
            expect(page.get_by_role("heading", name="FlashAttention", exact=True)).to_be_visible()
            self.check_outline(page, "可合并的归约")
            expect(page.get_by_role("heading", name="分批加权时，先统一单位")).to_be_visible()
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
            scroll_position = page.evaluate("window.scrollY")
            page.keyboard.press("Enter")
            drawer = page.get_by_role("dialog", name="Log-Sum-Exp")
            expect(drawer).to_be_visible()
            expect(drawer.locator(".concept-principle + .concept-analogy")).to_contain_text("最重一项")
            self.assertIn(
                "/concepts/log-sum-exp/",
                drawer.get_by_role("link", name="查看概念页").get_attribute("href"),
            )
            drawer.get_by_role("combobox", name="分数整体偏移").select_option("1000")
            drawer.get_by_role("button", name="运行微实验").click()
            expect(drawer.locator("[data-status]")).to_contain_text("5 个原生节点")
            expect(drawer.locator("dd").first).to_contain_text("1001.")
            self.assertTrue(drawer.evaluate("node => node.scrollWidth <= node.clientWidth"))
            drawer.get_by_role("checkbox", name="标记已掌握").check()
            if width == 1440:
                page.keyboard.press("Escape")
            else:
                drawer.get_by_role("button", name="关闭").tap()
            expect(drawer).not_to_be_visible()
            expect(trigger).to_be_focused()
            self.assertEqual(scroll_position, page.evaluate("window.scrollY"))

            lab = page.locator("online-attention-lab").first
            run = lab.get_by_role("button", name="运行", exact=True)
            select = lab.get_by_role("combobox", name="Key 块长")
            status = lab.get_by_role("status")
            rows = lab.locator("tbody tr")
            run.click()
            expect(status).to_contain_text("3 块")
            expect(rows).to_have_count(3)
            output = rows.last.locator("td").last.inner_text()
            merge = lab.locator("[data-last-merge]")
            expect(merge).to_contain_text("旧的总权重和加权和都乘")
            select.select_option("6")
            expect(rows).to_have_count(0)
            run.click()
            expect(status).to_contain_text("1 块")
            expect(merge).not_to_be_visible()
            expect(rows.last.locator("td").last).to_have_text(output)

            select.select_option("2")
            lab.get_by_role("checkbox", name="放大分数").check()
            run.click()
            expect(merge).to_contain_text("浮点下溢")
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
            if width == 1440:
                self.check_dashboard_and_handoff(page, base)
            self.check_wan_review(page, base, width)
            self.check_wan_self_attention(page, width)
            if width == 1440:
                self.check_paired_reading(page, base)
            self.check_ffn_lessons(page, base, width)
            self.check_multimodal_topic(page, base, width)
            self.assertEqual(errors, [])
        finally:
            page.close()

    def check_outline(self, page, idea):
        outline = page.locator('article > header h1 + dl[aria-label="开篇提纲"]')
        expect(outline).to_be_visible()
        expect(outline.locator("dt")).to_have_text(["数学理念", "设计原则", "成立依据"])
        expect(outline.locator("dd").first).to_have_text(idea)
        self.assertTrue(outline.evaluate(
            "node => [...node.querySelectorAll('dd')].every(item => item.textContent.trim().length > 0)"
        ))

    def check_wan_review(self, page, base, width):
        page.goto(base + "/portal/dist/tracks/video/")
        page.get_by_role("link", name="首帧固定，Wan 每一步还要重算什么？").click()
        directions = page.locator("flow-directions")
        directions.locator("[data-prior='1']").click()
        expect(directions.locator("p").first).to_contain_text("靠近乙")
        directions.locator("[data-prior='2']").click()
        expect(directions.locator("p").first).to_contain_text("靠近甲")
        directions.get_by_role("slider").press("End")
        expect(directions.locator("p").first).to_contain_text("很接近")
        trace = page.locator("wan-trace")
        cell = trace.locator('[data-row="qkv"] td').nth(2)
        expect(cell).to_have_attribute("data-kind", "none")
        trace.locator('[data-step="1"]').press("Enter")
        expect(cell).to_have_attribute("data-kind", "history")
        expect(trace.locator("[data-path]")).to_contain_text("第 0 步写回")
        trace.locator('[data-step="2"]').click()
        expect(trace.locator("[data-reads]")).to_contain_text("L 专家参数")
        trace.locator('[data-target="kv"]').click()
        expect(trace.locator("[data-path]")).to_contain_text("首层文本 K/V")
        trace.locator('[data-origin="0"]').click()
        expect(trace.locator("[data-path]")).to_contain_text("没有计算路径")
        trace.locator('[data-target="norm"]').click()
        trace.locator("[data-branch]").click()
        expect(page.locator("#denominator")).to_be_in_viewport()

        lab = page.locator("concept-experiment")
        lab.get_by_role("button", name="运行微实验").click()
        expect(lab.locator("[data-metrics]")).to_contain_text("-1.414212 → -0.8164963")
        expect(lab.locator("[data-edit]")).to_be_enabled()
        lab.locator("select").select_option("0")
        expect(lab.locator("[data-edit]")).to_be_disabled()
        lab.get_by_role("button", name="运行微实验").click()
        expect(lab.locator("[data-metrics]")).to_contain_text("-1.414212 → -1.414212")

        budget = page.locator("wan-budget")
        expect(budget.locator("[data-saved]")).to_have_text("62.82%")
        for index in (0, 2):
            budget.get_by_role("checkbox").nth(index).uncheck()
        expect(budget.locator("[data-saved]")).to_have_text("31.41%")
        budget.get_by_role("slider").press("End")
        expect(budget.locator("[data-saved]")).to_have_text("0.00%")
        page.locator("article details").evaluate_all("(items) => items.forEach(item => item.open = true)")
        expect(page.locator(".katex-error")).to_have_count(0)
        self.assertTrue(page.locator(".katex-display").evaluate_all(
            "(items) => items.length === 6 && items.every(el => el.scrollWidth <= el.clientWidth)"
        ))
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)

    def check_wan_self_attention(self, page, width):
        page.get_by_role("link", name="下一讲的首层自注意力实验").click()
        page.wait_for_url("**/questions/wan-self-attention/")
        shot = page.locator("wan-shot")
        shot.get_by_role("button", name="找同一辆车").click()
        expect(shot).to_have_attribute("data-alternate", "true")
        reach = page.locator("wan-reach")
        expect(reach.locator('[data-track="end"] .is-changed')).to_have_count(8)
        reach.get_by_role("button", name="同时关掉门控").click()
        expect(reach.locator('[data-track="out"] .is-changed')).to_have_count(8)
        expect(reach.locator('[data-track="end"] .is-changed')).to_have_count(1)
        reach.get_by_role("button", name="整行一起平移").click()
        expect(reach.locator('[data-track="out"] .is-changed')).to_have_count(0)
        expect(page.locator("wan-attention")).to_be_hidden()
        page.locator("#lab > summary").click()
        lab = page.locator("wan-attention")
        expect(lab.locator("[data-count]")).to_contain_text("1 个分数、8 个权重")
        expect(lab.locator('[data-key="2"] [data-new]')).to_have_text("14.36%")
        expect(lab.locator('[data-term="2"]')).to_have_text("+0.06756")
        expect(lab.locator("[data-write]")).to_contain_text("-0.00118")
        lab.locator("[data-query]").select_option("2")
        expect(lab.locator("[data-count]")).to_contain_text("8 个分数、8 个权重")
        lab.locator("[data-mode]").select_option("row")
        expect(lab.locator("[data-count]")).to_contain_text("0 个分数、0 个权重")
        expect(lab.locator("[data-write]")).to_contain_text("残差总变化为 +2.00000")
        lab.locator('[data-key="7"]').click()
        expect(lab.locator("[data-write]")).to_contain_text("残差总变化为 0.00000")
        lab.locator("[data-channel]").select_option("1")
        lab.locator("[data-offset]").select_option("0")
        expect(lab.locator("[data-note]")).to_contain_text("偏移为零")
        lab.locator("[data-reset]").click()
        expect(lab.locator("[data-channel]")).to_have_value("2")
        expect(lab.locator("[data-count]")).to_contain_text("1 个分数、8 个权重")
        expect(lab.locator("[data-stage]")).to_have_count(8)
        expect(lab.locator("[data-phase]")).to_have_count(14)
        expect(lab.locator(".wa-first")).to_have_attribute("data-phase", "scaled")
        lab.locator('[data-phase="scaled"] a').click()
        expect(page.locator("#softmax")).to_be_in_viewport()
        bar = lab.locator(".wa-tools").bounding_box()
        self.assertGreaterEqual(page.locator("#softmax").bounding_box()["y"], bar["y"]+bar["height"])
        lab.locator('[data-preset="row"]').click()
        expect(lab.locator("[data-count]")).to_contain_text("0 个分数、0 个权重")
        expect(lab.locator("[data-spread]")).to_contain_text("仅出现在位置 2 的残差")
        lab.locator('[data-preset="channel"]').click()
        lab.locator("[data-branch]").select_option("v")
        expect(lab.locator('[data-stage="projection"]')).to_contain_text("直接拆头")
        lab.locator("[data-factor]").select_option("4")
        expect(lab.locator('[data-stage="projection"]')).to_contain_text("输入 4 的变化")
        lab.locator("[data-amplitude]").press("End")
        expect(lab.locator("[data-full]")).to_have_text("0.2774")
        expect(lab.locator("[data-local]")).to_have_text("1.0000")
        lab.locator("[data-axis]").select_option("0")
        expect(lab.locator('[data-stage="rotation"]')).to_contain_text("时间轴坐标差 0")
        lab.locator("[data-rotation]").select_option("off")
        expect(lab.locator("[data-residual]")).to_have_text("+0.00077")
        lab.locator("[data-rotation]").select_option("on")
        expect(lab.locator(".wa-matrix [data-row]")).to_have_count(16)
        lab.locator('[data-row="2"]').last.click()
        expect(lab.locator("[data-query]")).to_have_value("2")
        expect(lab.locator("[data-count]")).to_contain_text("8 个分数、8 个权重")
        lab.locator('[data-observe="other"]').click()
        expect(lab.locator("[data-ratio]")).to_have_text("1.13023")
        lab.locator("[data-order]").select_option("values")
        expect(lab.locator('[data-term="0"]')).to_have_text("+0.03574")
        expect(lab.locator('[data-term="2"]')).to_have_text("+0.06756")
        expect(lab.locator("[data-projected]")).to_have_text("+0.00364")
        lab.locator("[data-gate]").select_option("-1")
        expect(lab.locator("[data-residual]")).to_have_text("+0.00118")
        lab.locator("[data-gate]").select_option("0")
        expect(lab.locator("[data-residual]")).to_have_text("0.00000")
        lab.locator('[data-stage="write"] [data-observe]').click()
        expect(lab.locator("[data-residual]")).to_have_text("+2.00000")
        lab.locator("[data-reset]").click()
        lab.locator("[data-merge]").select_option("skew")
        expect(lab.locator("[data-mass-only]")).to_have_text("2.00000")
        expect(lab.locator("[data-restored]")).to_have_text("1.66667")
        lab.locator("[data-merge]").select_option("live")
        expect(lab.locator("[data-restored]")).to_have_text("0.69820")
        lab.locator("[data-inspect] summary").click()
        expect(lab.locator("[data-node-id] option")).to_have_count(51)
        expect(lab.locator("[data-tensor-delta]")).to_have_text("-0.00118")
        lab.locator("[data-node-id]").select_option("attention_input")
        lab.locator('[data-index="12"]').click()
        expect(lab.locator("[data-tensor-delta]")).to_have_text("+2.00000")
        lab.locator("[data-node-id]").select_option("q_view")
        lab.locator('[data-index="47"]').click()
        expect(lab.locator("[data-tensor]")).to_contain_text("[0, 7, 0, 5]")
        lab.locator("[data-node-id]").select_option("loss")
        expect(lab.locator("[data-index]")).to_have_count(1)
        lab.locator("[data-inspect] summary").click()
        frequencies = page.locator("wan-frequency")
        frequencies.locator("..").locator("summary").click()
        detail = frequencies.locator("[data-detail]")
        expect(detail).to_contain_text("高度轴 · 轴内编号 0，每格 1.000000")
        frequencies.get_by_role("slider").first.press("ArrowLeft")
        expect(detail).to_contain_text("时间轴 · 轴内编号 21")
        frequencies.locator('[data-start="43"]').click()
        expect(detail).to_contain_text("宽度轴 · 轴内编号 0，每格 1.000000")
        frequencies.get_by_role("slider").last.press("Home")
        expect(detail).to_contain_text("相对转角 -20.000000")
        page.locator("article details").evaluate_all("(items) => items.forEach(item => item.open = true)")
        expect(page.locator(".katex-error")).to_have_count(0)
        self.assertTrue(page.locator(".katex-display").evaluate_all(
            "(items) => items.length === 12 && items.every(el => el.scrollWidth <= el.clientWidth)"
        ))
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)
        if width == 1440:
            lab.locator("[data-reset]").click()
            expect(detail).to_contain_text("高度轴 · 轴内编号 0")
            lab.locator("[data-rotation]").select_option("off")
            lab.locator("[data-gate]").select_option("-1")
            lab.locator("[data-edit]").click()
            page.wait_for_url("**/learn.html?portal=edit-graph")
            expect(page.locator("#status")).to_contain_text("可编辑图")
            graph = page.evaluate("SeetheTruthUnifiedWorkbench.inspect().graph")
            self.assertEqual(len(graph["nodes"]), 51)
            self.assertEqual(page.evaluate("g => SeetheTruthGraphLayout.metrics(g).overlap", graph), [])
            source = next(n for n in graph["nodes"] if n["id"] == "attention_input")
            self.assertEqual(source["kind"], "nd_parameter")
            self.assertEqual(next(n for n in graph["nodes"] if n["id"]=="q_rope")["kind"], "nd_scale")
            self.assertEqual(next(n for n in graph["nodes"] if n["id"]=="e2")["kind"], "nd_parameter")
            page.locator("#studyMode").select_option("numeric")
            page.locator("#run").click()
            self.assertTrue(page.evaluate("SeetheTruthUnifiedWorkbench.inspectAccepted().numericOk"))

    def check_paired_reading(self, page, base):
        page.goto(base + "/portal/dist/questions/wan-cross-attention/")
        shot = page.locator("wan-shot")
        shot.get_by_role("button", name="向右跟拍").click()
        expect(shot.locator("p")).to_contain_text("路面标线一起向左")
        reach = page.locator("wan-reach")
        queries = reach.locator('[data-track="q"] .is-changed')
        expect(queries).to_have_count(1)
        reach.locator('[data-action="video"]').click()
        expect(queries).to_have_count(8)
        reach.locator('[data-action="text"]').click()
        expect(queries).to_have_count(0)
        expect(reach.locator('[data-track="end"] .is-changed')).to_have_count(8)
        page.get_by_role("link", name="H3 的音视频生成", exact=True).click()
        clocks = page.locator("h3-clocks")
        clocks.get_by_role("button", name="较晚经过").click()
        moment = clocks.locator(".h3-film i").first
        position = moment.evaluate("el => getComputedStyle(el).left")
        clocks.get_by_role("slider").press("End")
        expect(clocks.locator("p")).to_contain_text("到达终点")
        self.assertEqual(position, moment.evaluate("el => getComputedStyle(el).left"))
        clocks.get_by_role("button", name="只推迟鸣笛").click()
        expect(clocks.locator("[data-sync]")).to_contain_text("声音相对画面滞后")
        clocks.get_by_role("button", name="只推迟过灯").click()
        expect(clocks.locator("[data-sync]")).to_contain_text("声音就提前了")
        page.get_by_role("link", name="进入 H3 的单流主干").click()
        shares = page.locator("h3-shares")
        band = shares.locator(".h3-dist").last.locator(".band-2")
        shares.locator('[data-test="original"]').click()
        before = band.bounding_box()["width"]
        shares.locator('[data-test="prune"]').click()
        self.assertGreater(band.bounding_box()["width"], before)
        expect(shares.locator("[data-audio-read]")).to_have_text("保持原样")
        shares.locator('[data-test="restore"]').click()
        expect(shares.locator("[data-audio-share]")).to_have_text("与原来相同")
        expect(shares.locator("[data-video-content]")).to_have_text("只有车头")
        expect(shares.locator(".h3-dist").first.locator("b")).to_have_text(["车头", "灯杆"])
        expect(shares.locator(".h3-dist").last.locator("b")).to_have_text(["车头"])
        compare = page.locator("wan-h3-compare")
        compare.locator('[data-edit-row="text"]').click()
        compare.locator('[data-moment="read"]').click()
        expect(compare.locator('[data-reading]')).to_contain_text("首轮联合注意力")
        expect(compare.locator('[data-model="wan"] [data-current="yes"]').first).to_have_text("尚未接入")
        expect(compare.locator('[data-model="h3"] [data-current="yes"]').first).to_have_text("直接读取")
        expect(page.locator(".research-comparison table")).to_have_count(2)
        group = page.locator("stream-reading")
        for pair in ["0,1","2,3","1,2"]:
            group.locator(f'[data-pair="{pair}"]').click()
            self.assertEqual(group.locator("[data-view]:visible").evaluate_all(
                "items => items.map(el => el.dataset.view)"
            ), pair.split(","))
            if pair == "0,1":
                affected = group.locator('[data-view="0"] [data-node="output"][data-active="true"]')
                expect(affected).to_have_count(1)
                group.locator('[data-source="text"]').click()
                expect(affected).to_have_count(2)
            elif pair == "2,3":
                group.locator('[data-source="audio"]').click()
                expect(group.locator('[data-view="2"] [data-node="output"][data-active="true"]')).to_have_count(0)
                expect(group.locator('[data-view="3"] [data-node="output"][data-active="true"]')).to_have_count(4)
            else:
                expect(group.locator('[data-source="video"]')).to_have_attribute("aria-pressed","true")

    def check_ffn_lessons(self, page, base, width):
        # Start from the video index so this also checks discoverability.
        for slug in ("wan-ffn", "h3-ffn", "ffn-interventions"):
            page.goto(base + "/portal/dist/tracks/video/")
            page.locator(f'a[href$="/questions/{slug}/"]').first.click()
            expect(page.locator("article.wan-note")).to_be_visible()
            expect(page.locator(".katex-error")).to_have_count(0)
            self.ffn_checks(page, slug)
            self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)

    def ffn_checks(self, page, slug):
        if slug == "wan-ffn":
            local = page.locator("wan-write[data-mode=local]")
            write = page.locator("wan-write[data-mode=write]")
            local.locator("[data-gate=off]").click()
            expect(local.locator("[data-row=car][data-stage=gated]")).to_have_attribute("data-changed", "false")
            expect(local.locator("[data-row=lamp][data-stage=next]")).to_have_attribute("data-changed", "true")
            local.locator("[data-edit=hidden]").click()
            expect(local.locator("[data-row=car][data-stage=output]")).to_have_attribute("data-changed", "false")
            expect(local.locator("[data-row=lamp][data-stage=next]")).to_have_attribute("data-changed", "false")
            local.locator("[data-edit=shift]").click()
            expect(local.locator("[data-row=car][data-stage=output]")).to_have_attribute("data-changed", "true")
            expect(local.locator("[data-row=lamp][data-stage=next]")).to_have_attribute("data-changed", "false")
            before = write.locator("[data-vector=before]")
            after = write.locator("[data-vector=difference]")
            expect(after).to_have_attribute("data-zero", "true")
            write.locator("[data-drop=first]").click()
            expect(after).to_have_attribute("data-zero", "false")
            write.locator("[data-gate=off]").click()
            expect(before).to_have_attribute("data-zero", "false")
            expect(after).to_have_attribute("data-zero", "true")
            write.locator("[data-gate=on]").click()
            write.locator("[data-drop=both]").click()
            write.get_by_role("slider").press("End")
            expect(after).to_have_attribute("data-zero", "false")
            write.locator("[data-equal]").click()
            expect(after).to_have_attribute("data-zero", "true")
            write.locator("[data-direction=same]").click()
            expect(after).to_have_attribute("data-zero", "false")
            expect(local.locator("[data-gate=off]")).to_have_attribute("aria-pressed", "true")
        elif slug == "h3-ffn":
            order = page.locator("h3-relay[data-hr-mode=order]")
            for target, count in (("feed", 1), ("out", 2), ("next", 2), ("feed", 1)):
                order.locator(f"[data-hr-target={target}]").click()
                expect(order.locator("[data-hr-verdict=possible]")).to_have_count(count)
            relay = page.locator("h3-relay[data-hr-mode=relay]")
            for source in ("video", "audio", "text"):
                relay.locator(f"[data-hr-source={source}]").click()
                relay.locator("[data-hr-depth=last]").click()
                lit = relay.locator("[data-hr-prediction][data-hr-lit=true]")
                expect(lit).to_have_count(0 if source == "text" else 1)
                if source != "text":
                    expect(lit).to_have_attribute("data-hr-prediction", source)
                relay.locator("[data-hr-depth=penultimate]").click()
                expect(lit).to_have_count(2)
        else:
            cut = page.locator("ffn-intervention[data-probe=cut]")
            cut.locator("[data-action=activation]").click()
            expect(cut.locator("[data-state=cut]")).to_have_count(3)
            expect(cut.locator("[data-term='1'][data-state=kept]")).to_have_count(3)
            cut.locator("[data-action=gate]").click()
            expect(cut.locator("[data-equation='2'] [data-state=kept]")).to_have_count(1)
            expect(cut.locator("[data-term='1'][data-state=kept]")).to_have_count(2)
            read = page.locator("ffn-intervention[data-probe=read]")
            changed = read.locator("[data-profile][data-changed=true]")
            expect(changed).to_have_count(2)
            read.locator("[data-action=before]").click()
            expect(changed).to_have_count(3)
            read.locator("[data-reset]").click()
            expect(changed).to_have_count(0)
            read.get_by_role("slider").press("Home")
            read.locator("[data-action=after]").click()
            expect(changed).to_have_count(2)
            expect(read.locator("[data-profile='1']")).to_have_attribute("data-changed", "false")
            read.locator("[data-action=split]").click()
            expect(changed).to_have_count(3)

    def check_multimodal_topic(self, page, base, width):
        page.goto(base + "/portal/dist/tracks/video/")
        title = "H3 单流多模态 DiT 的执行与稀疏机制"
        page.get_by_role("link", name=title, exact=True).click()
        expect(page.get_by_role("heading", name=title)).to_be_visible()
        flow = page.locator("h3-execution-flow")
        expect(flow).to_be_visible()
        expect(flow.locator("[data-step]")).to_have_count(12)
        flow.locator('[data-step="rope"]').click()
        expect(flow.locator("[data-stage-title]")).to_contain_text("原位置")
        page.get_by_text("查看相邻模型的条件路径与任务定义", exact=True).click()
        comparison = page.get_by_role("region", name="架构对照表")
        expect(comparison.get_by_role("table")).to_be_visible()
        if width < 600:
            comparison.focus()
            expect(comparison).to_be_focused()
            self.assertTrue(comparison.evaluate("node => node.scrollWidth > node.clientWidth"))
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)
        expect(page.locator(".katex-error")).to_have_count(0)
        expect(page.get_by_role("link", name="MoNL", exact=True)).to_be_visible()
        expect(page.get_by_role("link", name="SparkStreamer", exact=True)).to_be_visible()
        page.get_by_role("link", name="逐块加载与在线归约", exact=True).click()
        self.check_attention_bits(page, width)
        page.get_by_role("link", name="返回单流扩散专题").click()
        page.get_by_role("link", name="块评分、池化与功能稳定的推导", exact=True).click()
        self.check_block_attention(page, width)
        page.get_by_role("link", name="返回单流扩散专题").click()
        page.get_by_role("link", name="执行时间轴", exact=True).click()
        self.check_functional_timeline(page, width)
        page.get_by_role("link", name="返回单流扩散专题").click()
        page.get_by_role("link", name="原生几何页", exact=True).click()
        self.check_token_geometry(page, width)
        page.get_by_role("link", name="返回单流扩散专题").click()
        page.get_by_text("查看相邻模型的条件路径与任务定义", exact=True).click()
        comparison.get_by_role("link", name="daVinci-MagiHuman", exact=True).click()
        self.check_outline(page, "序列拼接使异质 token 共享注意力")
        expect(page.get_by_role("heading", name="来源")).to_be_visible()

    def check_block_attention(self, page, width):
        expect(page.get_by_role("heading", name="H3 稀疏注意力的选择、归约与功能")).to_be_visible()
        for section in ("块稀疏怎样执行，粗到细又发生在哪里？", "模态纯净块由什么决定？",
                        "H3、FLUX 和 Wan 的序列怎样交互？", "如何让块评分考虑 RoPE？"):
            expect(page.get_by_role("heading", name=section, exact=True)).to_be_visible()
        expect(page.get_by_role("table").get_by_role("rowheader", name="FLUX.1")).to_be_visible()
        expect(page.get_by_role("region", name="物理块对照")).to_contain_text("3 个文本与 1 个音频 token")
        expect(page.locator("article")).to_contain_text("7.524")
        expect(page.locator(".katex-error")).to_have_count(0)
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)

    def check_token_geometry(self, page, width):
        expect(page.get_by_role("heading", name="H3 原生几何、展平与重排")).to_be_visible()
        exhibit = page.locator("h3-geometry")
        status = exhibit.get_by_role("status")
        expect(status).to_contain_text("32 个视频 token")
        expect(status).to_contain_text("0.75 秒")
        expect(exhibit.locator('[data-field="video"]')).to_contain_text("行 7117")
        expect(exhibit.locator('[data-field="right"]')).to_contain_text("行 443")
        expect(exhibit.locator('[data-field="route"]')).to_have_text("98")
        mode = exhibit.get_by_role("combobox", name="查看怎样分块")
        mode.select_option("stripe")
        expect(status).to_contain_text("9072 个视频 token")
        expect(status).to_contain_text("横条 1")
        frame = exhibit.get_by_role("spinbutton", name="潜帧")
        frame.fill("1")
        exhibit.get_by_role("spinbutton", name="行", exact=True).fill("0")
        exhibit.get_by_role("spinbutton", name="列", exact=True).fill("0")
        mode.select_option("cube")
        expect(status).to_contain_text("64 个视频 token")
        expect(exhibit.locator('[data-field="video"]')).to_contain_text("行 1826")
        expect(exhibit.locator('[data-field="left"]')).to_contain_text("行 10")
        frame.fill("72")
        self.assertTrue(frame.evaluate("input => input.validity.rangeOverflow"))
        expect(exhibit.get_by_role("alert")).to_contain_text("潜帧可选 0–71")
        expect(exhibit.locator('[data-field="video"]')).to_contain_text("行 1826")
        frame.fill("6")
        expect(exhibit.get_by_role("alert")).not_to_be_visible()
        expect(page.locator(".katex-error")).to_have_count(0)
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)

    def check_functional_timeline(self, page, width):
        expect(page.get_by_role("heading", name="沿源码切分运行时间轴")).to_be_visible()
        timeline = page.locator("functional-timeline")
        expected = {
            "rope": (("coords", "rope"), ("layout", "plan", "audioIn", "qk")),
            "value": (("packed", "audioIn", "modulation", "value"), ("coords", "rope", "qk")),
            "attention": (("qk", "value", "rope", "attention"), ("hidden", "videoPred", "audioPred")),
            "videoPred": (("audioIn", "hidden", "videoPred"), ("audioPred", "videoNext", "audioNext")),
            "videoNext": (("audioIn", "videoPred", "videoNext"), ("audioClock", "audioPred", "audioNext", "followingVideo")),
            "checkpoint": (("audioClock", "audioPred", "audioNext", "videoNext"), ("followingVideo",)),
            "followingVideo": (("audioIn", "audioPred", "audioNext", "videoNext", "followingVideo"), ()),
        }
        select = timeline.get_by_role("combobox", name="追踪哪个中间结果？")
        expect(select).to_have_value("videoNext")
        for cut, (needed, outside) in expected.items():
            select.select_option(cut)
            for node in needed:
                expect(timeline.locator(f'[data-node="{node}"]')).to_have_attribute("data-needed", "true")
            for node in outside:
                expect(timeline.locator(f'[data-node="{node}"] .outside')).to_be_visible()
            targets = timeline.locator('[data-target="true"]')
            target_ids = targets.evaluate_all("items => items.map(item => item.dataset.node)")
            self.assertEqual(target_ids, ["videoNext", "audioNext"] if cut == "checkpoint" else [cut])
        expect(timeline.get_by_role("status")).to_contain_text("本步写出的音频 latent")
        expect(page.locator(".katex-error")).to_have_count(0)
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)

    def check_attention_bits(self, page, width):
        expect(page.get_by_role("heading", name="手演一次单流去噪")).to_be_visible()
        expect(page.get_by_role("heading", name="3. 决定这一格能看哪些内容")).to_be_visible()
        lab = page.locator("attention-bit-lab")
        expect(lab).not_to_be_visible()
        page.get_by_text("展开核对实验", exact=True).click()
        bit = lab.get_by_role("combobox", name="翻转音频 Key 的位")
        audio = lab.get_by_role("checkbox", name="允许读取音频行")
        output = lab.locator("[data-output]")
        run = lab.get_by_role("button", name="运行这一行")
        run.click()
        expect(output).to_have_text("2.7283507")
        bit.select_option("15")
        run.click()
        expect(lab.locator("[data-word]")).to_have_text("0xBC00")
        expect(output).to_have_text("1.4660872")
        audio.uncheck()
        run.click()
        expect(lab.locator("[data-route]")).to_have_text("101₂")
        expect(output).to_have_text("1")
        bit.select_option("14")
        audio.check()
        run.click()
        expect(lab.get_by_role("status")).to_contain_text("非有限值")
        audio.uncheck()
        run.click()
        expect(output).to_have_text("1")
        expect(page.locator(".katex-error")).to_have_count(0)
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)

    def check_dashboard_and_handoff(self, page, base):
        page.goto(base + "/portal/dist/")
        dashboard = page.locator("reading-dashboard")
        expect(dashboard.get_by_role("link", name="FlashAttention", exact=True)).to_be_visible()
        expect(dashboard.get_by_role("link", name="矩阵分块", exact=True)).to_be_visible()
        expect(dashboard.get_by_role("link", name="Log-Sum-Exp", exact=True)).not_to_be_visible()
        tiling = dashboard.locator('[data-recent="paper:flash-attention"] [data-concept="concept:matrix-tiling"]')
        expect(tiling.locator("[data-state]")).to_have_text("未查阅")

        dashboard.get_by_role("link", name="FlashAttention", exact=True).click()
        page.get_by_role("button", name="Log-Sum-Exp", exact=True).click()
        drawer = page.get_by_role("dialog", name="Log-Sum-Exp")
        expect(drawer.get_by_role("checkbox", name="标记已掌握")).to_be_checked()
        drawer.get_by_role("combobox", name="分数整体偏移").select_option("-1000")
        drawer.get_by_role("button", name="运行微实验").click()
        edit = drawer.get_by_role("button", name="用当前参数打开可编辑图")
        expect(edit).to_be_enabled()
        edit.click()
        page.wait_for_url("**/learn.html?portal=edit-graph")
        expect(page.locator("#status")).to_contain_text("可编辑图")
        loaded = page.evaluate("SeetheTruthUnifiedWorkbench.inspect().graph")
        self.assertEqual(len(loaded["nodes"]), 5)
        projection = next(node for node in loaded["nodes"] if node["id"] == "projection")
        self.assertEqual(projection["params"]["values"][-1], [-10, -10, -10])
        page.locator("#studyMode").select_option("numeric")
        page.locator("#run").click()
        self.assertTrue(page.evaluate("SeetheTruthUnifiedWorkbench.inspectAccepted().numericOk"))
        page.locator('#blocks [data-node="projection"]').click()
        matrix = page.locator("#parameterMatrix")
        matrix.fill("[[1,0,0],[0,1,0],[0,0,1],[10,10,10]]")
        matrix.press("Tab")
        page.locator("#run").click()
        with page.expect_download():
            branch = page.evaluate("SeetheTruthObservationPanel.forkSnapshot()")
        self.assertIsNotNone(branch["parent"])
        changed = next(node for node in branch["input"]["nodes"] if node["id"] == "projection")
        self.assertEqual(changed["params"]["values"][-1], [10, 10, 10])
        self.assertIsNone(page.evaluate(
            "sessionStorage.getItem(SeetheTruthObservationSnapshots.HANDOFF_KEY)"
        ))

        page.goto(base + "/portal/dist/papers/flash-attention/records/")
        upload = page.get_by_label("选择 JSON 文件")
        expect(upload).to_be_enabled()
        upload.set_input_files({
            "name": "modified-branch.json",
            "mimeType": "application/json",
            "buffer": json.dumps(branch).encode("utf8"),
        })
        expect(page.get_by_role("heading", name="modified-branch")).to_be_visible()
        expect(page.locator("[data-reading]")).to_contain_text("原引擎复跑一致")
        expect(page.get_by_role("heading", name="状态显微镜")).not_to_be_visible()

        page.goto(base + "/portal/dist/library/")
        page.get_by_role("searchbox", name="搜索 150 个算子").fill("rope2d")
        expect(page.locator("[data-operator]:visible")).to_have_count(1)
        page.get_by_role("link", name="LoRA", exact=True).click()
        self.check_outline(page, "用矩阵因子化约束更新的秩")
        expect(page.get_by_role("heading", name="给原混音加一条旁路")).to_be_visible()
        page.get_by_role("button", name="SVD 奇异值分解", exact=True).click()
        svd = page.get_by_role("dialog", name="SVD 奇异值分解")
        expect(svd.locator(".concept-analogy")).to_contain_text("椭圆变为线段")
        svd.get_by_role("button", name="运行微实验").click()
        expect(svd.locator("[data-status]")).to_contain_text("5 个原生节点")
        expect(svd.locator("dd").last).to_have_text("2")

        for slug, title, idea in (
            ("paged-attention", "像查分箱存放的连续档案", "间接寻址分离逻辑位置与物理地址"),
            ("roformer", "两根指针一起转", "平移的正交表示与内积不变性"),
        ):
            page.goto(base + f"/portal/dist/papers/{slug}/")
            self.check_outline(page, idea)
            expect(page.get_by_role("heading", name=title)).to_be_visible()
            expect(page.locator(".katex-error")).to_have_count(0)

        page.goto(base + "/portal/dist/observatory/")
        for title in ("Transformer Explainer", "LLM Visualization", "TorchLens", "marimo"):
            expect(page.get_by_role("link", name=title, exact=True)).to_be_visible()
        page.goto(base + "/portal/dist/primitives/attention-routing/")
        page.get_by_role("button", name="RoPE 旋转矩阵", exact=True).click()
        rope = page.get_by_role("dialog", name="RoPE 旋转矩阵")
        rope.get_by_role("combobox", name="位置偏移").select_option("4")
        rope.get_by_role("button", name="运行微实验").click()
        expect(rope.locator("[data-status]")).to_contain_text("4 个原生节点")
        expect(rope.locator("dd").nth(2)).to_have_text("25，25")
        dot = rope.locator("dd").last.inner_text()
        expect(rope.locator("dd").last).to_have_text("13.50756")
        first = rope.locator("dd").first.inner_text()
        rope.get_by_role("combobox", name="位置偏移").select_option("0")
        rope.get_by_role("button", name="运行微实验").click()
        expect(rope.locator("dd").last).to_have_text(dot)
        expect(rope.locator("dd").first).not_to_have_text(first)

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
