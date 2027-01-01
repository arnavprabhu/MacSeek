#!/usr/bin/env python3
"""Playwright layout verification for responsive header in web/index.html.

Verifies zero horizontal overflow, unclipped AUTH REQUIRED status text,
readable #model width, and 44px touch targets across 320px, 360px, 420px,
421px, 560px, and 561px viewports (plus 320x256 short viewport and 200% text
scaling) with #newchat armed as CONFIRM?, as well as desktop 1280x800 at 100%
and 200% text scaling with populated CTX and LAST telemetry.
"""

import argparse
import functools
import http.server
import json
import os
import pathlib
import socketserver
import sys
import threading

from playwright.sync_api import sync_playwright

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
SAMPLE_MODEL = "DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_static_server(directory: pathlib.Path):
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def measure_viewport(page, width: int, height: int, font_scale_pct: int = 100, screenshot_path: str | None = None):
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate(
        """({ model, fontScale }) => {
            document.documentElement.style.fontSize = fontScale + "%";
            const phase = document.getElementById("phase");
            phase.textContent = "AUTH REQUIRED";
            const modelEl = document.getElementById("model");
            modelEl.textContent = model;
            const ctx = document.getElementById("ctx");
            ctx.textContent = "12,345";
            const ctxmax = document.getElementById("ctxmax");
            ctxmax.textContent = "200,000";
            const lastspeed = document.getElementById("lastspeed");
            lastspeed.textContent = "42.3 tok/s";
            const newchat = document.getElementById("newchat");
            newchat.textContent = "CONFIRM?";
            newchat.dataset.confirm = "true";
        }""",
        {"model": SAMPLE_MODEL, "fontScale": font_scale_pct},
    )
    page.wait_for_timeout(50)

    metrics = page.evaluate(
        """() => {
            const header = document.querySelector("header");
            const brand = document.querySelector("header .brand");
            const status = document.querySelector("header .status");
            const statusFirst = document.querySelector("header .status > span:first-child");
            const model = document.getElementById("model");
            const ctxSpan = document.querySelector("header .status > span:nth-child(3)");
            const lastSpan = document.querySelector("header .status > span:nth-child(4)");
            const acts = document.querySelector("header .acts");
            const newchat = document.getElementById("newchat");
            const settings = document.getElementById("togglesettings");
            const r = (el) => {
                const b = el.getBoundingClientRect();
                return { top: b.top, bottom: b.bottom, left: b.left, right: b.right, width: b.width, height: b.height };
            };
            const spanMetrics = (el) => ({
                ...r(el),
                display: getComputedStyle(el).display,
                clientWidth: el.clientWidth,
                scrollWidth: el.scrollWidth,
            });
            return {
                innerWidth: window.innerWidth,
                docScrollWidth: document.documentElement.scrollWidth,
                header: r(header),
                brand: r(brand),
                acts: r(acts),
                status: {
                    ...r(status),
                    clientWidth: status.clientWidth,
                    scrollWidth: status.scrollWidth,
                },
                statusFirst: spanMetrics(statusFirst),
                model: spanMetrics(model),
                ctxSpan: spanMetrics(ctxSpan),
                lastSpan: spanMetrics(lastSpan),
                newchatHeight: r(newchat).height,
                settingsHeight: r(settings).height,
            };
        }"""
    )

    if screenshot_path:
        page.screenshot(path=screenshot_path, full_page=False)

    return metrics


def assert_metrics(width: int, height: int, m: dict, font_scale_pct: int = 100):
    tag = f"{width}x{height}@{font_scale_pct}%"
    assert m["docScrollWidth"] <= m["innerWidth"], (
        f"[{tag}] horizontal overflow: scrollWidth={m['docScrollWidth']} > innerWidth={m['innerWidth']}"
    )
    # AUTH REQUIRED must not be clipped at 100% scale (allow 1px subpixel rounding).
    assert m["statusFirst"]["scrollWidth"] <= m["statusFirst"]["clientWidth"] + 1, (
        f"[{tag}] AUTH REQUIRED clipped: scrollWidth={m['statusFirst']['scrollWidth']} > "
        f"clientWidth={m['statusFirst']['clientWidth']}"
    )
    # #model must be visible and never a narrow sliver.
    assert m["model"]["display"] != "none", f"[{tag}] #model must not be display: none"
    assert m["model"]["width"] >= 120, (
        f"[{tag}] #model too narrow: width={m['model']['width']:.1f}px (expected >= 120px)"
    )
    # Touch target height >= 44px on narrow/tablet viewports (<= 860px) and >= 24px on desktop.
    min_target = 44 if width <= 860 else 24
    assert m["newchatHeight"] >= min_target, f"[{tag}] #newchat height={m['newchatHeight']:.1f}px < {min_target}px"
    assert m["settingsHeight"] >= min_target, f"[{tag}] #togglesettings height={m['settingsHeight']:.1f}px < {min_target}px"

    if width <= 560:
        # At 100% font scale, brand and acts share row 1; at 200% scale on 320px, acts may wrap cleanly.
        if font_scale_pct == 100:
            assert abs(m["brand"]["top"] - m["acts"]["top"]) <= 1, (
                f"[{tag}] brand (top={m['brand']['top']}) and acts (top={m['acts']['top']}) should share row 1"
            )
        assert m["status"]["top"] >= m["brand"]["bottom"] - 1, (
            f"[{tag}] status (top={m['status']['top']}) should sit below brand (bottom={m['brand']['bottom']})"
        )
        assert m["status"]["top"] >= m["acts"]["bottom"] - 1, (
            f"[{tag}] status (top={m['status']['top']}) should sit below acts (bottom={m['acts']['bottom']})"
        )
        assert abs(m["status"]["width"] - width) <= 2, (
            f"[{tag}] status width={m['status']['width']:.1f} should span viewport width {width}"
        )
    elif width <= 1020:
        # Above 560px (561px..1020px), brand, status, and acts share a single row.
        assert abs(m["brand"]["top"] - m["status"]["top"]) <= 1, (
            f"[{tag}] brand and status should share row 1 at {width}px"
        )
        assert abs(m["brand"]["top"] - m["acts"]["top"]) <= 1, (
            f"[{tag}] brand and acts should share row 1 at {width}px"
        )
        assert m["model"]["width"] >= 150, (
            f"[{tag}] #model width={m['model']['width']:.1f}px at {width}px (expected >= 150px)"
        )
    else:
        # Desktop (> 1020px): all four status cells stay visible and unclipped, wrapping cleanly when scaled.
        assert abs(m["brand"]["top"] - m["status"]["top"]) <= 1, (
            f"[{tag}] brand and status should share top edge at {width}px"
        )
        assert abs(m["brand"]["top"] - m["acts"]["top"]) <= 1, (
            f"[{tag}] brand and acts should share top edge at {width}px"
        )
        assert m["status"]["scrollWidth"] <= m["status"]["clientWidth"] + 1, (
            f"[{tag}] header .status horizontally clipped: scrollWidth={m['status']['scrollWidth']} > "
            f"clientWidth={m['status']['clientWidth']}"
        )
        min_model_px = 10 * 16 * (font_scale_pct / 100.0) - 1
        assert m["model"]["width"] >= min_model_px, (
            f"[{tag}] #model too narrow: width={m['model']['width']:.1f}px (expected >= {min_model_px:.1f}px)"
        )
        for label, span in (("CTX", m["ctxSpan"]), ("LAST", m["lastSpan"])):
            assert span["display"] != "none", f"[{tag}] {label} span must be visible on desktop"
            assert span["width"] > 0 and span["height"] > 0, f"[{tag}] {label} span has empty box"
            assert span["scrollWidth"] <= span["clientWidth"] + 1, (
                f"[{tag}] {label} span clipped: scrollWidth={span['scrollWidth']} > clientWidth={span['clientWidth']}"
            )
            assert span["right"] <= m["status"]["right"] + 1, (
                f"[{tag}] {label} span overflows header .status: right={span['right']:.1f} > "
                f"status.right={m['status']['right']:.1f}"
            )
        if font_scale_pct == 100:
            assert abs(m["statusFirst"]["top"] - m["lastSpan"]["top"]) <= 1, (
                f"[{tag}] all four status cells should fit on one row at 100% desktop scale"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshot-dir", default=None, help="Optional directory to save verification screenshots")
    args = parser.parse_args()

    httpd, port = start_static_server(WEB_DIR)
    url = f"http://127.0.0.1:{port}/index.html"
    chrome_path = "/usr/bin/google-chrome"
    launch_kwargs = {"headless": True, "args": ["--no-sandbox"]}
    if os.path.exists(chrome_path):
        launch_kwargs["executable_path"] = chrome_path

    results = {}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            context = browser.new_context()
            page = context.new_page()

            # Stub API endpoints so the page loads cleanly without a live MacSeek backend.
            page.route(
                "**/props",
                lambda route: route.fulfill(
                    status=401,
                    content_type="application/json",
                    body=json.dumps({"error": {"message": "unauthorized"}}),
                ),
            )
            page.route(
                "**/v1/**",
                lambda route: route.fulfill(
                    status=401,
                    content_type="application/json",
                    body=json.dumps({"error": {"message": "unauthorized"}}),
                ),
            )

            page.goto(url, wait_until="domcontentloaded")

            viewports = [
                (320, 640, 100),
                (360, 640, 100),
                (420, 640, 100),
                (421, 640, 100),
                (560, 640, 100),
                (561, 640, 100),
                (320, 256, 100),
                (320, 640, 200),
                (1280, 800, 100),
                (1280, 800, 200),
            ]
            for w, h, scale in viewports:
                shot = None
                if args.screenshot_dir:
                    if scale == 100 and (w, h) in {(320, 640), (421, 640), (560, 640), (561, 640)}:
                        os.makedirs(args.screenshot_dir, exist_ok=True)
                        shot = os.path.join(args.screenshot_dir, f"header_{w}x{h}.png")
                    elif (w, h) == (1280, 800):
                        os.makedirs(args.screenshot_dir, exist_ok=True)
                        shot = os.path.join(args.screenshot_dir, f"header_{w}x{h}_{scale}.png")
                m = measure_viewport(page, w, h, font_scale_pct=scale, screenshot_path=shot)
                assert_metrics(w, h, m, font_scale_pct=scale)
                key = f"{w}x{h}@{scale}%"
                results[key] = {
                    "docScrollWidth": m["docScrollWidth"],
                    "statusFirstW": round(m["statusFirst"]["width"], 1),
                    "statusFirstScrollW": m["statusFirst"]["scrollWidth"],
                    "modelW": round(m["model"]["width"], 1),
                    "statusTop": round(m["status"]["top"], 1),
                    "brandBottom": round(m["brand"]["bottom"], 1),
                }
                print(
                    f"PASS {key}: overflow={m['docScrollWidth']}/{m['innerWidth']}, "
                    f"phase={m['statusFirst']['clientWidth']}px(scroll {m['statusFirst']['scrollWidth']}px), "
                    f"model={m['model']['width']:.1f}px, statusTop={m['status']['top']:.1f}px"
                )

            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()

    print(f"All {len(results)} responsive header checks passed.")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
