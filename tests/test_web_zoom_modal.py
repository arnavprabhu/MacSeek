#!/usr/bin/env python3
"""Playwright layout verification for #zoom-modal preview containment in web/index.html.

Verifies zero top-clipping, uncollapsed .zoom-bar header, frame containment
within the dialog viewport, preserved aspect ratios, natural sizing for small
images, and desktop centering across short and desktop viewports for landscape,
portrait, wide, and small images.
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

IMAGES = [
    ("landscape", 1600, 900),
    ("portrait", 600, 1200),
    ("wide", 2000, 300),
    ("small", 120, 80),
]

VIEWPORTS = [
    (320, 256, 100),
    (640, 360, 100),
    (800, 360, 100),
    (1280, 400, 200),
    (1280, 800, 100),
    (1440, 900, 100),
]


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_static_server(directory: pathlib.Path):
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = _ThreadingTCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def measure_zoom_case(
    page,
    width: int,
    height: int,
    font_scale_pct: int,
    img_label: str,
    img_w: int,
    img_h: int,
    screenshot_path: str | None = None,
):
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate(
        """async ({ fontScale, imgLabel, imgW, imgH }) => {
            document.documentElement.style.fontSize = fontScale + "%";
            const canvas = document.createElement("canvas");
            canvas.width = imgW;
            canvas.height = imgH;
            const ctx = canvas.getContext("2d");
            // Draw high-contrast monochrome border and crosshairs so clipping is visually obvious.
            ctx.fillStyle = "#f2f2f2";
            ctx.fillRect(0, 0, imgW, imgH);
            ctx.strokeStyle = "#111111";
            ctx.lineWidth = Math.max(4, Math.round(Math.min(imgW, imgH) * 0.04));
            ctx.strokeRect(ctx.lineWidth / 2, ctx.lineWidth / 2, imgW - ctx.lineWidth, imgH - ctx.lineWidth);
            // Top marker band to make any top clipping unmistakable in screenshots.
            ctx.fillStyle = "#111111";
            const bandH = Math.max(12, Math.round(imgH * 0.12));
            ctx.fillRect(0, 0, imgW, bandH);
            ctx.fillStyle = "#ffffff";
            ctx.font = `bold ${Math.max(10, Math.round(bandH * 0.6))}px monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(`TOP ${imgLabel.toUpperCase()} ${imgW}x${imgH}`, imgW / 2, bandH / 2);

            const dataUrl = canvas.toDataURL("image/png");
            const zImg = document.getElementById("zoom-img");
            const loaded = new Promise((resolve, reject) => {
                zImg.addEventListener("load", resolve, { once: true });
                zImg.addEventListener("error", () => reject(new Error("image failed to load")), { once: true });
            });
            openZoom({
                dataUrl,
                name: `${imgLabel}-${imgW}x${imgH}.png`,
                width: imgW,
                height: imgH,
                bytes: Math.round(dataUrl.length * 0.75),
            });
            if (!zImg.complete || zImg.naturalWidth !== imgW || zImg.naturalHeight !== imgH) {
                await loaded;
            }
            // Wait two animation frames for layout to settle.
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        }""",
        {"fontScale": font_scale_pct, "imgLabel": img_label, "imgW": img_w, "imgH": img_h},
    )

    metrics = page.evaluate(
        """() => {
            const modal = document.getElementById("zoom-modal");
            const frame = modal.querySelector(".zoom-frame");
            const bar = modal.querySelector(".zoom-bar");
            const body = modal.querySelector(".zoom-body");
            const img = document.getElementById("zoom-img");
            const r = (el) => {
                const b = el.getBoundingClientRect();
                return { top: b.top, bottom: b.bottom, left: b.left, right: b.right, width: b.width, height: b.height };
            };
            const imgCs = getComputedStyle(img);
            const borderX = parseFloat(imgCs.borderLeftWidth) + parseFloat(imgCs.borderRightWidth);
            const borderY = parseFloat(imgCs.borderTopWidth) + parseFloat(imgCs.borderBottomWidth);
            const bodyCs = getComputedStyle(body);
            const padTop = parseFloat(bodyCs.paddingTop);
            const padBottom = parseFloat(bodyCs.paddingBottom);
            const padLeft = parseFloat(bodyCs.paddingLeft);
            const padRight = parseFloat(bodyCs.paddingRight);
            return {
                open: modal.open,
                innerWidth: window.innerWidth,
                innerHeight: window.innerHeight,
                modal: r(modal),
                frame: r(frame),
                bar: r(bar),
                body: {
                    ...r(body),
                    clientWidth: body.clientWidth,
                    clientHeight: body.clientHeight,
                    scrollWidth: body.scrollWidth,
                    scrollHeight: body.scrollHeight,
                    scrollTop: body.scrollTop,
                    scrollLeft: body.scrollLeft,
                    padTop,
                    padBottom,
                    padLeft,
                    padRight,
                },
                img: {
                    ...r(img),
                    naturalWidth: img.naturalWidth,
                    naturalHeight: img.naturalHeight,
                    contentWidth: img.getBoundingClientRect().width - borderX,
                    contentHeight: img.getBoundingClientRect().height - borderY,
                },
            };
        }"""
    )

    if screenshot_path:
        page.screenshot(path=screenshot_path, full_page=False)

    page.evaluate(
        """() => new Promise((resolve) => {
            const modal = document.getElementById("zoom-modal");
            if (!modal || !modal.open) { resolve(); return; }
            modal.addEventListener("close", () => resolve(), { once: true });
            closeZoom();
        })"""
    )
    return metrics


def assert_zoom_metrics(
    width: int,
    height: int,
    font_scale_pct: int,
    img_label: str,
    img_w: int,
    img_h: int,
    m: dict,
):
    tag = f"{width}x{height}@{font_scale_pct}%/{img_label}({img_w}x{img_h})"
    assert m["open"], f"[{tag}] #zoom-modal is not open"

    frame = m["frame"]
    bar = m["bar"]
    body = m["body"]
    img = m["img"]

    # 1. Modal frame stays within viewport bounds.
    assert frame["top"] >= -0.5, f"[{tag}] .zoom-frame top={frame['top']:.1f} < 0"
    assert frame["bottom"] <= m["innerHeight"] + 0.5, (
        f"[{tag}] .zoom-frame bottom={frame['bottom']:.1f} > innerHeight={m['innerHeight']}"
    )
    assert frame["left"] >= -0.5, f"[{tag}] .zoom-frame left={frame['left']:.1f} < 0"
    assert frame["right"] <= m["innerWidth"] + 0.5, (
        f"[{tag}] .zoom-frame right={frame['right']:.1f} > innerWidth={m['innerWidth']}"
    )

    # 2. Header bar never collapses.
    min_bar_h = 44 if width <= 860 else 24
    assert bar["height"] >= min_bar_h, f"[{tag}] .zoom-bar collapsed: height={bar['height']:.1f} < {min_bar_h}"

    # 3. Zero top-clipping or left-clipping of #zoom-img inside .zoom-body.
    top_clip = body["top"] - img["top"]
    assert top_clip <= 0.5, (
        f"[{tag}] #zoom-img top-clipped by {top_clip:.1f}px "
        f"(img.top={img['top']:.1f} < body.top={body['top']:.1f})"
    )
    left_clip = body["left"] - img["left"]
    assert left_clip <= 0.5, (
        f"[{tag}] #zoom-img left-clipped by {left_clip:.1f}px "
        f"(img.left={img['left']:.1f} < body.left={body['left']:.1f})"
    )
    assert body["scrollTop"] == 0, f"[{tag}] .zoom-body scrollTop={body['scrollTop']} != 0"

    # 4. Image fits inside .zoom-body without triggering unintended scrollbars.
    assert body["scrollHeight"] <= body["clientHeight"] + 1, (
        f"[{tag}] unintended vertical scroll: scrollHeight={body['scrollHeight']} > clientHeight={body['clientHeight']}"
    )
    assert body["scrollWidth"] <= body["clientWidth"] + 1, (
        f"[{tag}] unintended horizontal scroll: scrollWidth={body['scrollWidth']} > clientWidth={body['clientWidth']}"
    )

    # 5. Image dimensions are positive and preserve natural aspect ratio.
    assert img["contentWidth"] > 0 and img["contentHeight"] > 0, (
        f"[{tag}] degenerate image box: {img['contentWidth']:.1f}x{img['contentHeight']:.1f}"
    )
    natural_ratio = img["naturalWidth"] / img["naturalHeight"]
    rendered_ratio = img["contentWidth"] / img["contentHeight"]
    rel_err = abs(rendered_ratio - natural_ratio) / natural_ratio
    assert rel_err <= 0.03, (
        f"[{tag}] aspect ratio distorted: rendered={rendered_ratio:.3f} vs natural={natural_ratio:.3f} "
        f"(box={img['contentWidth']:.1f}x{img['contentHeight']:.1f})"
    )

    # 6. Small image (120x80) renders at natural dimensions without upscaling.
    if img_label == "small":
        assert abs(img["contentWidth"] - img_w) <= 1.5 and abs(img["contentHeight"] - img_h) <= 1.5, (
            f"[{tag}] small image scaled unexpectedly: "
            f"content={img['contentWidth']:.1f}x{img['contentHeight']:.1f} vs natural={img_w}x{img_h}"
        )

    # 7. Desktop viewports remain centered horizontally and vertically.
    if width >= 1280 and height >= 800:
        frame_cx = (frame["left"] + frame["right"]) / 2
        frame_cy = (frame["top"] + frame["bottom"]) / 2
        assert abs(frame_cx - m["innerWidth"] / 2) <= 2, (
            f"[{tag}] desktop .zoom-frame not horizontally centered: cx={frame_cx:.1f} vs {m['innerWidth']/2:.1f}"
        )
        assert abs(frame_cy - m["innerHeight"] / 2) <= 2, (
            f"[{tag}] desktop .zoom-frame not vertically centered: cy={frame_cy:.1f} vs {m['innerHeight']/2:.1f}"
        )
        body_cx = (body["left"] + body["right"]) / 2
        body_cy = (body["top"] + body["bottom"]) / 2
        img_cx = (img["left"] + img["right"]) / 2
        img_cy = (img["top"] + img["bottom"]) / 2
        assert abs(img_cx - body_cx) <= 2, (
            f"[{tag}] desktop #zoom-img not horizontally centered in .zoom-body: {img_cx:.1f} vs {body_cx:.1f}"
        )
        assert abs(img_cy - body_cy) <= 2, (
            f"[{tag}] desktop #zoom-img not vertically centered in .zoom-body: {img_cy:.1f} vs {body_cy:.1f}"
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

    passed = 0
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            context = browser.new_context()
            page = context.new_page()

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

            page.goto(url, wait_until="load")

            screenshot_targets = {
                (320, 256, 100, "portrait"),
                (640, 360, 100, "landscape"),
                (1280, 400, 200, "portrait"),
                (1280, 800, 100, "landscape"),
                (1440, 900, 100, "small"),
            }

            for w, h, scale in VIEWPORTS:
                for img_label, img_w, img_h in IMAGES:
                    shot = None
                    if args.screenshot_dir and (w, h, scale, img_label) in screenshot_targets:
                        os.makedirs(args.screenshot_dir, exist_ok=True)
                        shot = os.path.join(args.screenshot_dir, f"zoom_{w}x{h}_{scale}pct_{img_label}.png")
                    m = measure_zoom_case(page, w, h, scale, img_label, img_w, img_h, screenshot_path=shot)
                    assert_zoom_metrics(w, h, scale, img_label, img_w, img_h, m)
                    passed += 1
                    print(
                        f"PASS {w}x{h}@{scale}%/{img_label}: "
                        f"img={m['img']['contentWidth']:.1f}x{m['img']['contentHeight']:.1f}, "
                        f"topGap={m['img']['top'] - m['body']['top']:.1f}px, "
                        f"scroll={m['body']['scrollHeight']}/{m['body']['clientHeight']}"
                    )

            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()

    print(f"All {passed} zoom modal viewport checks passed.")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
