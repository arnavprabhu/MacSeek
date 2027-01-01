#!/usr/bin/env python3
"""Playwright reflow verification for .chat grid track and storage bars in web/index.html.

Verifies zero horizontal overflow (documentElement.scrollWidth <= window.innerWidth),
clean width containment of .chat, #storage-bar, #storage-warn, #log, and .dock,
and in-viewport bounds for #export-json, #warn-trim, #warn-export, #warn-dismiss,
#attach, and #send across 320x568, 360x800, and 1280x800 at 100% and 200% root
text scaling.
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

STORAGE_BAR_TEXT = "STORAGE · IN-MEMORY ONLY · 1.2 MB"
STORAGE_WARN_TEXT = "STORAGE WARNING · INDEXEDDB UNAVAILABLE · IN-MEMORY ONLY (1.2 MB)"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class _ReusableThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


def start_static_server(directory: pathlib.Path):
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = _ReusableThreadingTCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def set_storage_mode(page, mode: str, font_scale_pct: int):
    page.evaluate(
        """({ mode, fontScale, barText, warnText }) => {
            document.documentElement.style.fontSize = fontScale + "%";
            const bar = document.getElementById("storage-bar");
            const warn = document.getElementById("storage-warn");
            const barMsg = document.getElementById("storage-text");
            const warnMsg = document.getElementById("storage-warn-text");
            if (barMsg) barMsg.textContent = barText;
            if (warnMsg) warnMsg.textContent = warnText;
            if (mode === "hidden") {
                bar.hidden = true;
                warn.hidden = true;
            } else if (mode === "bar") {
                bar.hidden = false;
                warn.hidden = true;
            } else if (mode === "warn") {
                bar.hidden = true;
                warn.hidden = false;
            }
        }""",
        {
            "mode": mode,
            "fontScale": font_scale_pct,
            "barText": STORAGE_BAR_TEXT,
            "warnText": STORAGE_WARN_TEXT,
        },
    )
    page.wait_for_timeout(50)


def collect_metrics(page):
    return page.evaluate(
        """() => {
            const rect = (el) => {
                if (!el) return null;
                const b = el.getBoundingClientRect();
                return {
                    top: b.top,
                    bottom: b.bottom,
                    left: b.left,
                    right: b.right,
                    width: b.width,
                    height: b.height,
                    clientWidth: el.clientWidth,
                    scrollWidth: el.scrollWidth,
                };
            };
            const chat = document.getElementById("chat");
            const sbarWrap = document.querySelector(".sbar-wrap");
            const storageBar = document.getElementById("storage-bar");
            const storageWarn = document.getElementById("storage-warn");
            const storageText = document.getElementById("storage-text");
            const storageWarnText = document.getElementById("storage-warn-text");
            const log = document.getElementById("log");
            const dock = document.querySelector(".dock");
            return {
                innerWidth: window.innerWidth,
                docScrollWidth: document.documentElement.scrollWidth,
                chat: rect(chat),
                sbarWrap: rect(sbarWrap),
                storageBar: rect(storageBar),
                storageWarn: rect(storageWarn),
                storageText: rect(storageText),
                storageWarnText: rect(storageWarnText),
                log: rect(log),
                dock: rect(dock),
                buttons: {
                    "export-json": rect(document.getElementById("export-json")),
                    "warn-trim": rect(document.getElementById("warn-trim")),
                    "warn-export": rect(document.getElementById("warn-export")),
                    "warn-dismiss": rect(document.getElementById("warn-dismiss")),
                    "attach": rect(document.getElementById("attach")),
                    "send": rect(document.getElementById("send")),
                },
            };
        }"""
    )


def assert_in_viewport(tag: str, name: str, box: dict, inner_width: int, max_right: float):
    assert box is not None, f"[{tag}] missing element #{name}"
    assert box["width"] > 0 and box["height"] > 0, (
        f"[{tag}] #{name} is not visible: width={box['width']:.1f}, height={box['height']:.1f}"
    )
    assert box["left"] >= -0.5, f"[{tag}] #{name} clips left edge: left={box['left']:.1f}"
    assert box["right"] <= inner_width + 0.5, (
        f"[{tag}] #{name} overflows viewport right: right={box['right']:.1f} > innerWidth={inner_width}"
    )
    assert box["right"] <= max_right + 1.0, (
        f"[{tag}] #{name} overflows .chat right: right={box['right']:.1f} > chat.right={max_right:.1f}"
    )


def assert_metrics(width: int, height: int, font_scale_pct: int, mode: str, m: dict):
    tag = f"{width}x{height}@{font_scale_pct}%[{mode}]"
    inner_w = m["innerWidth"]
    chat = m["chat"]
    assert m["docScrollWidth"] <= inner_w, (
        f"[{tag}] horizontal overflow: scrollWidth={m['docScrollWidth']} > innerWidth={inner_w}"
    )
    assert chat["right"] <= inner_w + 0.5, (
        f"[{tag}] .chat overflows viewport: right={chat['right']:.1f} > innerWidth={inner_w}"
    )
    for pane_name in ("log", "dock"):
        pane = m[pane_name]
        assert pane["right"] <= chat["right"] + 1.0, (
            f"[{tag}] {pane_name} overflows .chat: right={pane['right']:.1f} > chat.right={chat['right']:.1f}"
        )

    assert_in_viewport(tag, "attach", m["buttons"]["attach"], inner_w, chat["right"])
    assert_in_viewport(tag, "send", m["buttons"]["send"], inner_w, chat["right"])

    if mode == "hidden":
        assert m["sbarWrap"]["height"] == 0, (
            f"[{tag}] .sbar-wrap should have 0 height when hidden, got {m['sbarWrap']['height']:.1f}px"
        )
    elif mode == "bar":
        sbar = m["storageBar"]
        assert sbar["right"] <= chat["right"] + 1.0, (
            f"[{tag}] #storage-bar overflows .chat: right={sbar['right']:.1f} > chat.right={chat['right']:.1f}"
        )
        st = m["storageText"]
        assert st["right"] <= sbar["right"] + 1.0, (
            f"[{tag}] #storage-text overflows #storage-bar: right={st['right']:.1f} > sbar.right={sbar['right']:.1f}"
        )
        assert_in_viewport(tag, "export-json", m["buttons"]["export-json"], inner_w, chat["right"])
    elif mode == "warn":
        swarn = m["storageWarn"]
        assert swarn["right"] <= chat["right"] + 1.0, (
            f"[{tag}] #storage-warn overflows .chat: right={swarn['right']:.1f} > chat.right={chat['right']:.1f}"
        )
        swt = m["storageWarnText"]
        assert swt["right"] <= swarn["right"] + 1.0, (
            f"[{tag}] #storage-warn-text overflows #storage-warn: right={swt['right']:.1f} > swarn.right={swarn['right']:.1f}"
        )
        for btn in ("warn-trim", "warn-export", "warn-dismiss"):
            assert_in_viewport(tag, btn, m["buttons"][btn], inner_w, chat["right"])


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

    viewports = [
        (320, 568),
        (360, 800),
        (1280, 800),
    ]
    scales = [100, 200]
    modes = ["hidden", "bar", "warn"]

    total_checks = 0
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

            page.goto(url, wait_until="domcontentloaded")

            for w, h in viewports:
                page.set_viewport_size({"width": w, "height": h})
                for scale in scales:
                    for mode in modes:
                        set_storage_mode(page, mode, scale)
                        m = collect_metrics(page)
                        if args.screenshot_dir and mode in {"bar", "warn"} and (
                            (w == 360 and scale == 200)
                            or (w == 320 and scale == 200)
                            or (w == 1280 and scale == 200)
                        ):
                            os.makedirs(args.screenshot_dir, exist_ok=True)
                            shot = os.path.join(args.screenshot_dir, f"storage_{mode}_{w}x{h}_{scale}pct.png")
                            page.screenshot(path=shot, full_page=False)
                        assert_metrics(w, h, scale, mode, m)
                        total_checks += 1
                        print(
                            f"PASS {w}x{h}@{scale}%[{mode}]: "
                            f"scroll={m['docScrollWidth']}/{m['innerWidth']}, "
                            f"chatW={m['chat']['width']:.1f}px"
                        )

            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()

    print(f"All {total_checks} storage bar reflow checks passed.")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
