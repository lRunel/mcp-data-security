"""Render demo/deck.html into MP4 (deterministic frame-by-frame), stills, and a GIF-ready teaser."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
SIZES = {"portrait": (1080, 1350), "landscape": (1920, 1080)}
ROOT_FONT = {"portrait": 18, "landscape": 20}
TOTAL = 89.0


def open_page(p, mode: str):
    w, h = SIZES[mode]
    try:
        browser = p.chromium.launch()
    except Exception:
        browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
    page.goto((ROOT / "deck.html").as_uri())
    data = json.loads((ROOT / "demo_data.json").read_text(encoding="utf-8"))
    page.evaluate("([d, m]) => build(d, m)", [data, mode])
    page.evaluate(f"document.documentElement.style.fontSize = '{ROOT_FONT[mode]}px'")
    page.evaluate("document.fonts.ready")
    return browser, page


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(SIZES), default="portrait")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stills", type=str, default=None, help="comma-separated timestamps")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=TOTAL)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    with sync_playwright() as p:
        browser, page = open_page(p, a.mode)
        if a.stills:
            out_dir = ROOT / "out" / "stills"
            out_dir.mkdir(parents=True, exist_ok=True)
            for t in a.stills.split(","):
                page.evaluate(f"render({float(t)})")
                page.screenshot(path=str(out_dir / f"{a.mode}_{float(t):05.1f}.png"))
            browser.close()
            return

        out = a.out or (ROOT / "out" / f"structguard_{a.mode}.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "image2pipe", "-framerate", str(a.fps), "-c:v", "mjpeg", "-i", "-",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            "-map", "0:v", "-map", "1:a", "-shortest",
            "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "64k", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n_frames = int(round((a.end - a.start) * a.fps))
        for i in range(n_frames):
            page.evaluate(f"render({a.start + i / a.fps})")
            proc.stdin.write(page.screenshot(type="jpeg", quality=94))
        proc.stdin.close()
        proc.wait()
        browser.close()
        print(f"wrote {out} ({n_frames} frames)")


if __name__ == "__main__":
    main()
