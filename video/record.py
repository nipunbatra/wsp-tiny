#!/usr/bin/env python3
"""Drive the article in headless Chromium, beat by beat, and capture frames with the Chrome DevTools screencast.
Writes video/frames/*.jpg, video/frames.json (timestamps) and video/beats_timing.json. Then run assemble.py."""
import asyncio
import base64
import json
import subprocess
import time
from pathlib import Path

from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
URL = "http://localhost:8791/?video=1"
EXE = "/Users/nipun/Library/Caches/ms-playwright/chromium-1228/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
PAUSE = 0.9  # seconds of quiet after each beat
beats = json.loads((HERE / "beats.json").read_text())
dur = {b["id"]: float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(HERE / "audio" / f"{b['id']}.wav")]).strip()) for b in beats}

SCROLL_JS = """([sel, off, ms]) => new Promise((res) => {
  const el = document.querySelector(sel); const y0 = scrollY;
  el.scrollIntoView({block: 'start'}); scrollBy(0, -off); const y1 = scrollY; scrollTo(0, y0);
  const t0 = performance.now(); const ease = (t) => (t < .5 ? 4*t*t*t : 1 - Math.pow(-2*t + 2, 3) / 2);
  const step = (now) => { const t = Math.min(1, (now - t0) / ms); scrollTo(0, y0 + (y1 - y0) * ease(t)); t < 1 ? requestAnimationFrame(step) : res(); };
  requestAnimationFrame(step); })"""


async def main():
    fdir = HERE / "frames"
    fdir.mkdir(exist_ok=True)
    for f in fdir.glob("*.jpg"):
        f.unlink()
    frames, timing = [], []
    async with async_playwright() as p:
        br = await p.chromium.launch(executable_path=EXE)
        ctx = await br.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page = await ctx.new_page()
        await page.goto(URL, wait_until="networkidle")
        await page.add_style_tag(content="html{scroll-behavior:auto!important;zoom:1.25} #toc{display:flex!important} ::-webkit-scrollbar{display:none}")
        await page.wait_for_timeout(2500)
        cdp = await ctx.new_cdp_session(page)

        async def on_frame(ev):
            n = len(frames)
            (fdir / f"{n:05d}.jpg").write_bytes(base64.b64decode(ev["data"]))
            frames.append(ev["metadata"]["timestamp"])
            try:
                await cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
            except Exception:
                pass
        cdp.on("Page.screencastFrame", lambda ev: asyncio.ensure_future(on_frame(ev)))
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": 1920, "maxHeight": 1080, "everyNthFrame": 1})
        # keep frames flowing even when the page is still (screencast only sends on change)
        await page.evaluate("""() => { const d = document.createElement('div'); d.style.cssText='position:fixed;right:0;bottom:0;width:1px;height:1px;z-index:99';
          document.body.appendChild(d); let k = 0; setInterval(() => { d.style.background = (k++ % 2) ? 'rgba(248,245,239,.99)' : 'rgba(248,245,239,.98)'; }, 33); }""")
        await asyncio.sleep(1.0)
        t0 = time.time()

        async def scroll(sel, off=40, ms=1100):
            await page.evaluate(SCROLL_JS, [sel, off, ms])

        async def at(frac, b, fn):
            await asyncio.sleep(max(0, frac * dur[b]))
            await fn()

        async def run(b, actions):
            start = time.time()
            timing.append({"id": b, "start": start - t0, "audio": dur[b]})
            await asyncio.gather(*[at(f, b, fn) for f, fn in actions])
            left = dur[b] + PAUSE - (time.time() - start)
            if left > 0:
                await asyncio.sleep(left)

        js = page.evaluate
        await run("hero", [(0.0, lambda: js("() => window.heroRestart()"))])
        await run("intro", [(0.0, lambda: scroll(".tldr", 120))])
        await run("draw", [(0.0, lambda: scroll("#dd-pad", 200)), (0.22, lambda: page.click("#dd-load")),
                           (0.5, lambda: js("() => { const s = document.getElementById('dd-model'); s.value = '0'; s.dispatchEvent(new Event('change')); }")),
                           (0.82, lambda: js("() => { const b = document.getElementById('dd-shift'); b.style.boxShadow = '0 0 0 4px #d99a1e'; b.style.borderColor = '#d99a1e'; }"))])
        await run("gd", [(0.0, lambda: scroll("#gd-chart", 260)), (0.12, lambda: page.click("#gd-play"))])
        await run("nondiff", [(0.0, lambda: scroll("#nd-chart", 300)),
                              (0.25, lambda: js("""() => new Promise((res) => { const s = document.getElementById('nd-delta'); const t0 = performance.now();
                                 const f = (now) => { const t = Math.min(1, (now - t0) / 7000); const v = t < .5 ? 16 * t : 8 - 28 * (t - .5);
                                 s.value = v.toFixed(2); s.dispatchEvent(new Event('input')); t < 1 ? requestAnimationFrame(f) : res(); }; requestAnimationFrame(f); })"""))])
        await run("rules", [(0.0, lambda: scroll("#rules-svg", 140)),
                            (0.72, lambda: js("() => { const d = [...document.querySelectorAll('#ch4 details')].pop(); d.open = true; }")),
                            (0.74, lambda: scroll("#ch4 details:last-of-type", 420, 900))])
        await run("replay", [(0.0, lambda: scroll("#ag-strip", 140)),
                             (0.05, lambda: js("""() => { const s = document.getElementById('ag-setting'); s.value = 'pre-3'; s.dispatchEvent(new Event('change'));
                                let n = 0; const t = setInterval(() => { document.getElementById('ag-next').click(); if (++n >= 9) clearInterval(t); }, 1150); }"""))])
        await run("results", [(0.0, lambda: scroll("#res-chart", 120)), (0.55, lambda: scroll("#win-cards", 520, 900))])
        await run("first", [(0.0, lambda: scroll("#f1-chart", 160))])
        await run("shift", [(0.0, lambda: scroll("#f4-chart", 160)), (0.62, lambda: scroll("#f5", 160))])
        await run("close", [(0.0, lambda: scroll("#ch8 .tldr", 300)),
                            (0.55, lambda: js("""() => { const o = document.createElement('div'); o.style.cssText = `position:fixed;inset:0;z-index:100;display:flex;flex-direction:column;
                               align-items:center;justify-content:center;background:rgba(248,245,239,0);transition:background 1.2s;font-family:'Playfair Display',serif;color:#1c1a17;text-align:center`;
                               o.innerHTML = `<div style="opacity:0;transition:opacity 1.2s .3s"><div style="font-size:76px;font-weight:700;line-height:1.1">Programming weights<br><em style="color:#c44536">by reading them</em></div>
                               <div style="font-family:'JetBrains Mono',monospace;font-size:34px;margin-top:40px;color:#14a38b">nipunbatra.github.io/wsp-tiny</div>
                               <div style="font-family:'Work Sans',sans-serif;font-size:24px;margin-top:22px;color:#8d867c">Sustainability Lab · IIT Gandhinagar</div></div>`;
                               document.body.appendChild(o); requestAnimationFrame(() => { o.style.background = 'rgba(248,245,239,1)'; o.firstChild.style.opacity = 1; }); }"""))])
        await asyncio.sleep(2.0)
        end = time.time() - t0
        await cdp.send("Page.stopScreencast")
        await br.close()
    first_ts = frames[0]
    (HERE / "frames.json").write_text(json.dumps({"t0_epoch": t0, "frame_ts": frames, "end": end}))
    (HERE / "beats_timing.json").write_text(json.dumps(timing, indent=1))
    print(f"{len(frames)} frames over {frames[-1] - first_ts:.1f}s; script {end:.1f}s; first frame at {first_ts - t0:+.2f}s rel. t0")


asyncio.run(main())
