"""Arena replay html -> GIF using the viewer's own canvas rendering (headless Edge via playwright).
usage: replay_gif.py REPLAY.html OUT.gif [fps=10] [width=860] [max_frames=100]"""
import sys, io, pathlib
from PIL import Image
from playwright.sync_api import sync_playwright

def make(html, out, fps=10, width=860, max_frames=100, max_mb=1.0):
    url = pathlib.Path(html).resolve().as_uri()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1400, "height": 1100}); pg.goto(url)
        pg.click("#pp")  # pause
        n = pg.evaluate("F.length"); step = max(1, n // max_frames); box = pg.locator("#c").bounding_box()
        clip = dict(x=box["x"], y=box["y"], width=box["width"], height=box["height"])
        pg.evaluate(f"ov.style.left='{box['x'] + 8}px';ov.style.top='{box['y'] + 8}px'")  # overlay onto the canvas
        frames = []
        for k in list(range(0, n, step)) + [n - 1]:
            pg.evaluate(f"i={k};draw()")
            frames.append(Image.open(io.BytesIO(pg.screenshot(clip=clip))).convert("RGB"))
        b.close()
    w = min(width, frames[0].width); h = round(frames[0].height * w / w0) if (w0 := frames[0].width) else 0
    while True:
        fr = [f.resize((w, h), Image.NEAREST).quantize(128, dither=Image.NONE) for f in frames]
        fr[0].save(out, save_all=True, append_images=fr[1:], duration=int(1000 / fps), loop=0, optimize=True)
        sz = pathlib.Path(out).stat().st_size
        if sz <= max_mb * 2**20 or w < 400: break
        w = int(w * .85); h = round(frames[0].height * w / w0)
    return len(fr), sz, (w, h)

if __name__ == "__main__":
    a = sys.argv; print(make(a[1], a[2], *(float(x) if i == 0 else int(x) for i, x in enumerate(a[3:6]))))
