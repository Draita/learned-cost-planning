"""GIF of a recorded bot run: what the bot sees, its keys and head pitch, and a map that follows it.

  python tools/replay/walk.py <folder with trace.json + views.npz> out.gif [--start S] [--seconds 30]

trace.json: rows (x, y, z, yaw, pitch, keys, logs) per game tick, h (x, z, feet y, liquid), logs (x, y, z).
views.npz: idx (row number) and img (first-person frame) every second tick.
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

TPS, FPS = 20, 10
PX, SPAN = 12, 40  # pixels per block, blocks across the map
KEYS = ('forward', 'back', 'left', 'right', 'jump', 'sprint', 'sneak', 'attack')


def ground(d):
    """One image of the whole known map (north up): brighter is higher, blue water, red lava, brown tree trunks."""
    xs, zs = [c[0] for c in d['h']], [c[1] for c in d['h']]
    x0, z0 = min(xs) - SPAN, min(zs) - SPAN
    img = np.full((max(zs) - z0 + SPAN, max(xs) - x0 + SPAN, 3), 30, np.uint8)
    for x, z, y, liquid in d['h']:
        g = int(np.clip(130 + (y - 66) * 14, 60, 235))
        img[z - z0, x - x0] = {'w': (60, 100, 200), 'l': (220, 80, 30)}.get(liquid, (g * 2 // 3, g, g // 2))
    for x, _, z in d['logs']:
        img[z - z0, x - x0] = (120, 75, 35)
    big = Image.fromarray(img)
    return big.resize((big.width * PX, big.height * PX), Image.NEAREST), x0, z0


def frame(d, base, x0, z0, i, view, first):
    x, y, z, yaw, pitch, keys, logs = d['rows'][i]
    size = SPAN * PX
    out = Image.new('RGB', (480 + size, size), (20, 20, 20))
    draw = ImageDraw.Draw(out)

    def at(wx, wz):
        return (wx - x0) * PX, (wz - z0) * PX

    cx, cz = at(x, z)
    left, top = int(cx) - size // 2, int(cz) - size // 2
    tile = base.crop((left, top, left + size, top + size))
    over = ImageDraw.Draw(tile, 'RGBA')
    c = (cx - left, cz - top)
    heading = math.degrees(math.atan2(math.cos(math.radians(yaw)), -math.sin(math.radians(yaw))))
    r = 9 * PX
    over.pieslice([c[0] - r, c[1] - r, c[0] + r, c[1] + r], heading - 35, heading + 35, fill=(255, 220, 60, 60))
    trail = [(at(p[0], p[2])[0] - left, at(p[0], p[2])[1] - top) for p in d['rows'][first:i + 1]]
    if len(trail) > 1:
        over.line(trail, fill=(255, 255, 255, 210), width=2)
    a = math.radians(heading)
    over.polygon([(c[0] + math.cos(a + t) * n, c[1] + math.sin(a + t) * n)
                  for t, n in ((0, 15), (2.5, 10), (-2.5, 10))], fill=(220, 30, 30), outline=(255, 255, 255))
    out.paste(tile, (480, 0))
    draw.text((488, 6), 'map, north up (follows the bot)', fill=(255, 255, 255))

    if view is not None:
        out.paste(Image.fromarray(view).resize((480, 360), Image.NEAREST), (0, 0))
    draw.text((10, 368), f't={(i - first) / TPS:5.1f}s  wood={logs}  pos=({x:.1f}, {y:.1f}, {z:.1f})', fill=(255, 255, 255))
    draw.text((10, 384), f'turn (yaw)={(yaw + 180) % 360 - 180:6.0f}   head (pitch)={pitch:4.0f}  (+ is down)',
              fill=(255, 255, 255))
    held = keys.split()
    for k, name in enumerate(KEYS):
        bx, by = 10 + (k % 4) * 100, 408 + (k // 4) * 32
        on = name in held
        draw.rectangle([bx, by, bx + 92, by + 26], fill=(240, 190, 40) if on else (55, 55, 55))
        draw.text((bx + 8, by + 8), name, fill=(0, 0, 0) if on else (170, 170, 170))
    draw.rectangle([452, 372, 464, 470], outline=(150, 150, 150))
    ky = 421 + max(-90, min(90, pitch)) / 90 * 47
    draw.rectangle([448, ky - 3, 468, ky + 3], fill=(220, 30, 30))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('out')
    ap.add_argument('--start', type=float, default=None, help='seconds; default: after the last teleport')
    ap.add_argument('--seconds', type=float, default=30)
    a = ap.parse_args()
    d = json.load(open(os.path.join(a.folder, 'trace.json')))
    v = np.load(os.path.join(a.folder, 'views.npz'))
    idx, img = v['idx'], v['img']
    rows = d['rows']
    if a.start is None:
        jumps = [i for i in range(1, len(rows)) if math.dist(rows[i][:3], rows[i - 1][:3]) > 8]
        first = (jumps[-1] if jumps else 0) + 2 * TPS
    else:
        first = int(a.start * TPS)
    base, x0, z0 = ground(d)
    frames = []
    for i, view in zip(idx, img):
        if first <= i < first + a.seconds * TPS:
            frames.append(frame(d, base, x0, z0, int(i), view, first).quantize(colors=160, dither=Image.NONE))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, optimize=True)
    frames[len(frames) // 2].convert('RGB').save(a.out[:-4] + '-mid.png')
    print(f'{a.out}: {len(frames)} frames, {os.path.getsize(a.out) / 2 ** 20:.1f} MB')


if __name__ == '__main__':
    main()
