"""Top-down viewer for GoapBench replay traces (build/replay/*.json).

  python tools/replay/replay.py <trace.json> [--speed 1] [--gif out.gif] [--fps 2]
  python tools/replay/replay.py --all          GIF for every trace in build/replay

Interactive keys: space = pause, left/right = seek 1 s, --speed = playback multiplier.
"""
import argparse
import glob
import json
import math
import os

import matplotlib
import numpy as np

HALF_ANGLE = 55.0  # lastnative config perception.json screenHalfAngle (GoapBench env.sees uses 60)
CONE_R = 10.0      # blocks drawn for the view cone
TRAIL = 200        # ticks of trail (10 s)
TPS = 20           # game ticks per second


class Viewer:
    def __init__(self, d, wall, dpi=100):
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        self.ticks = d["ticks"]
        self.n = len(self.ticks)
        sz, sx = wall.shape
        self.fig, self.ax = plt.subplots(figsize=(6.5, 6.5), dpi=dpi)
        self.ax.imshow(1 - wall, cmap=ListedColormap(["#8a8a8a", "#f4f4f4"]), extent=(0, sx, sz, 0),
                       vmin=0, vmax=1, interpolation="nearest")
        self.ax.set_xlim(0, sx)
        self.ax.set_ylim(sz, 0)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("z")
        self.trail_p, = self.ax.plot([], [], "-", color="tab:blue", alpha=.25, lw=1.5)
        self.trail_e, = self.ax.plot([], [], "-", color="black", alpha=.2, lw=1.5)
        self.player, = self.ax.plot([], [], "o", color="tab:blue", ms=9, mec="white")
        self.entity, = self.ax.plot([], [], "o", color="black", ms=9, mec="white")
        self.believed, = self.ax.plot([], [], "x", color="tab:green", ms=12, mew=3)
        self.cone = None
        self.title = self.ax.set_title("")
        self.fig.tight_layout()

    def draw(self, i):
        from matplotlib.patches import Wedge
        i = max(0, min(self.n - 1, int(i)))
        t = self.ticks[i]
        px, _, pz = t["player"]
        dx, dz = t["look"]
        ex, _, ez = t["entity"]
        lo = max(0, i - TRAIL)
        seg = self.ticks[lo:i + 1]
        self.trail_p.set_data([s["player"][0] for s in seg], [s["player"][2] for s in seg])
        self.trail_e.set_data([s["entity"][0] for s in seg], [s["entity"][2] for s in seg])
        self.player.set_data([px], [pz])
        self.entity.set_data([ex], [ez])
        self.entity.set_color("red" if t["onScreen"] else "black")
        if t["believed"]:
            self.believed.set_data([t["believed"][0]], [t["believed"][2]])
        else:
            self.believed.set_data([], [])
        if self.cone is not None:
            self.cone.remove()
        theta = math.degrees(math.atan2(dz, dx))
        self.cone = self.ax.add_patch(Wedge((px, pz), CONE_R, theta - HALF_ANGLE, theta + HALF_ANGLE,
                                            facecolor="gold", alpha=.3, edgecolor="goldenrod"))
        dist = math.hypot(px - ex, pz - ez)
        goal = t["goal"] or "-"
        action = t["action"] or "-"
        believed = "none" if not t["believed"] else f"({t['believed'][0]:.0f},{t['believed'][2]:.0f})"
        self.title.set_text(f"t={t['t']:.1f}s  goal={goal}  action={action}  dist={dist:.1f}  "
                            f"hits={t['hits']}  believed={believed}"
                            + ("  PLAYER DEAD" if t["dead"] else ""))
        self.fig.canvas.draw_idle()


def load(path):
    d = json.load(open(path))
    g = d["grid"]
    wall = np.array(g["wall"], dtype=float).reshape(g["sz"], g["sx"])
    return d, wall


def interactive(path, speed):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    d, wall = load(path)
    v = Viewer(d, wall)
    state = {"i": 0.0, "paused": False}

    def on_key(ev):
        if ev.key == " ":
            state["paused"] = not state["paused"]
        elif ev.key in ("left", "right"):
            state["i"] = max(0.0, min(v.n - 1, state["i"] + (-TPS if ev.key == "left" else TPS)))
            v.draw(state["i"])

    def step(_):
        if not state["paused"]:
            state["i"] = min(v.n - 1, state["i"] + speed)
            v.draw(state["i"])

    v.fig.canvas.mpl_connect("key_press_event", on_key)
    anim = FuncAnimation(v.fig, step, interval=1000 / TPS, cache_frame_data=False)
    v.draw(0)
    plt.show()
    return anim


def gif(path, out, fps):
    from PIL import Image
    d, wall = load(path)
    v = Viewer(d, wall, dpi=80)
    frames, i, step = [], 0.0, TPS / fps
    while True:
        k = min(v.n - 1, int(round(i)))
        v.draw(k)
        v.fig.canvas.draw()
        rgb = np.asarray(v.fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(rgb).quantize(colors=128))
        if k >= v.n - 1:
            break
        i += step
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    import matplotlib.pyplot as plt
    plt.close(v.fig)
    print(f"{out}: {len(frames)} frames, {os.path.getsize(out) / 2**20:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="?")
    ap.add_argument("--gif", metavar="OUT")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fps", type=float, default=2.0, help="GIF frames per game second")
    ap.add_argument("--speed", type=float, default=1.0, help="interactive playback multiplier")
    a = ap.parse_args()
    if a.all or a.gif:
        matplotlib.use("Agg")
    if a.all:
        for path in sorted(glob.glob(os.path.join("build", "replay", "*.json"))):
            gif(path, path[:-5] + ".gif", a.fps)
    elif a.gif:
        gif(a.trace, a.gif, a.fps)
    elif a.trace:
        interactive(a.trace, a.speed)
    else:
        ap.error("give a trace file, --gif OUT, or --all")


if __name__ == "__main__":
    main()
