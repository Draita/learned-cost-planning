"""JAX round replay exporter: runs single greedy worlds (same env/policy path as gap_diag.build_step) and writes Java-Arena-style HTML replays
(template + schema copied from arena/.../Replay.java). Usage: JAX_PLATFORMS=cpu python scripts/jax_replay.py --weights W.json --pparams runs/player_d2.npz
--flags spawn_fix,... --seed 900000 --rounds 3 --hz 10 --out DIR   (frames every 2 game ticks, linearly interpolated between env steps of 10 ticks)."""
import argparse, json, os, re, sys, zlib, struct
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import jax, jax.numpy as jnp
from jax_arena import env, worldgen, consts as C
from jax_arena.state import Cfg
import gap_diag
from jax_arena import obs, player

STATES = ["idle", "hunt", "flank", "ambush", "attack", "flee", "dead"]
K = C.K
def kind_state(k, wind, alive):
    if not alive: return 6
    if wind > 0 or k in (K["attack"], K["throw"]): return 4
    if k < 0: return 0
    if k == K["feint"]: return 2
    if k in (K["ambush"], K["watch"], K["freeze"], K["wait"], K["shadow"], K["follow"]): return 3
    return 1   # move/*, chase, signal*, break, climb: hunting

def heightmap(base):   # base u8[W,D,H] -> viewer map ints, index i*D+k: (y-Y0)*5 + type(0 stone,1 log,2 leaves,3 water,4 other)
    nz = base != C.AIR; Hh = base.shape[2]; top = Hh - 1 - np.argmax(nz[:, :, ::-1], axis=2); has = nz.any(2)
    t = np.take_along_axis(base, top[:, :, None], 2)[:, :, 0]
    ty = np.select([t == C.STONE, t == C.LOG, t == C.LEAVES, t == C.WATER], [0, 1, 2, 3], 4)
    return np.where(has, top * 5 + ty, 0).astype(int)

def png(path, rgb):   # minimal RGB PNG writer
    h, w, _ = rgb.shape; raw = b"".join(b"\0" + rgb[y].tobytes() for y in range(h))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b""))

def terrain_png(path, m):   # same colours as the viewer; image x = world x, y = world z
    hh, t = m // 5, m % 5; k = np.clip((hh - hh.min()) / 10, 0, 1)[..., None]
    img = np.where((t == 3)[..., None], [40, 90, 200], np.where((t == 2)[..., None], np.array([30, 110, 40]) + k * [40, 60, 0], np.where((t == 1)[..., None], [110, 75, 40], np.array([70, 70, 75]) + k * 130)))
    png(path, np.transpose(img, (1, 0, 2)).clip(0, 255).astype(np.uint8))

def yawdeg(y): return float(np.degrees(np.arctan2(np.cos(y), -np.sin(y))))   # look = (-sin yaw, 0, cos yaw)

def snap(s):   # pre-step state -> numpy snapshot (the step donates its input)
    e, p = s.echoes, s.players
    return dict(tick=int(s.clock - s.round_start), pp=np.array(p.pos[0]), py=float(p.yaw[0]), php=float(p.hp[0]), loot=int(p.loot_t[0]),
                ep=np.array(e.pos), ey=np.array(e.yaw), ehp=np.array(e.hp), al=np.array(e.alive), ak=np.array(e.act_kind), wu=np.array(e.windup))

def frame(f, ehp=None):
    es = [[i, round(float(f["ep"][i, 0]), 1), round(float(f["ep"][i, 1]), 1), round(float(f["ep"][i, 2]), 1), round(yawdeg(f["ey"][i]), 1), round(max(0., float(f["ehp"][i])) if f["al"][i] else 0., 1),
           kind_state(int(f["ak"][i]), float(f["wu"][i]), bool(f["al"][i])), int(f["wu"][i])] for i in range(C.E)]
    return [f["tick"], round(float(f["pp"][0]), 1), round(float(f["pp"][1]), 1), round(float(f["pp"][2]), 1), round(yawdeg(f["py"]), 1), round(max(0., f["php"]), 1), es]

def interp(a, b, n):   # n-1 frames between snapshots a and b (position/hp lerp, discrete fields from a until the end)
    out = []
    for j in range(1, n):
        u = j / n; g = dict(a); g["tick"] = a["tick"] + int(round(u * (b["tick"] - a["tick"])))
        for k_ in ("pp", "ep"): g[k_] = a[k_] + u * (b[k_] - a[k_])
        for k_ in ("py", "php", "ehp"): g[k_] = a[k_] + u * (b[k_] - a[k_])
        g["al"] = a["al"] & b["al"] if u < 1 else b["al"]
        out.append(g)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--flags", default="spawn_fix")
    ap.add_argument("--seed", type=int, default=900000); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--hz", type=int, default=10)
    ap.add_argument("--gear", default="iron"); ap.add_argument("--spawn-fix", action="store_true"); ap.add_argument("--kernels", default="jax"); ap.add_argument("--out", required=True)
    ap.add_argument("--template", default=os.path.join(HERE, "..", "..", "build", "arena-replays", "20261202-223956-eval", "round-0.html"))
    a = ap.parse_args()
    fl = {f: True for f in a.flags.split(",") if f}
    if a.spawn_fix: fl["spawn_fix"] = True
    cfg = Cfg.load(terrain="biomes", kernels=a.kernels, hz=a.hz, player_damage=6., dmg_taken=.48, **fl)
    params = obs.load_net_json(a.weights); pp = player.load_params(a.pparams) if a.pparams else None
    step = gap_diag.build_step(cfg, params, True, pp)
    reset = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)
    tpl = open(a.template, encoding="utf-8").read(); i0 = tpl.index("const D=") + 8; i1 = tpl.index(",F=D.frames"); template = tpl[:i0] + "%JSON%" + tpl[i1:]
    os.makedirs(a.out, exist_ok=True); index = []
    for r in range(a.rounds):
        seed = a.seed + r; key = jax.random.PRNGKey(seed)
        bank = worldgen.take(worldgen.make_bank(seed, 1, cfg), np.arange(1))
        st = reset(jax.random.split(key, 1), cfg, bank)
        m = heightmap(np.array(bank.base[0])); snaps = []; deaths = 0; outcome = "timeout"; lootat = -1
        for i in range(cfg.round_ticks // cfg.decide_every + 5):
            sn = snap(jax.tree_util.tree_map(lambda x: x[0], st)); snaps.append(sn)
            if lootat < 0 and sn["loot"] >= cfg.loot_ticks: lootat = sn["tick"]
            key, k = jax.random.split(key)
            st, rw, info = step(st, jax.random.split(k, 1), jnp.int32(i)); inf = jax.tree_util.tree_map(lambda x: np.asarray(x)[0], info)
            deaths += int(inf["echo_death"].sum())
            if inf["done"]:
                fin = dict(snaps[-1]); fin["tick"] = int(inf["round_len"]); fin["php"] = float(inf["p_hp"]); fin["al"] = np.array(inf["alive"]); fin["ehp"] = np.where(fin["al"], fin["ehp"], 0.)
                snaps.append(fin); outcome = "kill" if inf["kill"] or fin["php"] <= 0 else "escape" if inf["escaped"] else "timeout"
                if outcome == "timeout" and not fin["al"].any(): outcome = "echoes_dead"
                break
        n = cfg.decide_every // 2; fr = []
        for x, y in zip(snaps, snaps[1:]): fr.append(frame(x)); fr += [frame(g) for g in interp(x, y, n)]
        fr.append(frame(snaps[-1])); ticks = fr[-1][0]
        D = dict(round=r, outcome=outcome, gear=a.gear, ticks=ticks, w=cfg.W, x0=cfg.x0, z0=cfg.z0, d=cfg.D, map=m.flatten().tolist(), states=STATES, frames=fr, ev=[],
                 pmax=cfg.player_health, emax=cfg.e_health, source="jax", seed=seed, lootAt=lootat)
        open(os.path.join(a.out, f"round-{r}.html"), "w", encoding="utf-8").write(template.replace("%JSON%", json.dumps(D, separators=(",", ":"))))
        terrain_png(os.path.join(a.out, f"round-{r}-terrain.png"), m)
        print(f"round {r} seed {seed}: outcome={outcome} ticks={ticks} echo_deaths={deaths} frames={len(fr)} loot_at={lootat}", flush=True)
        index.append((r, outcome, ticks, deaths))
    b = "<!doctype html><meta charset=utf-8><title>jax replays</title><body style='background:#111;color:#ddd;font:14px monospace'><h3>JAX arena replays</h3><table cellpadding=6><tr><th>round<th>outcome<th>ticks<th>echo deaths"
    for r, o, t, d in index: b += f"<tr><td><a style=color:#8cf href='round-{r}.html'>{r}</a><td>{o}<td>{t}<td>{d}"
    open(os.path.join(a.out, "index.html"), "w").write(b)

if __name__ == "__main__": main()
