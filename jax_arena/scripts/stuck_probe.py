"""Probe saved late states (flow_inf_diag.py --save): why do walking Echoes not move? Per kind: n, moved<.1 share, reasons for the stuck ones."""
import sys, os, pickle, collections
_LOCK = None
if "--gpu-owner" in sys.argv:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from jax_arena import gpu_lock as _gl
    _o = sys.argv[sys.argv.index("--gpu-owner") + 1]; _LOCK = _gl.Lock(_o, _o, pidcheck=True); _LOCK.acquire(wait=True); _LOCK.start_heartbeat()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, jax, jax.numpy as jnp
from jax_arena import env, echo_exec as X, consts as C, world as W, flow as FL
from jax_arena.state import Cfg
fn = [a for a in sys.argv[1:] if a.endswith(".pkl")][0]
d = pickle.load(open(fn, "rb")); cfg = Cfg(**d["cfg"])
if "--walk-route" in sys.argv: cfg = cfg._replace(walk_route=True)
K = C.KINDS + C.XKINDS
def probe(s, e):
    r = X._plan(s, cfg, e); w = s.world; pos = r["pos"]; tgt = r["tgt"]
    sdir, ncell, need = X._late("flow").steer(s.flow, w, cfg, pos)
    sflat = jnp.hypot(sdir[0], sdir[2]); goal = jnp.where(jnp.isin(r["kind"], X._ST), s.players.pos[0], tgt)
    dv = (goal - pos) * jnp.array([1., 0, 1.]); dv = dv / jnp.maximum(jnp.hypot(dv[0], dv[2]), 1e-6)
    ahead = pos + dv * .6
    sol = [X._solid(w, cfg, ahead, dy) for dy in (-1, 0, 1, 2)]
    return dict(kind=r["kind"], active=r["active"], moved=jnp.hypot(*(r["npos"] - pos)[::2]), df=X._flat(pos, goal), sflat=sflat, need=need, windup=r["windup"], rec=r["recover"], ground=X._ground(w, cfg, pos),
                s0=sol[1], s1=sol[2], s2=sol[3], below=sol[0], vy=r["vy"], y=pos[1])
pr = jax.jit(jax.vmap(lambda s: jax.vmap(lambda e: probe(s, e))(jnp.arange(C.E)), (env.SA,)))
agg = collections.defaultdict(collections.Counter)
for st in d["states"]:
    st = jax.tree_util.tree_map(jnp.asarray, st); o = jax.tree_util.tree_map(np.asarray, pr(st))
    for b in range(o["kind"].shape[0]):
        for e in range(C.E):
            if not o["active"][b, e]: continue
            k = K[o["kind"][b, e]]; c = agg[k]; c["n"] += 1
            if o["moved"][b, e] < .1 and o["df"][b, e] > 3:
                c["stuck"] += 1
                c["halt_need"] += int(o["need"][b, e] > 0); c["windup"] += int(o["windup"][b, e] > 0 or o["rec"][b, e] > 0); c["noflow"] += int(o["sflat"][b, e] < 1e-6)
                c["air"] += int(not o["ground"][b, e]); c["wall_feet"] += int(o["s0"][b, e]); c["wall_head"] += int(o["s1"][b, e]); c["wall_2"] += int(o["s2"][b, e]); c["nofloor"] += int(not o["below"][b, e])
                c["plain"] += int(not (o["need"][b, e] > 0 or o["windup"][b, e] > 0 or o["rec"][b, e] > 0 or o["s0"][b, e] or o["s1"][b, e]))
for k, c in agg.items(): print(k, dict(c))
# detail: flow-steered stuck cases
def det(s, e):
    r = X._plan(s, cfg, e); w = s.world; pos = r["pos"]
    sdir, ncell, need = X._late("flow").steer(s.flow, w, cfg, pos)
    c = X._cell(pos.at[1].add(1e-3)); i, k = c[0] - cfg.x0, c[2] - cfg.z0
    g = lambda dx, dz: FL.unpack_dist(s.flow.dist[i + dx, k + dz]); f = lambda dx, dz: FL.unpack_floor(s.flow.floor[i + dx, k + dz])
    S = lambda dx, dz, dy: W.solid(w, cfg, c[0] + dx, c[1] + dy, c[2] + dz)
    return dict(kind=r["kind"], active=r["active"], moved=jnp.hypot(*(r["npos"] - pos)[::2]), df=X._flat(pos, s.players.pos[0]), pos=pos, sdir=sdir, ncell=ncell, c=c, need=need, my=g(0, 0), fl=f(0, 0),
                dist9=jnp.stack([g(dx, dz) for dz in (-1, 0, 1) for dx in (-1, 0, 1)]), fl9=jnp.stack([f(dx, dz) for dz in (-1, 0, 1) for dx in (-1, 0, 1)]),
                s0=jnp.stack([S(dx, dz, 0) for dz in (-1, 0, 1) for dx in (-1, 0, 1)]), s1=jnp.stack([S(dx, dz, 1) for dz in (-1, 0, 1) for dx in (-1, 0, 1)]), sm1=jnp.stack([S(dx, dz, -1) for dz in (-1, 0, 1) for dx in (-1, 0, 1)]))
dj = jax.jit(jax.vmap(lambda s: jax.vmap(lambda e: det(s, e))(jnp.arange(C.E)), (env.SA,)))
n = 0
for st in d["states"]:
    st = jax.tree_util.tree_map(jnp.asarray, st); o = jax.tree_util.tree_map(np.asarray, dj(st))
    for b in range(o["kind"].shape[0]):
        for e in range(C.E):
            if o["active"][b, e] and K[o["kind"][b, e]] == "chase" and o["moved"][b, e] < .04 and o["df"][b, e] > 3 and n < 8:
                n += 1; q = {k: v[b, e] for k, v in o.items()}
                print("CASE", n, "pos", q["pos"].round(2), "cell", q["c"], "df", q["df"].round(1), "sdir", q["sdir"].round(2), "ncell", q["ncell"], "need", q["need"], "myd", q["my"].round(1), "myfl", q["fl"])
                print(" dist9", q["dist9"].round(1).reshape(3, 3).tolist(), "fl9", q["fl9"].reshape(3, 3).tolist()); print(" s0", q["s0"].astype(int).reshape(3, 3).tolist(), "s1", q["s1"].astype(int).reshape(3, 3).tolist(), "below", q["sm1"].astype(int).reshape(3, 3).tolist())
# player route
from jax_arena import player as PL
def pl(s):
    fl, pos, c, go, looted = PL._route(s, cfg)
    i, k = jnp.clip(jnp.floor(pos[0]).astype(jnp.int32) - cfg.x0, 0, cfg.W - 1), jnp.clip(jnp.floor(pos[2]).astype(jnp.int32) - cfg.z0, 0, cfg.D - 1)
    return dict(go=go, looted=looted, dist=FL.unpack_dist(fl.dist[i, k]), dead=s.players.dead[0], esc=s.players.escaped[0], loot=s.players.loot_t[0], rl=s.clock - s.round_start,
                nd=jnp.hypot(*(s.world.nest - pos)[::2]), xd=jnp.hypot(*(s.world.exit - pos)[::2]), vel=jnp.hypot(*s.players.vel[0][::2]), hp=s.players.hp[0])
pj = jax.jit(jax.vmap(pl, (env.SA,)))
tot = collections.Counter()
for st in d["states"]:
    st = jax.tree_util.tree_map(jnp.asarray, st); o = jax.tree_util.tree_map(np.asarray, pj(st))
    for b in range(len(o["go"])):
        if o["dead"][b] or o["esc"][b] or o["rl"][b] < 1200: continue
        tot["n"] += 1; tot["go"] += int(o["go"][b]); tot["inf"] += int(not np.isfinite(o["dist"][b])); tot["looted"] += int(o["looted"][b]); tot["still"] += int(o["vel"][b] < .02)
        if not o["go"][b] and tot["shown"] < 8: tot["shown"] += 1; print("PL nogo", {k: (round(float(v[b]), 2)) for k, v in o.items()})
print("PLAYER", dict(tot))
