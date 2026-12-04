"""Java JaxDump reader (arena JaxDump.java, -Darena.jaxdump=<dir>): one JSON line per actor decision. Frozen helper; parity tests extend it."""
import base64, gzip, json
import numpy as np
import jax.numpy as jnp
from . import consts as C
from .state import Cfg, World

def lines(path, n=None):
    out = []
    with open(path) as f:
        for i, l in enumerate(f):
            if n is not None and i >= n: break
            out.append(json.loads(l))
    return out

def nan(v, shape=None):
    """JSON null -> NaN, recursively."""
    a = np.array([np.nan if x is None else x for x in v] if isinstance(v, list) and (not v or not isinstance(v[0], list)) else
                 [[np.nan if y is None else y for y in x] for x in v], dtype=np.float64) if v is not None else np.full(shape or 3, np.nan)
    return a

def room_cfg(d, **over):
    r = d["room"]
    return Cfg.load(W=r["w"], D=r["d"], x0=r["x0"], z0=r["z0"], **over)

def world(d):
    """World pytree from a dump line's room (no break / change state)."""
    r = d["room"]; W, D, H = r["w"], r["d"], r["H"]
    blocks = np.frombuffer(gzip.decompress(base64.b64decode(r["blocks"])), np.uint8).reshape(W, D, H)
    dark = np.frombuffer(gzip.decompress(base64.b64decode(r["dark"])), np.uint8).reshape(W, D).astype(bool)
    roof = np.array(r["roof"], np.int32).reshape(W, D)
    torch = np.zeros((C.NTORCH, 3), np.int32); t = np.array(r["torches"], np.int32).reshape(-1, 3)[:C.NTORCH]; torch[:len(t)] = t
    z3 = np.zeros(3, np.float32)
    return World.build(blocks=jnp.asarray(blocks), roof=jnp.asarray(roof), gh=jnp.zeros((W, D), jnp.int32), dark=jnp.asarray(dark),
                 torch=jnp.asarray(torch), torch_n=jnp.int32(len(t)), nest=jnp.asarray(z3), exit=jnp.asarray(z3),
                 brk_cell=jnp.zeros((C.NBRK, 3), jnp.int32), brk_prog=jnp.zeros(C.NBRK), brk_on=jnp.zeros(C.NBRK, bool),
                 chg_cell=jnp.zeros((C.NCHG, 3), jnp.int32), chg_old=jnp.zeros(C.NCHG, jnp.uint8), chg_n=jnp.int32(0))


# ---------------------------------------------------------------------------------------------------------------------------------
# dump.ctx: planner context of one dump line (parity seam, spec 4.13)
# ---------------------------------------------------------------------------------------------------------------------------------
LONG_NONE = 2 ** 62        # Long.MAX_VALUE-ish "no sighting" age
_LONG_SOURCES = {"truth", "last-seen", "heard", "director", "order"}   # Actions.window: 600 ticks, every other source (extrapolated, live:*, exit, ...) 100

def _v3(v):
    return np.full(3, np.nan) if v is None else np.array([np.nan if x is None else x for x in v], np.float64)

def _f(v):
    return np.nan if v is None else float(v)

def _cell4(breach, seconds):
    """Java breach (cell xyz as list or {x,y,z}/{pos} dict) + breachSeconds -> f32[4]; NaN when there is no breach."""
    if breach is None: return np.full(4, np.nan)
    if isinstance(breach, dict):
        breach = breach.get("pos") or breach.get("cell") or [breach.get("x"), breach.get("y"), breach.get("z")]
    return np.array([float(breach[0]), float(breach[1]), float(breach[2]), _f(seconds)], np.float64)

def ctx(d):
    """state.Ctx from a JaxDump line (dtype: float64 numpy -> jnp follows jax_enable_x64, so parity tests get float64, training float32).
    - mates = planner.xMates in Java list order (m_n = -1 when the list is null); spots = lastSpots in order, spot 0 = here.
    - fc_window: Actions.window(source): 600 for truth/last-seen/heard/director/order, else 100.
    - quiet_side: "front"/"side"/"back" -> 0/1/2, else -1.
    - dig_breach: the Java breach cell is only recomputable by terrain() when dig/coop/charge state is unchanged, which a dump cannot tell, so
      whenever planner.breach is non-null we pass [breach cell, breachSeconds] through (a no-op when terrain() would agree, authoritative otherwise).
      The dumps seen so far have breach = null, so this path is untested against real data.
    - build_seconds: planner.build (record) .seconds, else NaN.  habit: first four of planner.habit (perch, wet, shelter, hurt; NaN when preyId null)."""
    p = d["planner"]; q = p["lastQuery"]; sit = q["sit"]; hu = p.get("lastHunt"); sp = p["lastSpots"][:C.MS]; fc = q["forecasts"][:C.MF]
    mates = p.get("xMates"); mm = (mates or [])[:C.MATES]
    f = lambda a: jnp.asarray(np.asarray(a, np.float64))
    i32 = lambda a: jnp.asarray(np.asarray(a, np.int32))
    b = lambda a: jnp.asarray(np.asarray(a, bool))
    def pad(rows, n, w=None, fill=np.nan, dt=np.float64):
        a = np.full((n,) + (() if w is None else (w,)), fill, dt)
        for i, r in enumerate(rows): a[i] = r
        return a
    eye = _v3(q.get("eye")); prey = _v3(p.get("prey"))
    if np.isnan(prey).any() and not np.isnan(eye).any(): prey = eye - np.array([0, 1.62, 0])
    habit = p.get("habit"); habit = np.full(4, np.nan) if habit is None or p.get("preyId") is None else np.array(habit[:4], np.float64)
    sd = p.get("sideDeaths") or {}
    qs = {"front": 0, "side": 1, "back": 2}.get(p.get("quietSide"), -1)
    build = p.get("build"); bsec = np.nan
    if build is not None: bsec = _f(build.get("seconds") if isinstance(build, dict) else build)
    return C_ctx(
        tick=i32(q["tick"]), here=f(_v3(q["from"])), eye=f(eye), look=f(_v3(q.get("look"))), prey=f(prey), prey_vel=f(_v3(p.get("preyVel"))),
        may_strike=b(bool(q.get("mayStrike"))),
        sit=b([bool(sit.get("ambush")), bool(sit.get("above")), bool(sit.get("fleeing")), bool(sit.get("follow")), bool(sit.get("pursue"))]),
        hunt_on=b(hu is not None),
        hunt=f(np.full(5, np.nan) if hu is None else [hu["dist"], hu["height"], hu["secondsSinceSeen"], 1.0 if hu["stared"] else 0.0, hu["ownHealth"]]),
        spot_pos=f(pad([s["pos"] for s in sp], C.MS, 3)), spot_conc=b(pad([s["concealed"] for s in sp], C.MS, fill=False, dt=bool)),
        spot_exp=f(pad([s["exposure"] for s in sp], C.MS)), spot_sight=b(pad([s["sight"] for s in sp], C.MS, fill=False, dt=bool)),
        spot_fresh=b(pad([s["fresh"] for s in sp], C.MS, fill=False, dt=bool)), spot_n=i32(len(sp)),
        fc_pos=f(pad([x["pos"] for x in fc], C.MF, 3)), fc_p=f(pad([x["p"] for x in fc], C.MF)),
        fc_tick=i32(pad([x["tick"] for x in fc], C.MF, fill=0, dt=np.int64)),
        fc_window=i32(pad([600 if x["source"] in _LONG_SOURCES else 100 for x in fc], C.MF, fill=100, dt=np.int64)), fc_n=i32(len(fc)),
        m_pos=f(pad([m["pos"] for m in mm], C.MATES, 3)), m_tgt=f(pad([_v3(m.get("target")) for m in mm], C.MATES, 3)),
        m_strike=i32(pad([m.get("strike", -1) for m in mm], C.MATES, fill=-1, dt=np.int64)),
        m_hp=f(pad([_f(m.get("hp")) for m in mm], C.MATES)), m_hasid=b(pad([m.get("id") is not None for m in mm], C.MATES, fill=False, dt=bool)),
        m_n=i32(-1 if mates is None else len(mm)),
        pack=f(_f(p.get("xPack"))), stall=f(_f(p.get("xStall"))), rock_in=f(_f(p.get("xRockIn"))), mate_seen=f(_f(p.get("mateSeen"))),
        chase_held=f(_f(p.get("chaseHeld"))), allies=f(_f(p.get("allies"))), intrusion=f(_f(p.get("intrusion"))),
        evidence_age=f(_f(p.get("evidenceAge"))), caller_dist=f(_f(p.get("callerDist"))),
        side_deaths=f([sd.get("front", 0), sd.get("side", 0), sd.get("back", 0)]), habit=f(habit),
        heard=f([np.nan if x is None else x for x in (p.get("heard") or [None] * 12)]),
        reply=f([np.nan if x is None else x for x in (p.get("reply") or [None] * 4)]),
        signal_ready=b(bool(p.get("signalReady"))), reply_ready=b(bool(p.get("replyReady"))), no_route=f(_v3(p.get("noRoute"))),
        dig_breach=f(_cell4(p.get("breach"), p.get("breachSeconds"))), build_seconds=f(bsec), quiet_side=i32(qs))

from .state import Ctx as C_ctx
