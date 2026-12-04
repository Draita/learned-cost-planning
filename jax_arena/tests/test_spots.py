import os, sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import pytest
from jax_arena import consts as C, dump, spots as S
from jax_arena.state import State, Echoes, Players, Rocks, Flow, Metrics

DUMP = os.path.join(os.path.dirname(__file__), "..", "..", "build-jaxdump", "dumps", "dump-Thread-0.jsonl")
needs_dump = pytest.mark.skipif(not os.path.exists(DUMP), reason="no java dump")
NB = 8

def _args(l):
    pl = l["planner"]; q = pl["lastQuery"]; sit = q["sit"]; fcs = q["forecasts"][:S.TOP]
    nanv = lambda v: np.full(3, np.nan) if v is None else np.array(v, float)
    fc = np.full((C.MF, 3), np.nan)
    for i, f in enumerate(fcs): fc[i] = f["pos"]
    vis = np.full((8, 3), np.nan); v = q["visited"][-8:]
    if v: vis[:len(v)] = v
    ban = np.full((NB, 3), np.nan); b = q["banned"][:NB]
    if b: ban[:len(b)] = b
    s = np.array([sit["ambush"], sit["above"], sit["fleeing"], sit["follow"], sit["pursue"]])
    return (nanv(q["from"]), nanv(q["eye"]), nanv(q["look"]), fc, len(q["forecasts"]), s, nanv(sit["prey"]), vis, nanv(pl["keep"]), ban), len(q["forecasts"])

def _cmp(l, out, modulo=False):
    """modulo=False: identical list. modulo=True: Java spots that JAX also generated (drops FloodSpace openings) appear in the same order with equal attributes."""
    ref = l["planner"]["lastSpots"]; n = int(out[5]); pos = np.asarray(out[0])[:n]
    at = lambda i: (np.asarray(out[1])[i], float(out[2][i]), np.asarray(out[3])[i], np.asarray(out[4])[i])
    if not modulo:
        if n != len(ref): return False
        return all(np.allclose(pos[i], r["pos"], atol=1e-6) and at(i) == (r["concealed"], r["exposure"], r["sight"], r["fresh"]) or
                   (np.allclose(pos[i], r["pos"], atol=1e-6) and at(i)[0] == r["concealed"] and abs(at(i)[1] - r["exposure"]) < 1e-6
                    and at(i)[2] == r["sight"] and at(i)[3] == r["fresh"]) for i, r in enumerate(ref))
    ji = [r for r in ref if (np.abs(pos - np.array(r["pos"])).max(1) < 1e-6).any()]
    mi = [i for i in range(n) if any(np.allclose(pos[i], r["pos"], atol=1e-6) for r in ref)]
    if len(ji) != len(mi) or len(ji) < .8 * len(ref): return False
    return all(np.allclose(pos[i], r["pos"], atol=1e-6) and at(i)[0] == r["concealed"] and abs(at(i)[1] - r["exposure"]) < 1e-6
               and at(i)[2] == r["sight"] and at(i)[3] == r["fresh"] for i, r in zip(mi, ji))

@needs_dump
def test_spots_vs_java():
    ls = dump.lines(DUMP, 30)
    cfg = dump.room_cfg(ls[0])
    run = jax.jit(lambda w, a: S.spots(w, cfg, *a[:-1], banned=a[-1]))
    exact, mod = [], []
    for l in ls:
        w = dump.world(l); a, nf = _args(l)
        out = run(w, tuple(jnp.asarray(x) if not isinstance(x, int) else x for x in a))
        exact.append(_cmp(l, out)); mod.append(_cmp(l, out, True))
    print("spots match: identical list %.3f, identical modulo FloodSpace openings %.3f (%d lines)" % (np.mean(exact), np.mean(mod), len(ls)))
    assert np.mean(mod) > .6

def _state(cfg, w):
    E, f = C.E, jnp.float32
    z3, nan3 = np.zeros((E, 3), np.float32), np.full((E, 3), np.nan, np.float32)
    pos = np.tile(np.array([250., 64., 280.], np.float32), (E, 1)) + np.arange(E)[:, None] * np.array([2., 0, 1], np.float32)
    seen = nan3.copy(); seen[0] = [235., 64., 292.]
    look = nan3.copy(); look[0] = [1., 0., 0.]
    tick = np.full(E, -1, np.int32); tick[0] = 95
    hp = np.full(E, 30., np.float32)
    ech = Echoes(pos=jnp.asarray(pos), vel=jnp.asarray(z3), yaw=jnp.zeros(E, f), hp=jnp.asarray(hp), alive=jnp.ones(E, bool),
                 act_kind=jnp.full(E, -1, jnp.int32), act_tgt=jnp.asarray(nan3), act_idx=jnp.zeros(E, jnp.int32), act_t=jnp.zeros(E, jnp.int32),
                 windup=jnp.zeros(E, jnp.int32), recover=jnp.zeros(E, jnp.int32), rock_cd=jnp.zeros(E, f), charges=jnp.zeros(E, jnp.int32),
                 carried=jnp.zeros(E, jnp.int32), brk_slot=jnp.full(E, -1, jnp.int32), next_decide=jnp.zeros(E, jnp.int32),
                 seen_pos=jnp.asarray(seen), seen_look=jnp.asarray(look), seen_vel=jnp.zeros((E, 3), f), seen_tick=jnp.asarray(tick),
                 seen_direct=jnp.asarray(tick >= 0), heard_pos=jnp.asarray(nan3), heard_tick=jnp.full(E, -1, jnp.int32),
                 mate_known=jnp.asarray(~np.eye(E, dtype=bool)), strike_at=jnp.full(E, -1, jnp.int32), heard_sig=jnp.full((E, 12), jnp.nan, f),
                 reply=jnp.full((E, 4), jnp.nan, f), reply_ready=jnp.zeros(E, bool), caller_dist=jnp.full(E, jnp.nan, f),
                 visited=jnp.full((E, 8, 3), jnp.nan, f), c_kind=jnp.full(E, -1, jnp.int32), c_name=jnp.zeros(E, jnp.int32),
                 c_switched=jnp.zeros(E, jnp.int32), c_last=jnp.full(E, -2 ** 30, jnp.int32), gru_h=jnp.zeros((E, 0), f))
    pl = Players(pos=jnp.array([[225., 64., 295.]], f), vel=jnp.zeros((1, 3), f), yaw=jnp.zeros(1, f), hp=jnp.full(1, 20., f), dead=jnp.zeros(1, bool),
                 escaped=jnp.zeros(1, bool), loot_t=jnp.zeros(1, jnp.int32), sneak=jnp.zeros(1, bool), sprint=jnp.zeros(1, bool), moving=jnp.zeros(1, bool),
                 swung=jnp.zeros(1, bool), noise_t=jnp.zeros(1, jnp.int32), blocks=jnp.zeros(1, jnp.int32), swing_cd=jnp.zeros(1, jnp.int32),
                 brk_slot=jnp.full(1, -1, jnp.int32), h=jnp.zeros((1, 0), f))
    rocks = Rocks(pos=jnp.zeros((C.NROCK, 3), f), vel=jnp.zeros((C.NROCK, 3), f), owner=jnp.full(C.NROCK, -1, jnp.int32), age=jnp.zeros(C.NROCK, jnp.int32))
    flow = Flow(dist=jnp.zeros((cfg.W, cfg.D), f), floor=jnp.zeros((cfg.W, cfg.D), jnp.int32), tick=jnp.int32(0))
    m = Metrics(*[jnp.zeros((), f)] * 4, *[jnp.full((), -1, jnp.int32)] * 4)
    return State(world=w, echoes=ech, players=pl, rocks=rocks, flow=flow, metrics=m, clock=jnp.int32(100), round_start=jnp.int32(0),
                 round=jnp.int32(0), done=jnp.array(False), key=jax.random.PRNGKey(0))

@needs_dump
def test_planner_ctx_shapes_jit_vmap():
    l = dump.lines(DUMP, 1)[0]; cfg = dump.room_cfg(l); w = dump.world(l)
    st = _state(cfg, w)
    ctx = jax.jit(lambda s, e: S.planner_ctx(s, cfg, e))(st, 0)
    assert ctx.spot_pos.shape == (C.MS, 3) and ctx.fc_pos.shape == (C.MF, 3) and ctx.m_pos.shape == (C.MATES, 3)
    assert int(ctx.m_n) == C.E - 1 and int(ctx.fc_n) >= 1 and int(ctx.spot_n) >= 1
    assert np.allclose(ctx.eye, [235., 65.62, 292.]) and np.allclose(ctx.here, st.echoes.pos[0])
    assert np.allclose(ctx.fc_p[0], .5 * np.exp(-5 / 400.), atol=1e-6)
    assert np.isnan(np.asarray(S.planner_ctx(st, cfg, 1).eye)).all()       # Echo 1 never saw the player
    allc = jax.jit(jax.vmap(lambda s, e: S.planner_ctx(s, cfg, e), in_axes=(None, 0)))(st, jnp.arange(C.E))
    assert allc.spot_pos.shape == (C.E, C.MS, 3) and allc.sit.shape == (C.E, 5) and allc.hunt.shape == (C.E, 5)
    assert np.allclose(allc.spot_pos[0][0], st.echoes.pos[0])
    assert (np.asarray(allc.spot_n) <= C.MS).all()
