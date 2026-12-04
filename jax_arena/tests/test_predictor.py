"""Cfg.predictor parity: jax_arena/predictor.py vs the Java PlayerPredictor(15, 30, 60) on a fixed 1 Hz trail (scripts/java/PredictorParity.java ->
tests/data/predictor_java.txt: 'S tick x y z gx gy gz' per step, then 'P horizon technique dx dy dz p eta support' per non-rules guess)."""
import os
import jax, jax.numpy as jnp, numpy as np
from jax_arena import predictor as PR

DATA = os.path.join(os.path.dirname(__file__), "data", "predictor_java.txt")

def _steps():
    out = []
    for ln in open(DATA):
        t = ln.split()
        if t[0] == "S": out.append(([int(v) for v in t[1:]], []))
        elif t[0] == "P": out[-1][1].append((int(t[1]), t[2], int(t[3]), int(t[4]), int(t[5]), float(t[6]), float(t[7]), int(t[8])))
    return out

def test_parity_with_java():
    obs = jax.jit(PR.observe)
    P = PR.init(); bad = []
    for n, ((tick, x, y, z, gx, gy, gz), jv) in enumerate(_steps()):
        P = obs(P, jnp.int32(tick), jnp.array([x, y, z], jnp.int32), jnp.array([gx, gy, gz], jnp.int32))
        ok, d, p, e, c = (np.asarray(a) for a in (P.g_ok, P.g_dest, P.g_p, P.g_eta, P.cnt))
        mine = sorted((PR.HZ[h], PR.TECH[t], *map(int, d[h, t]), float(p[h, t]), float(e[h, t]), int(c[h, t])) for h, t in zip(*np.nonzero(ok)))
        java = sorted(jv)
        keys = [m[:5] + m[7:] for m in mine] == [j[:5] + j[7:] for j in java]
        if not keys or (mine and not np.allclose([m[5:7] for m in mine], [j[5:7] for j in java], atol=2e-4)): bad.append((n, tick, mine, java))
    assert not bad, f"{len(bad)} steps differ; first: {bad[0]}"

def test_feed_live_view_shapes():
    P = PR.init(0)
    ex = jnp.full((PR.NE, 4), jnp.nan, jnp.float32).at[0].set(jnp.array([30.5, 64, 10.5, .5]))
    f = jax.jit(PR.feed)
    for i in range(40): P = f(P, jnp.int32(20 * i), jnp.array([10. + i, 64., 10.]), jnp.float32(-1.57), ex, jnp.int32(0))
    assert P.lv_pos.shape == (4, 3) and np.isfinite(np.asarray(P.lv_p)).all()

def test_env_live_forecasts():
    """flat + omniscient env with Cfg.predictor (+ exits): the predictor is fed every 20 ticks, a STARE copies the live view into the Echoes, and the
    planner's forecasts carry it; the flag off leaves every new field None."""
    from jax_arena import consts as C, env, flat, worldgen, spots
    from jax_arena.state import Cfg
    assert not Cfg.load().predictor
    cfg = flat.cfg(size=72)._replace(predictor=True, exits=True); B = 1   # exits need >= 65 columns
    bank = worldgen.take(worldgen.make_bank(5, 1, cfg), jnp.arange(B))
    s = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), cfg, bank)
    @jax.jit
    def stp(s, k, t):
        dec, need = jax.vmap(env.observe, (env.SA, None))(s, cfg)
        a = jnp.zeros(need.shape, jnp.int32)
        return jax.vmap(lambda s, a, k, d, n: env.step(s, cfg, a, None, k, d, n, t), (env.SA, 0, 0, 0, 0), out_axes=(env.SA, 0, 0))(s, a, jax.random.split(k, B), dec, need)[0]
    key = jax.random.PRNGKey(1); got = None
    x0 = s.players.pos[:, 0, 0]
    for i in range(160):           # scores need 3 resolved 15 s windows (~31 s); a still player gives few guesses, so walk it 12 blocks back and forth
        s = s._replace(players=s.players._replace(pos=s.players.pos.at[:, 0, 0].set(x0 + 6 - abs(i % 48 - 24) / 2)))
        key, k = jax.random.split(key); s = stp(s, k, jnp.int32(i))
        up = np.asarray(s.echoes.lv_until[0]) > int(s.clock[0])
        if got is None and (np.asarray(s.echoes.lv_p[0])[up] > 0).any():
            e = int(np.argmax(up & (np.asarray(s.echoes.lv_p[0]) > 0).any(1)))
            ctx = jax.vmap(lambda st: spots.planner_ctx(st, cfg, e), (env.SA,))(s); got = (s, ctx); break
    assert int(s.pred.step[0]) >= 30 and int(s.echoes.sight_run[0].max()) >= 40 and got is not None
    n = int(got[1].fc_n[0]); assert n >= 2 and np.isfinite(np.asarray(got[1].fc_pos[0, :n])).all()
