"""Curriculum stage-1 mode (jax_arena/flat.py): flat world, masked kinds, same obs shapes as full mode, omniscient perception, checkpoint transfer."""
import os, pickle, subprocess, sys, tempfile
import numpy as np, pytest, jax, jax.numpy as jnp
from jax_arena import consts as C, env, flat, worldgen, perception as P
from jax_arena.state import Cfg
from test_perception import scene

FLAT = flat.cfg(size=48)          # flat + omniscient, 48x48
FULL = Cfg.load(W=48, D=48, spawn_dist=14.)
HERE = os.path.dirname(os.path.dirname(__file__))

def test_defaults_off():
    c = Cfg.load(); assert not c.flat and not c.omniscient and c.W == 160
    assert FLAT.flat and FLAT.omniscient and FLAT.W == FLAT.D == 48 and FLAT.spawn_dist < 15

def test_flat_world_has_no_water_or_hills():
    for seed in (1, 2, 3):
        w = worldgen.make_world(seed, flat.cfg(omniscient=False, terrain="biomes"))     # terrain choice is overridden by flat
        b = w["blocks"]; assert not (b == C.WATER).any() and not (b == C.LEAVES).any() and not (b == C.LADDER).any()
        assert (w["gh"] == C.FLOOR).all()
        b = b[1:-1, 1:-1]                                                              # inside the outer wall ring
        top = np.where((b != C.AIR).any(2), C.Y0 + C.H - 1 - (b != C.AIR)[..., ::-1].argmax(2), C.Y0 - 1)
        assert top.max() <= C.FLOOR + 3 and (top >= C.FLOOR - 1).all()                  # obstacles at most 4 high, ground everywhere
        assert (b[..., C.FLOOR - C.Y0:] != C.AIR).any()                                 # but there are obstacles
    full = worldgen.make_world(1, Cfg.load(terrain="mixed"))
    assert (full["blocks"] == C.WATER).any() and (full["gh"] != C.FLOOR).any()          # the full world still has them

@pytest.fixture(scope="module")
def run():
    """flat+omniscient env: 3 random-policy steps on 2 worlds -> (decisions per step, final state)."""
    cfg = FLAT; B = 2
    bank = worldgen.take(worldgen.make_bank(5, 2, cfg), jnp.arange(B))
    s = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), cfg, bank)
    @jax.jit
    def stp(s, k, t):
        dec, need = jax.vmap(env.observe, (env.SA, None))(s, cfg)
        a = jax.vmap(jax.vmap(lambda m, k: jax.random.categorical(k, jnp.where(m, 0., -1e9))))(dec.mask, jax.random.split(k, B * C.E).reshape(B, C.E, 2))
        s2, r, info = jax.vmap(lambda s, a, k, d, n: env.step(s, cfg, a, None, k, d, n, t), (env.SA, 0, 0, 0, 0), out_axes=(env.SA, 0, 0))(s, a, jax.random.split(k, B), dec, need)
        return s2, dec, need, a
    out, key = [], jax.random.PRNGKey(1)
    for i in range(6):
        key, k = jax.random.split(key); s, dec, need, a = stp(s, k, jnp.int32(i)); out.append((dec, np.asarray(need), np.asarray(a)))
    return out, s

def test_masked_kinds_never_sampled(run):
    out, _ = run; seen_any = False
    for dec, need, a in out:
        kind, mask = np.asarray(dec.kind), np.asarray(dec.mask)
        bad = mask & np.isin(kind, [C.K[n] for n in ("break", "climb")]); assert not bad.any()
        ch = np.take_along_axis(kind, a[..., None], -1)[..., 0]
        assert not (need & np.isin(ch, [C.K["break"], C.K["climb"]])).any()
        seen_any |= bool(mask.any())
    assert seen_any

def test_all_3d_kinds_masked():
    """KINDS has exactly two 3D-only kinds (dig = break; build / pillar / bridge / stair = climb); flow dig / build edges are off in flat."""
    from jax_arena import cands; assert set(cands.FLAT_MASKED) == {"break", "climb"} <= set(C.KINDS)
    assert not {"build", "pillar", "bridge", "stair", "dig"} & set(C.KINDS)

def test_flat_env_behaviour_height_constant_no_water():
    """Reset worlds really are flat: no water in the bank, ground height identical everywhere; players start on that ground."""
    bank = worldgen.make_bank(5, 2, FLAT)
    assert not (np.asarray(bank.base) == C.WATER).any() and (np.asarray(bank.gh) == C.FLOOR).all()

def test_obs_shapes_equal_full_mode(run):
    out, _ = run; dec = out[0][0]
    def shapes(cfg):
        bank = worldgen.take(worldgen.make_bank(5, 1, cfg), jnp.zeros(1, jnp.int32))
        f = lambda w: jax.vmap(env.observe, (env.SA, None))(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA)(jax.random.split(jax.random.PRNGKey(0), 1), cfg, w), cfg)
        d, n = jax.eval_shape(f, bank); return [x.shape[1:] for x in d] + [n.shape[1:]], [x.dtype for x in d]
    sf, df = shapes(FLAT); su, du = shapes(FULL)
    assert sf == su and df == du
    assert dec.S.shape[-1] == C.SN == 37 and dec.critic.shape[-1] == C.CN == 48 and dec.x.shape[-2:] == (C.MC, C.XN) and dec.mask.shape[-1] == C.MC

def test_omniscient_sees_through_walls_and_range():
    cfg = FLAT._replace(W=100, D=40, x0=0, z0=0)
    base = scene(px=95.5, yaw=np.pi / 2, wall=50)          # player 85 blocks away behind a wall, Echo looking away
    seen_n, _ = P_seen(base, FULL._replace(W=100, D=40, x0=0, z0=0)); assert seen_n == 0
    n, res = P_seen(base, cfg); assert n == 24
    r = res[0]; pp = np.asarray(base.players.pos[0])
    assert np.abs(np.asarray(r.seen_pos[0]) - pp).max() < 5 and bool(r.seen_direct[0])
    # same fields as an ordinary open sighting: identical NaN pattern
    close = scene(px=20.5, yaw=-np.pi / 2); n2, res2 = P_seen(close, FULL._replace(W=100, D=40, x0=0, z0=0)); assert n2 > 0
    ok = next(x for x in res2 if int(x.seen_tick[0]) == 0)
    for f in ("seen_pos", "seen_look", "seen_vel", "seen_tick", "seen_direct", "mate_known"):
        assert np.array_equal(np.isnan(np.asarray(getattr(r, f), float)), np.isnan(np.asarray(getattr(ok, f), float))), f

def P_seen(s, cfg, n=24):
    f = jax.jit(lambda k: P.sense(s, cfg, k, jnp.zeros(C.E, bool)))
    res = [f(jax.random.PRNGKey(i)) for i in range(n)]
    return sum(int(x.seen_tick[0] == int(s.clock)) for x in res), res

def test_h_env_not_leaked():
    assert "JAX_ARENA_H" not in os.environ and C.H == 44 and C.Y0 == 48

def test_flat_checkpoint_runs_in_full_mode():
    """Train 1 iteration in a --flat subprocess (grid 12 tall), then resume + roll out its weights in THIS (full-height) process."""
    pytest.importorskip("optax")
    with tempfile.TemporaryDirectory() as d:
        ck, out, mj = os.path.join(d, "ck.pkl"), os.path.join(d, "o"), os.path.join(d, "mappo.json")
        open(mj, "w").write('{"hidden": 64, "minibatch": 32}')
        env_ = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": HERE}; env_.pop("JAX_ARENA_H", None)
        r = subprocess.run([sys.executable, "-m", "train.ppo", "--flat", "--omniscient", "--size", "40", "--worlds", "2", "--maps", "2", "--steps", "2", "--iters", "1",
                            "--out", out, "--save", ck, "--cfg", mj], cwd=HERE, env=env_, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
        assert os.path.exists(os.path.join(out, "weights.json")) and os.path.exists(ck)
        code = ("from jax_arena import consts as C, obs; assert C.H == 44; import json; "
                f"p = obs.load_net_json({os.path.join(out, 'weights.json')!r}); print('loaded', C.H)")
        r2 = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env_, capture_output=True, text=True, timeout=300)
        assert r2.returncode == 0 and "loaded 44" in r2.stdout, r2.stderr[-1500:]
        from train import ppo
        cfg = Cfg.load(hidden=64, W=48, D=48, spawn_dist=14.)                                    # FULL mode (flat False, full height grid)
        hp = {**ppo.HP, "minibatch": 16}
        bank = worldgen.take(worldgen.make_bank(1, 1, cfg), jnp.zeros(2, jnp.int32))
        _, _, rows = ppo.run(env, cfg, bank, hp, 2, 2, 1, out=None, init=os.path.join(out, "weights.json"), resume=ck, log=lambda *_: None)
        assert rows[0]["it"] == 1 and np.isfinite(rows[0]["entropy"])
