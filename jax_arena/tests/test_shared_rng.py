"""--shared-rng yardstick: same weights twice -> identical rows; different weights on the same seed -> identical world / player spawn / first-tick player state,
and paired_compare joins their rows. Tiny CPU runs (2 worlds, 2 rounds)."""
import json, os, subprocess, sys, tempfile
import numpy as np, pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
W = os.path.join(ROOT, "..", "build", "mappo", "bc-weights.json")
PP = os.path.join(ROOT, "runs", "player_d2.npz")
pytestmark = pytest.mark.skipif(not (os.path.exists(W) and os.path.exists(PP)), reason="needs bc-weights.json and player_d2.npz")

def perturbed(path, tmp):
    d = json.load(open(path)); l = d["layers"][-1]; rng = np.random.default_rng(1)
    l["b"] = (np.array(l["b"]) + rng.normal(0, 2.0, len(l["b"]))).tolist(); p = os.path.join(tmp, "w2.json"); json.dump(d, open(p, "w")); return p

def run(w, out, shared=True):
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "gap_diag.py"), "--weights", w, "--worlds", "2", "--maps", "2", "--rounds", "4", "--greedy", "--seed", "900000", "--pparams", PP, "--out", out] + (["--shared-rng"] if shared else [])
    subprocess.run(cmd, check=True, env=env, cwd=ROOT, capture_output=True)
    return json.load(open(out))["_rows"]

def test_rows_reproducible_and_pairable():
    with tempfile.TemporaryDirectory() as t:
        w2 = perturbed(W, t); a1 = run(W, os.path.join(t, "a1.json")); a2 = run(W, os.path.join(t, "a2.json")); b = run(w2, os.path.join(t, "b.json"))
        assert a1 == a2 and len(a1) >= 4
        assert all({"seed", "round", "world", "kill", "ttk", "deaths", "escaped", "p_hp_lost", "hits"} <= set(r) for r in a1)
        sys.path.insert(0, os.path.join(ROOT, "scripts")); import paired_compare as pc
        out = pc.main([os.path.join(t, "a1.json"), os.path.join(t, "b.json"), "--cols", "kill,deaths", "--boot", "200"])
        assert out["kill"]["n"] == len(a1) and len(b) >= 4

def test_first_tick_world_and_player_independent_of_weights():
    import jax, jax.numpy as jnp
    sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import gap_diag as G
    from jax_arena import env, worldgen, obs, player
    from jax_arena.state import Cfg
    cfg = Cfg.load(terrain="biomes", kernels="warp", hz=20, player_damage=6., dmg_taken=.48, spawn_fix=True); B = 2; seed = 900000
    bank = worldgen.take(worldgen.make_bank(seed, 2, cfg), np.arange(B) % 2); key = jax.random.PRNGKey(seed); pp = player.load_params(PP)
    reset = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)
    with tempfile.TemporaryDirectory() as t:
        res = []
        for w in (W, perturbed(W, t)):
            st = reset(jax.random.split(key, B), cfg, bank); step = G.build_step(cfg, obs.load_net_json(w), True, pp, False, True)
            wk = jax.random.split(jax.random.fold_in(key, 7), B); st0 = jax.tree_util.tree_map(np.asarray, st); st, _, _ = step(st, wk, jnp.int32(0))
            res.append((st0, st))
    (a0, a1), (b0, b1) = res
    assert np.array_equal(a0.players.pos, b0.players.pos) and np.array_equal(a0.world.exit, b0.world.exit)      # spawn / world
    assert np.array_equal(a0.echoes.pos, b0.echoes.pos)
    assert np.array_equal(np.asarray(a1.players.pos), np.asarray(b1.players.pos))                               # first-tick player state
