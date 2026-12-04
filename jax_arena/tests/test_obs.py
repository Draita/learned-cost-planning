import json, os, types
import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from typing import NamedTuple
from jax_arena import consts as C, obs as O, dump

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DUMP = os.path.join(R, "build-jaxdump", "dumps", "dump-Thread-0.jsonl")
PARITY = os.path.join(R, "arena", "src", "test", "resources", "mappo", "parity.json")


def nanify(v): return np.array(v, dtype=np.float64) if not isinstance(v, list) else np.array([[np.nan if y is None else y for y in r] if isinstance(r, list) else (np.nan if r is None else r) for r in v], np.float64)


def raw_args(oi):
    ms = oi["mates"]; M = C.MATES
    mp = np.zeros((M, 3)); mh = np.zeros(M); mst = np.zeros(M)
    for i, m in enumerate(ms): mp[i], mh[i], mst[i] = m["pos"], m["hp"], m["strike"]
    sn = oi["seen"]
    age = 0 if sn is None else oi["seenAge"]
    return (oi["hpFrac"], np.array(oi["pos"]), oi["clock"], sn is not None, np.array(sn["pos"]) if sn else np.zeros(3),
            np.array(sn["look"]) if sn and sn.get("look") else np.full(3, np.nan), age, mp, mh, mst, len(ms))


def test_obs_s_raw_vs_dump():
    ls = dump.lines(DUMP)
    assert len(ls) == 300
    f = jax.jit(O.obs_s_raw)
    worst = 0.
    for d in ls:
        s = np.asarray(f(*raw_args(d["obs_in"])))
        worst = max(worst, np.abs(s - np.array(d["S"])).max())
    assert worst < 1e-9, worst


def test_mates_sorted_and_missing_look():
    mp = np.array([[10., 0, 0], [1, 0, 0], [5, 0, 0], [5, 0, 0], [0, 0, 0]]); mh = np.arange(5) / 10.; ms = np.array([-1., 100, 40, 50, 0])
    s = np.asarray(O.obs_s_raw(.5, np.zeros(3), 20, False, np.zeros(3), np.full(3, np.nan), 0, mp, mh, ms, 4))
    assert s[8] == 4 and s[2] == 60 and s[1] == 0
    assert [s[9 + 7 * i + 5] for i in range(4)] == [.1, .2, .3, 0.]            # distance order 1, 5, 5 (stable), 10
    assert [s[9 + 7 * i + 6] for i in range(4)] == [4., 1., 1.5, -1.]
    assert s[9 + 3] == 0                                                       # no prey: no mate->player offset


class _Ec(NamedTuple):
    pos: object; hp: object; alive: object; seen_pos: object; seen_look: object; seen_tick: object; mate_known: object; strike_at: object
    c_kind: object; c_name: object; c_switched: object; c_last: object


def test_obs_s_matches_raw():
    E = C.E; rng = np.random.default_rng(1)
    pos = rng.uniform(0, 50, (E, 3)); hp = rng.uniform(1, 20, E); alive = np.array([1, 1, 0, 1, 1, 1], bool)
    mk = np.zeros((E, E), bool); mk[0] = [0, 1, 1, 1, 0, 1]
    ec = _Ec(jnp.array(pos), jnp.array(hp), jnp.array(alive), jnp.array(rng.uniform(0, 50, (E, 3))), jnp.array([[.6, 0, .8]] * E), jnp.full(E, 90),
             jnp.array(mk), jnp.array([-1, 150, 130, 100, -1, 200]), *(jnp.zeros(E, jnp.int32),) * 4)
    st = types.SimpleNamespace(echoes=ec, clock=jnp.int32(100))
    cfg = types.SimpleNamespace(e_health=20.)
    s = np.asarray(O.obs_s(st, cfg, 0))
    idx = [j for j in (1, 3, 5)]            # known & alive (2 dead, 4 unknown)
    idx.sort(key=lambda j: np.hypot(*(pos[j, [0, 2]] - pos[0, [0, 2]])))
    ref = np.asarray(O.obs_s_raw(hp[0] / 20, pos[0], 100, True, np.asarray(ec.seen_pos[0]), np.array([.6, 0, .8]), 10,
                                 np.concatenate([pos[idx], np.zeros((2, 3))]), np.concatenate([hp[idx] / 20, [0, 0]]),
                                 np.concatenate([np.asarray(ec.strike_at)[idx], [0, 0]]), 3))
    np.testing.assert_allclose(s, ref, atol=1e-12)
    assert s[8] == 3 and s[1] == 1 and abs(s[2] - .5) < 1e-12


def test_critic():
    E = C.E
    ec = types.SimpleNamespace(pos=jnp.array([[10., 0, 0], [3, 0, 4], [1, 0, 1], [0, 0, 20], [0, 0, 0], [7, 0, 0]]),
                               hp=jnp.array([20., 10, 5, 20, 0, 2]), alive=jnp.array([1, 1, 1, 1, 0, 1], bool))
    pl = types.SimpleNamespace(pos=jnp.zeros((1, 3)), vel=jnp.array([[.1, 0, -.05]]), yaw=jnp.array([.5]), hp=jnp.array([15.]), dead=jnp.array([False]))
    st = types.SimpleNamespace(echoes=ec, players=pl, clock=jnp.int32(1500), round_start=jnp.int32(0))
    c = np.asarray(O.critic(st, types.SimpleNamespace(e_health=20., player_health=20.)))
    assert c.shape == (48,)
    np.testing.assert_allclose(c[:5], [1, 1, 1, 1, .25]); np.testing.assert_allclose(c[5:10], [1, 1, 3, 4, .5])
    np.testing.assert_allclose(c[10:15], [1, 1, 7, 0, .1]); np.testing.assert_allclose(c[15:20], [1, 1, 10, 0, 1]); np.testing.assert_allclose(c[20:25], [1, 1, 0, 20, 1])
    assert not c[25:40].any()
    np.testing.assert_allclose(c[40:], [.75, 2, -1, -np.sin(.5), np.cos(.5), 1, .5, 5 / 6])


def test_commit_semantics():
    E = C.E; z = jnp.zeros(E, jnp.int32)
    ec = _Ec(*(None,) * 8, jnp.full(E, -1), jnp.full(E, -1), z, jnp.full(E, O.NEVER))
    kinds = jnp.array([0, 0, 1]); idx = jnp.array([3, 4, 0])      # move/run 3, move/run 4, attack
    f = np.asarray(O.commit_feats(ec, 0, 100, kinds, idx))
    assert f[0, 0] == 0 and f[0, 2] == 60
    ec = O.commit_chose(ec, 0, 100, 0, 3)
    f = np.asarray(O.commit_feats(ec, 0, 140, kinds, idx))
    assert list(f[:, 0]) == [1, 1, 0] and list(f[:, 1]) == [1, 0, 0] and f[0, 2] == 2.0
    ec = O.commit_chose(ec, 0, 140, 1, 0)
    f = np.asarray(O.commit_feats(ec, 0, 160, kinds, idx))
    assert f[0, 2] == 1.0 and f[2, 1] == 1
    ec2 = O.commit_chose(ec, 0, 160, 1, 0)                          # same action: clock keeps running
    assert np.asarray(O.commit_feats(ec2, 0, 200, kinds, idx))[0, 2] == 3.0
    f = np.asarray(O.commit_feats(ec, 0, 160 + O.GAP + 1, kinds, idx))
    assert f[2, 1] == 0 and f[0, 2] == 60
    ec3 = O.commit_chose(ec, 0, 160 + O.GAP + 1, 1, 0)             # after a gap the same action counts as a switch
    assert int(ec3.c_switched[0]) == 160 + O.GAP + 1
    assert int(ec3.c_kind[1]) == -1                                  # other Echoes untouched


def _np_net(d, s, x, kinds, commit, state):
    """Straight numpy re-implementation of Net.java loops (float64)."""
    ver = d.get("obsVersion", 1); L = d["layers"]
    def tt(v): v = np.float64(np.float32(v)); return 0. if np.isnan(v) else np.sign(v) * np.log1p(abs(v))
    def dense(w, b, h, th):
        o = np.zeros(len(w))
        for i in range(len(w)):
            sm = b[i]
            for j in range(len(w[i])): sm += w[i][j] * h[j]
            o[i] = np.tanh(sm) if th else sm
        return o
    def inp(i):
        a = [tt(v) for v in s] + [tt(v) for v in x[i]] + [1. if np.isnan(v) else 0. for v in x[i]] + [0.] * C.NK
        a[C.SN + 2 * C.XN + kinds[i]] = 1.
        if ver >= 2: a += [tt(v) for v in commit[i]]
        return a
    n = len(x); z = np.zeros(n)
    sg = lambda v: 1 / (1 + np.exp(-v))
    h1 = [dense(L[0]["w"], L[0]["b"], inp(i), True) for i in range(n)]
    m = np.zeros(len(d["wo"]))
    for i in range(n): m += h1[i] / n
    G = d["gru"]; H = len(state)
    gi, gh = dense(G["wih"], G["bih"], m, False), dense(G["whh"], G["bhh"], state, False); g = np.zeros(H)
    for i in range(H):
        r, zz = sg(gi[i] + gh[i]), sg(gi[H + i] + gh[H + i]); c = np.tanh(gi[2 * H + i] + r * gh[2 * H + i]); g[i] = (1 - zz) * c + zz * state[i]
    add = dense(d["wo"], d["bo"], g, False)
    for i in range(n):
        h = h1[i] + add
        for l in range(1, len(L)): h = dense(L[l]["w"], L[l]["b"], h, l < len(L) - 1)
        z[i] = h[0]
    return z, g


def _rand_case(rng, n):
    S = rng.normal(size=C.SN) * 5; x = rng.normal(size=(n, C.XN)) * 10; x[rng.random(x.shape) < .2] = np.nan
    return S, x, rng.integers(0, C.NK, n), rng.random((n, 3)) * 30


def test_random_v2_gru_vs_numpy():
    p = O.init_net(jax.random.PRNGKey(3), 2, hidden=12, gru=7)
    k = jax.random.split(jax.random.PRNGKey(4), 2)
    p["wo"] = jax.random.normal(k[0], p["wo"].shape) * .5; p["bo"] = jax.random.normal(k[1], p["bo"].shape) * .1
    p["layers"][2]["w"] = p["layers"][2]["w"] * 100
    path = "/tmp/_obs_test_net.json"; O.save_net_json(p, path)
    d = json.load(open(path)); assert d["obsVersion"] == 2 and d["recurrent"] and len(d["gru"]["wih"]) == 21 and d["k"] == 3
    q = O.load_net_json(path)
    for a, b in zip(jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(q)): np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(0); h = jnp.zeros(7); hn = np.zeros(7)
    for step in range(4):
        n = int(rng.integers(2, 8)); S, x, kd, cm = _rand_case(rng, n)
        MCn = C.MC; xp = np.full((MCn, C.XN), 3.); xp[:n] = x; kp = np.zeros(MCn, int); kp[:n] = kd; cp = np.zeros((MCn, 3)); cp[:n] = cm
        mask = np.arange(MCn) < n
        z, h = O.logits(q, S, xp, kp, cp, mask, h)
        zn, hn = _np_net(d, S, x, kd, cm, hn)
        np.testing.assert_allclose(np.asarray(z)[:n], zn, atol=1e-9); assert np.isneginf(np.asarray(z)[n:]).all()
        np.testing.assert_allclose(np.asarray(h), hn, atol=1e-10)


def _net_from_dict(d, tmp_path, name):
    f = tmp_path / name; f.write_text(json.dumps(d)); return O.load_net_json(str(f))


def test_java_fixtures(tmp_path):
    P = json.load(open(PARITY))
    worst = 0.
    q = _net_from_dict(P["weights"], tmp_path, "v1.json"); assert O.version_of(q) == 1 and O.gru_size(q) == 0
    for c in P["cases"]:
        x = nanify(c["x"]); n = len(x); kd = np.array(c["kinds"])
        pr, _ = O.probs(q, np.array(c["s"]), x, kd, jnp.zeros((n, 3)), np.ones(n, bool), jnp.zeros(0))
        worst = max(worst, np.abs(np.asarray(pr) - c["probs"]).max())
    for key in ("v2", "gru"):
        sec = P[key]; q = _net_from_dict(sec["weights"], tmp_path, key + ".json")
        assert O.version_of(q) == 2 and (O.gru_size(q) > 0) == (key == "gru")
        h = jnp.zeros(O.gru_size(q))
        for c in sec["steps"]:
            x = nanify(c["x"]); n = len(x)
            xp = np.concatenate([x, np.zeros((C.MC - n, C.XN))]); kp = np.concatenate([c["kinds"], np.zeros(C.MC - n, int)]).astype(int)
            cp = np.concatenate([np.array(c["commit"]), np.zeros((C.MC - n, 3))]); mask = np.arange(C.MC) < n
            pr, h = O.probs(q, np.array(c["s"]), xp, kp, cp, mask, h)
            worst = max(worst, np.abs(np.asarray(pr)[:n] - c["probs"]).max())
    assert worst < 1e-9, worst


def test_roundtrip_repo_weights(tmp_path):
    f = os.path.join(R, "build", "mappo", "bc-weights.json")
    if not os.path.exists(f): pytest.skip("no weights")
    p = O.load_net_json(f); g = str(tmp_path / "o.json"); O.save_net_json(p, g)
    q = O.load_net_json(g)
    for a, b in zip(jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(q)): np.testing.assert_array_equal(a, b)
    x = np.zeros((C.MC, C.XN)); pr, _ = O.probs(p, np.zeros(C.SN), x, np.arange(C.MC) % C.NK, jnp.zeros((C.MC, 3)), np.arange(C.MC) < 5, jnp.zeros(0))
    assert abs(float(pr.sum()) - 1) < 1e-9
