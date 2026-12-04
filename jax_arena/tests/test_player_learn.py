import os, time, tempfile
import numpy as np, jax, jax.numpy as jnp, pytest
from jax_arena import gpu_lock, pool as pm, player, preal
from jax_arena.state import Cfg

def test_default_off_and_hooks_inert():
    assert Cfg().player_learn is False
    from train import ppo
    import inspect
    assert "pdec=None" in inspect.signature(ppo.build).__str__().replace(" ", "") or ppo.build.__defaults__[-1] is None   # no pool hook by default

def test_lock_priority_pause_resume(tmp_path):
    f = str(tmp_path / "GPU.lock")
    ev, pl = gpu_lock.Lock("eureka", "eureka", f), gpu_lock.Lock("player", "player", f)      # priorities player 3 > test 2 > eureka 1
    assert ev.acquire(wait=False) and ev.mine() and not ev.should_yield()
    assert not pl.try_acquire()                       # held
    pl.request(); assert ev.should_yield()            # higher priority asks: eureka must pause
    ev.release(); assert pl.try_acquire() and pl.mine()
    assert not ev.try_acquire()                       # player holds
    tl = gpu_lock.Lock("test", "test", f); assert not tl.try_acquire()
    tl.request(); assert not pl.should_yield()        # lower priority never preempts the player
    tl.cancel_request(); pl.release(); assert ev.free() and not ev.higher_waiting()
    assert ev.try_acquire()                           # free again: resumes
    tl.request(); assert ev.should_yield()            # test preempts eureka
    tl.cancel_request(); eq = gpu_lock.Lock("other", "eureka", f); eq.request(); assert not ev.should_yield()   # equal priority never preempts
    ev.release()

def test_lock_stale_heartbeat(tmp_path):
    f = str(tmp_path / "GPU.lock"); a = gpu_lock.Lock("player", "low", f, ttl=.2); assert a.try_acquire(); time.sleep(.4)
    assert a.free() and gpu_lock.Lock("test", "mid", f).try_acquire()

def test_pfsp_weights_and_context(tmp_path):
    P = pm.Pool(str(tmp_path)); prm = [player.init_policy(jax.random.PRNGKey(i)) for i in range(4)]
    for p in prm: P.save(p)
    names = P.names(); assert len(names) == 4
    P.t[names[0]] = [100, 90]; P.t[names[1]] = [100, 10]            # hunters crush p-0000, barely hurt p-0001
    w = P.weights(names[:2]); assert abs(w.sum() - 1) < 1e-6 and w[1] > w[0]       # PFSP favours the snapshot the hunters do NOT beat
    ctx, pool = P.context(frac=.2, pmax=3); assert pool == names[:3][::-1] and ctx["stack"]["w0"].shape[0] == 4 and abs(float(ctx["frac"]) - .2) < 1e-6
    assert float(ctx["probs"].sum()) == pytest.approx(1., abs=1e-5)
    P.update(pool, np.array([[1, 2, 0]]), np.array([[True, True, True]]), np.array([[1, 0, 1]]))
    assert P.t[pool[0]][0] == 1 and P.t[pool[0]][1] == 1 and P.t[pool[1]][0] == 101 and P.t[pool[1]][1] == 10

def test_vectorised_switch_selects_per_world():
    """stack of 3 constant-bias policies; world b must act with stack[idx[b]] (head logits selected, not averaged)."""
    P1, B = 3, 5; z = player.init_policy(jax.random.PRNGKey(0)); z = jax.tree_util.tree_map(jnp.zeros_like, z)
    stack = jax.tree_util.tree_map(lambda x: jnp.stack([x] * P1), z)
    bo = jnp.zeros((P1, sum(player.NACT)));  off = np.cumsum((0,) + player.NACT)
    for i in range(P1): bo = bo.at[i, off[0] + i].set(50.)          # policy i always picks move direction i
    stack["bo"] = bo; idx = jnp.array([0, 1, 2, 2, 0]); o = jnp.zeros((B, player.PO))
    ls = jax.vmap(pm.head_logits, (0, None))(stack, o); ls = [jnp.take_along_axis(l, idx[None, :, None], 0)[0] for l in ls]
    a, _ = pm.sample(ls, jax.random.PRNGKey(1)); assert (np.asarray(a[:, 0]) == np.asarray(idx)).all()
    jax.jit(lambda s, i, o: [jnp.take_along_axis(l, i[None, :, None], 0)[0] for l in jax.vmap(pm.head_logits, (0, None))(s, o)])(stack, idx, o)   # jit-safe

def test_kl_zero_at_reference_positive_elsewhere():
    p = player.init_policy(jax.random.PRNGKey(0)); q = player.init_policy(jax.random.PRNGKey(1)); o = jax.random.normal(jax.random.PRNGKey(2), (7, player.PO))
    lp, lq = pm.head_logits(p, o), pm.head_logits(q, o)
    assert float(pm.kl_ref(lp, lp).max()) < 1e-6 and float(pm.kl_ref(lq, lp).min()) > 0

def test_reward_matches_java_terms():
    from train import ppo_player as pp
    import types
    B = 4; f = jnp.float32
    pre = types.SimpleNamespace(players=types.SimpleNamespace(hp=jnp.full((B, 1), 20.)), metrics=types.SimpleNamespace(taken=jnp.zeros(B), kills=jnp.zeros(B, jnp.int32)))
    info = dict(p_dmg=jnp.array([5., 0, 0, 0]), p_hp=jnp.array([20., 18, 20, 20]), p_kills=jnp.array([1, 0, 0, 0]), p_loot=jnp.array([False, True, False, False]),
                p_dead=jnp.array([False, False, True, False]), escaped=jnp.array([False, False, False, False]), done=jnp.array([False, False, True, True]), round_len=jnp.zeros(B))
    r, ev = pp.player_reward(pre, info, None)
    np.testing.assert_allclose(np.asarray(r), [.04 * 5 + 1, -(.06 + .03) * 2, -15, -3], atol=1e-5)   # kill+damage, hit while looted, death, timeout without loot

def test_overridden_marks_rule_heads_only():
    from train import ppo_player as pp
    from tests.test_player import CFG, mk
    cfg = CFG._replace(player_learn=True, player_fix=True)
    a = jnp.array([0, 0, 0, 0], jnp.int32)
    far = mk(cfg, echoes=[(30.5, 64., 30.5)]); assert not np.asarray(pp.overridden(far, cfg, a)).any()          # nobody near, not stuck: the net's action runs as sampled
    near = mk(cfg, echoes=[(6.5, 64., 5.5)]); o = np.asarray(pp.overridden(near, cfg, a)); assert o[2] and not o[[0, 1, 3]].any()   # in reach + cooldown up: fight-back rule owns the verb head only
    assert not np.asarray(pp.overridden(near, cfg._replace(player_nn_v2=True), a)).any()                      # v2: the net alone acts
    # masked heads give exactly zero policy gradient
    p = player.init_policy(jax.random.PRNGKey(0)); x = jax.random.normal(jax.random.PRNGKey(1), (3, player.PO)); ac = jnp.zeros((3, 4), jnp.int32)
    hm = jnp.array([[1., 1, 1, 1], [0, 0, 0, 0], [0, 1, 0, 1]])
    g = jax.grad(lambda q: (hm * pp._lph(pm.head_logits(q, x), ac)).sum(-1)[1])(p)
    assert all(float(jnp.abs(l).max()) == 0 for l in jax.tree_util.tree_leaves(g))
