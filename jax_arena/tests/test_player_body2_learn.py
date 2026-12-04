"""Learned body2 player (ppl2): obs v3, 5th head, ppl1-equivalent start, 5-head masks, mixed pool."""
import numpy as np, jax, jax.numpy as jnp
from jax_arena import player as P, pool as pm, preal
from tests.test_player import CFG as C0, mk
from tests.test_player_body2 import mk2

CFG = C0._replace(player_body2=True, player_learn=True, player_fix=True, player_route=False)

def test_obs_v3_shape_and_masked_fields():
    s = mk2(CFG, echoes=[(5.5, 64., 8.5)]); o = P.obs(s, CFG)
    assert o.shape == (P.obs_dim(CFG),) == (P.PO + P.NB,) and np.isfinite(np.asarray(o)).all()
    f = np.asarray(P.body_feats(s, CFG)); assert f.shape == (P.NB,) and f[2] == .5 and f[5] == 1. and f[0] == 0       # 1 apple / 2, stamina full, shield down
    assert abs(f[9 + 2] - 1.) < 1e-5 and f[9 + 1] == -1.                                                              # Echo in front of the player (+z look) and looking away from... facing = -(dn . look): Echo yaw 0 looks +z, i.e. away from us
    assert not np.asarray(P.body_feats(mk2(CFG), CFG)[9:]).any()                                                       # no Echo: zeros
    assert P.obs_dim(C0) == P.PO and P.obs_dim(C0._replace(player_nn_v2=True, player_body2=True)) == P.PO2 + P.NB

def test_widen_starts_as_the_four_head_policy():
    q = P.init_policy(jax.random.PRNGKey(3)); w = P.widen(q, P.PO + P.NB, True)
    assert w["w0"].shape[0] == P.PO + P.NB and w["wo"].shape[-1] == sum(P.NACT2) and not np.asarray(w["w0"][P.PO:]).any()
    o = jax.random.normal(jax.random.PRNGKey(1), (6, P.PO)); o3 = jnp.concatenate([o, jax.random.normal(jax.random.PRNGKey(2), (6, P.NB))], -1)
    l4, l5 = pm.head_logits(q, o), pm.head_logits(w, o3)
    assert len(l4) == 4 and len(l5) == 5
    for a, b in zip(l4, l5[:4]): np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6)                   # old heads identical whatever the new features say
    pr = np.asarray(jax.nn.softmax(l5[4])); assert (pr[:, 0] > .98).all()                                              # new head near-never fires
    assert P.widen(w, P.PO + P.NB, True)["wo"].shape == w["wo"].shape                                                  # idempotent
    a, lp = pm.sample(l5, jax.random.PRNGKey(0)); assert a.shape == (6, 5) and lp.shape == (6,)

def test_hold_and_held_are_five_wide():
    s = mk2(CFG); a = jnp.array([3, 1, 0, 1, P.BODY_BLOCK], jnp.int32)
    t = preal.hold(s, a); assert np.array_equal(np.asarray(preal.held(t, 5)), np.asarray(a)) and np.array_equal(np.asarray(preal.held(t)), np.asarray(a[:4]))
    hb = preal.hold_h(jnp.zeros((3, P.PH)), jnp.tile(a, (3, 1))); assert (np.asarray(hb[:, preal.O_BODY]) == P.BODY_BLOCK).all() and preal.O_BODY > pm.O_POOL

def test_overridden_five_heads_and_sticky_eat():
    from train import ppo_player as pp
    a = jnp.zeros(5, jnp.int32); far = mk2(CFG, echoes=[(30.5, 64., 30.5)])
    o = np.asarray(pp.overridden(far, CFG, a)); assert o.shape == (5,) and not o.any()
    eat = far._replace(players=far.players._replace(b2=far.players.b2.at[0, P.B_EAT].set(8.)))                          # mid-eat: the env keeps EAT, the sampled a[4] was not the cause
    o = np.asarray(pp.overridden(eat, CFG, a)); assert o[4] and not o[:4].any()
    assert not np.asarray(pp.overridden(eat, CFG, a.at[4].set(P.BODY_EAT)))[4]                                         # net chose EAT: no override
    near = mk2(CFG, echoes=[(6.5, 64., 5.5)]); o = np.asarray(pp.overridden(near, CFG, a)); assert o[2] and not o[[0, 1, 3, 4]].any()
    p = P.widen(P.init_policy(jax.random.PRNGKey(0)), P.PO + P.NB); x = jax.random.normal(jax.random.PRNGKey(1), (3, P.PO + P.NB)); ac = jnp.zeros((3, 5), jnp.int32)
    hm = jnp.array([[1., 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 1, 0, 1, 0]])
    g = jax.grad(lambda q: (hm * pp._lph(pm.head_logits(q, x), ac)).sum(-1)[1])(p)
    assert all(float(jnp.abs(l).max()) == 0 for l in jax.tree_util.tree_leaves(g))                                     # masked row: zero gradient incl. the body head

def test_pool_context_mixes_generations(tmp_path):
    Pl = pm.Pool(str(tmp_path)); Pl.save(P.init_policy(jax.random.PRNGKey(0))); Pl.save(P.widen(P.init_policy(jax.random.PRNGKey(1)), P.PO + P.NB))
    ctx, names = Pl.context(frac=.5, pmax=2); assert len(names) == 1 and ctx["stack"]["w0"].shape == (3, P.PO + P.NB, P.PH) and ctx["stack"]["wo"].shape[-1] == sum(P.NACT2)
    ls = jax.vmap(pm.head_logits, (0, None))(ctx["stack"], jnp.zeros((4, P.PO + P.NB))); assert len(ls) == 5 and ls[4].shape == (3, 4, P.NBODY)

def test_pool_context_filters_incompatible_for_cfg(tmp_path):
    from jax_arena.state import Cfg
    Pl = pm.Pool(str(tmp_path)); Pl.save(P.init_policy(jax.random.PRNGKey(0))); Pl.save(P.widen(P.init_policy(jax.random.PRNGKey(1)), P.PO + P.NB))   # newest = body2
    cfg = Cfg(player_learn=True)
    ctx, names = Pl.context(frac=.5, pmax=2, cfg=cfg)       # non-body2 cfg: the body2 snapshot is dropped, no 5th head / wider obs
    assert names == [] and ctx["stack"]["w0"].shape[1] == P.obs_dim(cfg) and ctx["stack"]["wo"].shape[-1] == sum(P.NACT)
    ctx, names = Pl.context(frac=.5, pmax=2, cfg=cfg._replace(player_body2=True)); assert len(names) == 1 and ctx["stack"]["wo"].shape[-1] == sum(P.NACT2)
