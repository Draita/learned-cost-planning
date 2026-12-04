"""obs.logits with extend_net: autodiff gradient of log pi(a) must equal the finite-difference derivative of the sampled function (no stop_gradient on the old-mass term)."""
import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C, obs as O

def _setup(kb):
    base = O.init_net(jax.random.PRNGKey(1), version=2, hidden=8); p = O.extend_net(base, kb)
    l0 = p["layers"][0]; w = l0["w"].at[:, -C.EXT:].set(jax.random.normal(jax.random.PRNGKey(2), (8, C.EXT)) * .3)
    p["layers"] = [{"w": w, "b": l0["b"]}] + list(p["layers"][1:])
    r = np.random.default_rng(0)
    S = jnp.asarray(r.normal(size=C.SN + C.EXT_S), jnp.float32) * .5; x = jnp.asarray(r.normal(size=(C.MC, C.XN)), jnp.float32)
    kind = jnp.asarray(np.concatenate([r.integers(0, C.NK, C.MC - 3), C.NK + np.arange(3)]), jnp.int32)
    return p, S, x, kind, jnp.zeros((C.MC, C.COMMIT), jnp.float32), jnp.ones(C.MC, bool)

def test_ext_grad_matches_fd():
    for kb in (-3., -.5):
        p, S, x, kind, cm, mask = _setup(kb)
        lp = lambda q, a: jax.nn.log_softmax(O.logits(q, S, x, kind, cm, mask, jnp.zeros(0))[0])[a]
        d = jax.tree_util.tree_map(lambda t: jax.random.normal(jax.random.PRNGKey(7), t.shape) * .01, p)
        for a in (0, C.MC - 1):                                   # an old and a new-kind action
            g = jax.grad(lp)(p, a); e = 1e-2
            fd = (lp(jax.tree_util.tree_map(lambda t, v: t + e * v, p, d), a) - lp(jax.tree_util.tree_map(lambda t, v: t - e * v, p, d), a)) / (2 * e)
            ad = sum(float((gg * v).sum()) for gg, v in zip(jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(d)))
            assert abs(float(fd) - ad) < 2e-3 + 2e-2 * abs(ad), (kb, a, float(fd), ad)

def test_ext_grad_all_masked_old_finite():
    p, S, x, kind, cm, _ = _setup(-3.)
    mask = kind >= C.NK
    g = jax.grad(lambda q: jnp.where(mask, O.logits(q, S, x, kind, cm, mask, jnp.zeros(0))[0], 0.).sum())(p)
    assert all(bool(jnp.isfinite(t).all()) for t in jax.tree_util.tree_leaves(g))
