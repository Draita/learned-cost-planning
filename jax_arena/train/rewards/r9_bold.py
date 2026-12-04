"""R9 bold combo (R6 with death -0.25, time .002: less cautious): damage multiplier 1+1.5*(n_dealers-1), kill credit 5 + 2*n_contributors, per-step convergence .04*[>=2 near 8 blocks] + .06*spread*[>=2 within 16 and seen]. Death -1."""
import jax.numpy as jnp
TIME = .002
def reward(st, info, cfg):
    f = jnp.float32; ed = info["echo_death"].astype(f).sum(-1); k = info["kill"].astype(f); nd = info["n_dealers"].astype(f)
    near = ((info["dist"] < 8) & info["alive"]).sum(-1) >= 2
    d = st.echoes.pos[..., [0, 2]] - st.players.pos[:, :1, [0, 2]]; r = jnp.linalg.norm(d, axis=-1)
    m = st.echoes.alive & (r < 16) & (r > 1e-3); n = m.sum(-1); u = jnp.where(m[..., None], d / jnp.maximum(r, 1e-3)[..., None], 0.)
    spread = 1 - jnp.linalg.norm(u.sum(1), axis=-1) / jnp.maximum(n, 1)
    nc = ((st.metrics.dealt_e + info["dealt_e"]) > 0).sum(-1).astype(f)
    return .05 * info["dealt_win"] * (1 + 1.5 * jnp.maximum(nd - 1, 0)) + 5. * k + 2. * k * nc - .25 * ed + .04 * near.astype(f) + .06 * spread * (n >= 2) * info["player_seen"]
