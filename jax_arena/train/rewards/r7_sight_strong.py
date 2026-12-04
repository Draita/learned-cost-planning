"""R7 strong shared tracking: baseline + bonus when >=2 Echoes see the player in the same window (one holds sight, others converge on shared info) and a penalty for clumping (>=2 Echoes within 2 blocks of each other near the player).
Terms: baseline + .015*[n_seeing>=2] - .01*[clump]."""
import jax.numpy as jnp
TIME = .004
def reward(st, info, cfg):
    f = jnp.float32; ed = info["echo_death"].astype(f).sum(-1)
    p = st.echoes.pos; al = st.echoes.alive; d = jnp.linalg.norm(p[:, :, None] - p[:, None], axis=-1) + jnp.eye(p.shape[1]) * 99
    close = (d < 2) & al[:, :, None] & al[:, None]
    clump = close.any(-1).any(-1) & ((info["dist"] < 12) & al).any(-1)
    return .05 * info["dealt_win"] + 5. * info["kill"].astype(f) - ed + .06 * (info["n_seeing"] >= 2).astype(f) - .04 * clump.astype(f)
