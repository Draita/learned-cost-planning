"""R5 strong encirclement / cut-off: baseline + per-step bonus for angular spread of Echoes around the player (cuts escape directions), only when >=2 Echoes within 16 blocks.
Terms: baseline + .02*spread (spread = 1-|mean unit bearing|, 0 clumped, ->1 surrounding). Caps: spread only counts while the player is seen by >=1 Echo (no free farming)."""
import jax.numpy as jnp
TIME = .004
def reward(st, info, cfg):
    f = jnp.float32; ed = info["echo_death"].astype(f).sum(-1)
    d = st.echoes.pos[..., [0, 2]] - st.players.pos[:, :1, [0, 2]]; r = jnp.linalg.norm(d, axis=-1)
    m = st.echoes.alive & (r < 16) & (r > 1e-3); n = m.sum(-1); u = jnp.where(m[..., None], d / jnp.maximum(r, 1e-3)[..., None], 0.)
    spread = 1 - jnp.linalg.norm(u.sum(1), axis=-1) / jnp.maximum(n, 1)
    sh = .12 * spread * (n >= 2) * info["player_seen"]
    return .05 * info["dealt_win"] + 5. * info["kill"].astype(f) - ed + sh
