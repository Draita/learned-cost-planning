"""R8 strong credit for the whole team (assist-style): the kill is worth more the more distinct Echoes contributed damage this round, plus a fort-breach bonus.
Terms: baseline + kill*1.0*n_contributors (dealt_e>0 over the round incl. this window) + 2*fort_breached. A kill by 1 Echo = 6, by 4 Echoes = 9."""
import jax.numpy as jnp
TIME = .004
def reward(st, info, cfg):
    f = jnp.float32; ed = info["echo_death"].astype(f).sum(-1); k = info["kill"].astype(f)
    nc = ((st.metrics.dealt_e + info["dealt_e"]) > 0).sum(-1).astype(f)
    return .05 * info["dealt_win"] + 5. * k - ed + k * 3.0 * nc + 2. * info["fort_breached"].astype(f)
