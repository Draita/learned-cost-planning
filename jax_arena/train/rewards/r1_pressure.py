"""R1 coordinated pressure: baseline + damage multiplier when several distinct Echoes hit in the same window (n_dealers) + per-step bonus while >=2 Echoes are within 8 blocks (convergence).
Terms: .05*dealt*(1+.5*(n_dealers-1)), kill 5, death -1, .01*[>=2 near]. Teaches: engage together instead of one at a time."""
import jax.numpy as jnp
TIME = .004
def reward(st, info, cfg):
    f = jnp.float32; ed = info["echo_death"].astype(f).sum(-1); nd = info["n_dealers"].astype(f)
    near = ((info["dist"] < 8) & info["alive"]).sum(-1) >= 2
    return .05 * info["dealt_win"] * (1 + .5 * jnp.maximum(nd - 1, 0)) + 5. * info["kill"].astype(f) - ed + .01 * near.astype(f)
