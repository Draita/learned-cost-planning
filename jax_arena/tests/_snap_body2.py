"""Fixed rollout used by test_player_body2 (default path must stay bit-identical)."""
import numpy as np, jax, jax.numpy as jnp
from jax_arena import env, player as P, consts as C
from tests.test_player import CFG, mk

def roll(cfg, n=80):
    s = mk(cfg, echoes=[(7.5, 64., 5.5), (5.5, 64., 8.5)])
    ec = s.echoes; k = jnp.zeros(C.E, jnp.int32) + C.K["attack"]
    s = s._replace(echoes=ec._replace(act_kind=jnp.where(ec.alive, k, -1), act_tgt=jnp.where(ec.alive[:, None], s.players.pos[0], ec.act_tgt), next_decide=ec.next_decide + 10 ** 6))
    pr = P.init_policy(jax.random.PRNGKey(1)); f = jax.jit(lambda s, k: env._tick(s, cfg, pr, k)); out = []
    for i in range(n):
        s = f(s, jax.random.PRNGKey(i))
        out.append(np.concatenate([np.asarray(s.players.pos[0]), np.asarray(s.players.hp), np.asarray(s.echoes.pos).ravel(), np.asarray(s.echoes.hp), np.asarray(s.players.h[0])]))
    return np.stack(out).astype(np.float32)

if __name__ == "__main__":
    import os; r = roll(CFG); np.save(os.path.join(os.path.dirname(__file__), "data", "player_body2_default.npy"), r); print(r.shape, r[-1, 3], r[:, 3].min())
