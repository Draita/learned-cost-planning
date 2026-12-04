"""Player opponent pool for Echo training (run-mappo.ps1 poolFrac / PFSP, vectorised). Needs Cfg.player_learn (held-action player, preal.py).
Pool dir: p-NNNN.npz snapshots (player.save_params format, so BC player_d2.npz / player_nn_v2 files drop in) + table.json {name: [rounds, hunter_kills]}.
  * the newest snapshot is the "learning player" (index 0 of the stack, drawn with prob 1 - poolFrac);
  * the other snapshots are drawn with PFSP weight (1 - k)^2 (k = smoothed share of rounds the hunters killed that snapshot), 90% weighted + 10% uniform (run-mappo.ps1);
  * a world draws its opponent at every round start (slot O_POOL of Players.h); all stacked params are evaluated and the world's own is selected (jit-safe, no per-world gather of weights).
Stack size is fixed (PMAX + 1) so the jitted rollout never recompiles when the pool grows (missing slots repeat the latest with probability 0)."""
import json, os, re
import numpy as np, jax, jax.numpy as jnp
from . import player, preal, consts as C

O_POOL = preal.O_AWARE + C.E            # Players.h slot: this round's opponent index
PMAX = 8

def head_logits(params, o):
    h = jnp.zeros(o.shape[:-1] + (params["wh"].shape[0],), o.dtype); return player.logits(params, o, h)[0]

def sample(ls, key):
    """4 (5 with the body2 head) head logits (any batch shape) -> (action i32[..., 4 or 5], logp [...] summed over the heads)."""
    ks = jax.random.split(key, len(ls))
    a = jnp.stack([jax.random.categorical(k, l) for k, l in zip(ks, ls)], -1).astype(jnp.int32)
    lp = sum(jnp.take_along_axis(jax.nn.log_softmax(l), a[..., i:i + 1], -1)[..., 0] for i, l in enumerate(ls))
    return a, lp

def logp_ent(ls, a):
    lp = sum(jnp.take_along_axis(jax.nn.log_softmax(l), a[..., i:i + 1], -1)[..., 0] for i, l in enumerate(ls))
    ent = sum(-(jax.nn.softmax(l) * jax.nn.log_softmax(l)).sum(-1) for l in ls)
    return lp, ent

def kl_ref(ls, ref_ls):
    """KL(ref || pi) summed over the heads: the BC reference stays the 'human' anchor."""
    return sum((jax.nn.softmax(r) * (jax.nn.log_softmax(r) - jax.nn.log_softmax(l))).sum(-1) for l, r in zip(ls, ref_ls))

class Pool:
    def __init__(self, path):
        self.path = path; os.makedirs(path, exist_ok=True)
        self.t = json.load(open(self.table_f)) if os.path.exists(self.table_f) else {}
    @property
    def table_f(self): return os.path.join(self.path, "table.json")
    def names(self): return sorted(n for n in os.listdir(self.path) if re.fullmatch(r"p-\d+\.npz", n))
    def save(self, params, tag=None):
        n = self.names(); tag = tag if tag is not None else (int(n[-1][2:-4]) + 1 if n else 0); name = f"p-{tag:04d}.npz"
        player.save_params(params, os.path.join(self.path, name)); self.t.setdefault(name, [0, 0]); self._flush(); return name
    def _flush(self):
        tmp = self.table_f + ".tmp"; json.dump(self.t, open(tmp, "w")); os.replace(tmp, self.table_f)
    def load(self, name): return player.load_params(os.path.join(self.path, name))
    def weights(self, names):
        """PFSP probabilities over `names`: 90% (1 - k)^2 weighted + 10% uniform, k = (kills + 1) / (rounds + 2)."""
        k = np.array([(self.t.get(n, [0, 0])[1] + 1) / (self.t.get(n, [0, 0])[0] + 2) for n in names]); w = (1 - k) ** 2
        return .9 * w / w.sum() + .1 / len(names)
    def update(self, names, idx, done, kill):
        """Fold one rollout into the table. idx[T,B] stack index per world step (0 = latest, 1+j = pool slot j of `names`), done[T,B], kill[T,B] hunter killed the player."""
        idx, done, kill = (np.asarray(x) for x in (idx, done, kill))
        for j, n in enumerate(names):
            m = (idx == j + 1) & done.astype(bool)
            r = self.t.setdefault(n, [0, 0]); r[0] += int(m.sum()); r[1] += int((m & (kill > 0)).sum())
        self._flush()
    def compatible(self, name, cfg):
        """Snapshot fits cfg: obs no wider than player.obs_dim(cfg) and no 5th (body2) head unless cfg.player_body2 (older/narrower ones are widened)."""
        z = np.load(os.path.join(self.path, name)); return z["w0"].shape[0] <= player.obs_dim(cfg) and (cfg.player_body2 or z["wo"].shape[-1] == sum(player.NACT))
    def context(self, latest=None, pmax=PMAX, frac=.2, po=None, body2=None, cfg=None):
        """-> (ctx pytree for pdecide, names of pool slots). `latest` = params of the learning player (default: newest snapshot); pool slots = older snapshots (newest first).
        cfg: drop snapshots this cfg cannot run (e.g. body2 5-head / wider-obs ones on a non-body2 cfg) and pad the rest to cfg's obs width / head count."""
        n = self.names()
        if cfg is not None: n = [x for x in n if self.compatible(x, cfg)]; po = po or player.obs_dim(cfg); body2 = cfg.player_body2 if body2 is None else body2
        if latest is None:
            if not n: raise ValueError(f"empty pool {self.path}")
            latest = self.load(n[-1]); n = n[:-1]
        pool = n[::-1][:pmax]; ps = [self.load(x) for x in pool]
        pr = np.zeros(pmax, np.float32)
        if pool: pr[:len(pool)] = self.weights(pool)
        ps += [latest] * (pmax - len(ps))
        po = po or max(x["w0"].shape[0] for x in [latest] + ps); body2 = any(x["wo"].shape[-1] > sum(player.NACT) for x in [latest] + ps) if body2 is None else body2
        latest, ps = player.widen(latest, po, body2), [player.widen(x, po, body2) for x in ps]       # mixed generations (4-head PO nets next to body2 nets): old ones are padded to the widest layout, behaviour unchanged
        stack = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), latest, *ps)
        return dict(stack=stack, probs=jnp.asarray(pr), frac=jnp.float32(frac if pool else 0.)), pool

def make_pdecide(cfg):
    """pdecide(state_batched, ctx, key) -> (state with every world's action held for this env step, aux dict(idx i32[B]))."""
    from . import env
    def pdecide(st, ctx, key):
        B = st.clock.shape[0]; k1, k2, k3, k4 = jax.random.split(key, 4)
        o, st = jax.vmap(preal.percept, (env.SA, None, 0), out_axes=(0, env.SA))(st, cfg, jax.random.split(k1, B))
        h = st.players.h; P1 = ctx["stack"]["w0"].shape[0]
        draw = jnp.where(jax.random.uniform(k2, (B,)) < ctx["frac"], 1 + jax.random.categorical(k3, jnp.log(ctx["probs"] + 1e-12), shape=(B,)), 0)
        idx = jnp.where(st.clock == st.round_start, draw, h[:, 0, O_POOL].astype(jnp.int32))
        ls = jax.vmap(head_logits, (0, None))(ctx["stack"], o)                       # each [P1, B, n]
        ls = [jnp.take_along_axis(l, idx[None, :, None], 0)[0] for l in ls]
        a, _ = sample(ls, k4)
        h = h.at[:, 0].set(preal.hold_h(h[:, 0], a)).at[:, 0, O_POOL].set(idx.astype(h.dtype))
        return st._replace(players=st.players._replace(h=h)), idx
    return pdecide
