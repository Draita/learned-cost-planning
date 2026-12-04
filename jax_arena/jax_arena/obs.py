"""MAPPO actor side in JAX: Obs.build, MappoGlue.critic, Commit, Net input transform / MLP / GRU, weights json (Java Net.parse format).
Exact ports of core goap/mappo/{Obs,Net,Commit,Runner}.java and arena MappoGlue.java; matches tools/mappo/net.py."""
import json
import numpy as np
import jax, jax.numpy as jnp
from . import consts as C

CAP, GAP = 60.0, 20 * 30          # Commit.CAP, Commit.GAP
NEVER = -2 ** 30                  # Echoes.c_last "never"
_fl = lambda: jnp.result_type(float)


# ---------------------------------------------------------------- Obs.build
def obs_s_raw(hp_frac, pos, clock, seen_valid, seen_pos, seen_look, seen_age_ticks, m_pos, m_hp, m_strike, m_n):
    """f32[37]. Mates = the first m_n rows of m_pos[MATES,3]/m_hp/m_strike; they are sorted by horizontal distance to pos (stable)."""
    fl = jnp.result_type(pos, float)
    pos, seen_pos, seen_look, m_pos = (jnp.asarray(a, fl) for a in (pos, seen_pos, seen_look, m_pos))
    seen = jnp.asarray(seen_valid, bool) & ~jnp.isnan(seen_pos[0])
    s = jnp.zeros(C.SN, fl).at[0].set(hp_frac)
    age = jnp.asarray(seen_age_ticks).astype(fl)
    s = s.at[2].set(jnp.where(seen, jnp.minimum(60., age / 20.), 60.))
    pz = jnp.where(seen, seen_pos, 0.)
    dx, dz = pos[0] - pz[0], pos[2] - pz[2]
    d = jnp.hypot(dx, dz)
    lk = jnp.where(jnp.isnan(seen_look), 0., seen_look)
    ln = jnp.hypot(lk[0], lk[2])
    ok = seen & (d > 1e-6) & (ln > 1e-6)
    sd = jnp.where(ok, d * ln, 1.)
    s = s.at[1].set(seen.astype(fl)).at[3].set(jnp.where(seen, dx, 0.)).at[4].set(jnp.where(seen, dz, 0.)).at[5].set(jnp.where(seen, d, 0.))
    s = s.at[6].set(jnp.where(ok, (dx * lk[0] + dz * lk[2]) / sd, 0.)).at[7].set(jnp.where(ok, (lk[0] * dz - lk[2] * dx) / sd, 0.))
    n = jnp.asarray(m_n)
    valid = jnp.arange(m_pos.shape[0]) < n
    order = jnp.argsort(jnp.where(valid, jnp.hypot(m_pos[:, 0] - pos[0], m_pos[:, 2] - pos[2]), jnp.inf))   # stable
    mp, mh, ms = m_pos[order][:4], jnp.asarray(m_hp, fl)[order][:4], jnp.asarray(m_strike, fl)[order][:4]
    pres = (jnp.arange(4) < n).astype(fl)
    rel = mp - pos
    rows = jnp.stack([pres, rel[:, 0], rel[:, 2], jnp.where(seen, mp[:, 0] - pz[0], 0.), jnp.where(seen, mp[:, 2] - pz[2], 0.), mh,
                      jnp.where(ms < 0, -1., jnp.maximum(0., ms - clock) / 20.)], 1) * pres[:, None]
    return s.at[8].set(n.astype(fl)).at[9:37].set(rows.reshape(-1))


def obs_s(state, cfg, e):
    """Actor observation of Echo e from its Echoes knowledge (Obs.build); mates = known and alive."""
    ec = state.echoes
    valid = ec.mate_known[e] & ec.alive & (jnp.arange(C.E) != e)
    key = jnp.where(valid, jnp.hypot(ec.pos[:, 0] - ec.pos[e, 0], ec.pos[:, 2] - ec.pos[e, 2]), jnp.inf)
    order = jnp.argsort(key)[:C.MATES]
    S = obs_s_raw(ec.hp[e] / cfg.e_health, ec.pos[e], state.clock, ec.seen_tick[e] >= 0, ec.seen_pos[e], ec.seen_look[e],
                  state.clock - ec.seen_tick[e], ec.pos[order], ec.hp[order] / cfg.e_health, ec.strike_at[order], valid.sum())
    return jnp.concatenate([S, obs_ext(state, cfg, e).astype(S.dtype)]) if getattr(cfg, "obs_ext", False) else S


def obs_ext(state, cfg, e):
    """f32[EXT_S] (Cfg.obs_ext): [player seen now, player hp / max, closing speed, lateral speed (b/s, player velocity relative to this Echo's, along / across Echo -> player), swing cooldown / SWING].
    Only what a sighting this very step shows: all zeros unless Echo e currently sees the player (seen_direct and a sighting < 2 perceive periods old). Mates' relative position / hp are already in S[9:37]."""
    from . import player as P
    ec, p = state.echoes, state.players
    fl = jnp.result_type(ec.pos, float)
    now = ec.seen_direct[e] & (ec.seen_tick[e] >= 0) & (state.clock - ec.seen_tick[e] <= 2 * cfg.perceive_every) & ~(p.dead[0] | p.escaped[0])
    d = (p.pos[0] - ec.pos[e]).astype(fl); dn = jnp.hypot(d[0], d[2]); u = jnp.where(dn > 1e-6, jnp.stack([d[0], d[2]]) / jnp.maximum(dn, 1e-6), jnp.zeros(2, fl))
    rv = (p.vel[0] - ec.vel[e]).astype(fl)[jnp.array([0, 2])] * C.TPS
    f = jnp.stack([jnp.ones((), fl), p.hp[0].astype(fl) / cfg.player_health, -(rv @ u), u[0] * rv[1] - u[1] * rv[0], p.swing_cd[0].astype(fl) / P.SWING])
    return jnp.where(now, f, 0.)


# ---------------------------------------------------------------- critic (MappoGlue.critic)
def critic(state, cfg):
    """f32[48]: 8 live Echoes nearest the true player x (present, hunting, dx, dz, hp), player (hp, vx*20, vz*20, look x, z, alive), round tick/3000, live/6."""
    ec, p = state.echoes, state.players
    fl = _fl()
    pp = p.pos[0].astype(fl)
    live = ec.alive
    order = jnp.argsort(jnp.where(live, jnp.hypot(ec.pos[:, 0] - pp[0], ec.pos[:, 2] - pp[2]), jnp.inf))
    o8 = jnp.concatenate([order, jnp.zeros(max(0, 8 - C.E), order.dtype)])[:8]
    pres = (jnp.arange(8) < live.sum()).astype(fl) * (jnp.arange(8) < C.E)
    ps = ec.pos[o8].astype(fl)
    rows = jnp.stack([pres, pres, ps[:, 0] - pp[0], ps[:, 2] - pp[2], ec.hp[o8] / cfg.e_health], 1) * pres[:, None]
    yaw = p.yaw[0].astype(fl)
    tail = jnp.stack([p.hp[0] / cfg.player_health, p.vel[0, 0] * 20, p.vel[0, 2] * 20, -jnp.sin(yaw), jnp.cos(yaw), 1. - p.dead[0],
                      (state.clock - state.round_start) / 3000., live.sum() / 6.]).astype(fl)
    return jnp.concatenate([rows.reshape(-1), tail])


# ---------------------------------------------------------------- Commit
def _eff(ec, e, tick):
    """Commit state after the GAP reset that Commit.features/chose apply first: (kind, name, switched, last)."""
    kind, name, sw, last = ec.c_kind[e], ec.c_name[e], ec.c_switched[e], ec.c_last[e]
    r = (last > NEVER) & (tick - last > GAP)
    return jnp.where(r, -1, kind), jnp.where(r, -1, name), sw, jnp.where(r, NEVER, last)


def commit_feats(ec, e, tick, kind, idx):
    """f32[MC,3] (same kind as my last choice, same action, seconds since my last switch capped at 60) for candidates (kind, idx)."""
    ck, cn, sw, _ = _eff(ec, e, tick)
    sec = jnp.where(ck < 0, CAP, jnp.minimum(CAP, jnp.maximum(0, tick - sw) / 20.))
    f = jnp.float32
    return jnp.stack([(ck == kind).astype(f), (cn == kind * 64 + idx).astype(f), jnp.full(kind.shape, sec, f)], 1)


def commit_chose(ec, e, tick, kind, idx):
    """Record Echo e's choice (kind, idx scalars). A switch (different name, or no previous) restarts the clock."""
    ck, cn, sw, _ = _eff(ec, e, tick)
    name = kind * 64 + idx
    sw = jnp.where((ck < 0) | (cn != name), tick, sw)
    i32 = ec.c_kind.dtype
    return ec._replace(c_kind=ec.c_kind.at[e].set(jnp.asarray(kind, i32)), c_name=ec.c_name.at[e].set(jnp.asarray(name, i32)),
                       c_switched=ec.c_switched.at[e].set(jnp.asarray(sw, i32)), c_last=ec.c_last.at[e].set(jnp.asarray(tick, i32)))


# ---------------------------------------------------------------- Net
def t(v):
    """Net.t(Net.f(v)): float32 cast, signed log1p, NaN -> 0."""
    v = jnp.asarray(v).astype(jnp.float32).astype(_fl())
    return jnp.where(jnp.isnan(v), 0., jnp.sign(v) * jnp.log1p(jnp.abs(v)))


def actor_input(S, x, kind, commit, version, ext=False):
    """[MC, IN] (v1) or [MC, IN+3] (v2) or [MC, IN+3+EXT] (v2 + ext): t(S), t(x), NaN flags of x, kind one-hot, (v2) t(commit), (ext) t(S[SN:]) and the one-hot of the extra kinds (kind - NK).
    S may carry the EXT_S extension dims (Cfg.obs_ext) or not; a net without ext ignores them, a net with ext sees zeros when they are absent."""
    n = x.shape[0]
    cols = [jnp.broadcast_to(t(S[:C.SN]), (n, C.SN)), t(x), jnp.isnan(x).astype(_fl()), jax.nn.one_hot(kind, C.NK, dtype=_fl())]
    if version >= 2: cols.append(t(commit))
    if ext:
        se = t(S[C.SN:C.SN + C.EXT_S]) if S.shape[-1] >= C.SN + C.EXT_S else jnp.zeros(C.EXT_S, _fl())
        cols += [jnp.broadcast_to(se, (n, C.EXT_S)), jax.nn.one_hot(kind - C.NK, C.EXT_K, dtype=_fl())]
    return jnp.concatenate(cols, 1)


def init_net(key, version=1, hidden=64, gru=0):
    """Params as tools/mappo/net.py initialises: orthogonal(sqrt2) layers, last 0.01, GRU (state size `gru`, 0 = feed-forward) uniform +-1/sqrt(gru), wo = 0."""
    k = jax.random.split(key, 8)
    orth = lambda kk, shape, g: jax.nn.initializers.orthogonal(g)(kk, shape, _fl())
    z = lambda n: jnp.zeros(n, _fl())
    p = {"layers": [{"w": orth(k[0], (hidden, C.IN + (C.COMMIT if version >= 2 else 0)), 2 ** .5), "b": z(hidden)},
                    {"w": orth(k[1], (hidden, hidden), 2 ** .5), "b": z(hidden)},
                    {"w": orth(k[2], (1, hidden), .01), "b": z(1)}]}
    if gru:
        u = lambda kk, shape: jax.random.uniform(kk, shape, _fl(), -1 / gru ** .5, 1 / gru ** .5)
        p["gru"] = {"wih": u(k[3], (3 * gru, hidden)), "whh": u(k[4], (3 * gru, gru)), "bih": u(k[5], (3 * gru,)), "bhh": u(k[6], (3 * gru,))}
        p["wo"] = jnp.zeros((hidden, gru), _fl()); p["bo"] = z(hidden)
    return p


def version_of(params): return 2 if params["layers"][0]["w"].shape[1] >= C.IN + C.COMMIT else 1
def ext_of(params): return params["layers"][0]["w"].shape[1] == C.IN + C.COMMIT + C.EXT


def extend_net(params, bias=-9.0):
    """Structural extension of a v2 net for Cfg.obs_ext / Cfg.mate_actions: EXT zero columns appended to layer 0 (new inputs have no effect at the start) and a per-kind logit
    base logit `kbias` (one per extra kind) for the candidates of that kind (see logits: kbias + the part of the net's output that depends on the extension columns, zero at init).
    The old candidates' logits are unchanged exactly; every new candidate has logit `bias` (init only, learnable, default -9 here / -7 in the xact runs): ~e^bias of an average candidate,
    so the start policy equals the original up to ~1e-3 total variation. Not -inf: a zero-probability action gets no gradient and could never be learnt."""
    assert version_of(params) == 2 and not ext_of(params)
    p = dict(params); l0 = params["layers"][0]
    p["layers"] = [{"w": jnp.concatenate([l0["w"], jnp.zeros((l0["w"].shape[0], C.EXT), l0["w"].dtype)], 1), "b": l0["b"]}] + list(params["layers"][1:])
    p["kbias"] = jnp.full(C.EXT_K, bias, l0["w"].dtype)
    return p
def gru_size(params): return params["gru"]["bih"].shape[0] // 3 if "gru" in params else 0


def _gru(g, m, h):
    n = h.shape[0]
    gi, gh = g["wih"] @ m + g["bih"], g["whh"] @ h + g["bhh"]
    r, z = jax.nn.sigmoid(gi[:n] + gh[:n]), jax.nn.sigmoid(gi[n:2 * n] + gh[n:2 * n])
    c = jnp.tanh(gi[2 * n:] + r * gh[2 * n:])
    return (1 - z) * c + z * h


def _mlp(ls, a):
    for i, l in enumerate(ls):
        a = a @ l["w"].T + l["b"]
        if i < len(ls) - 1: a = jnp.tanh(a)
    return a[:, 0]


def logits(params, S, x, kind, commit, mask, h):
    """(logits[MC] with -inf on masked, h'). h = GRU state [G] (ignored and returned unchanged for feed-forward nets).
    Extension nets (extend_net): a candidate of an extra kind (kind >= NK) scores kbias[kind] + (net(inp) - net(inp with the extension columns zeroed)), i.e. its logit is
    exactly kbias while the extension weights are zero, whatever the original net outputs for an all-zero kind one-hot (which can be large)."""
    ls = params["layers"]
    ext = ext_of(params)
    inp = actor_input(S, x, kind, commit, version_of(params), ext)
    a = inp @ ls[0]["w"].T + ls[0]["b"]
    if "gru" in params:
        h1 = jnp.tanh(a)
        mf = mask.astype(h1.dtype)
        m = (h1 * mf[:, None]).sum(0) / jnp.maximum(mf.sum(), 1.)
        h = _gru(params["gru"], m, h)
        a = h1 + (params["wo"] @ h + params["bo"])
    else:
        a = jnp.tanh(a)
    for i, l in enumerate(ls[1:]):
        a = a @ l["w"].T + l["b"]
        if i < len(ls) - 2: a = jnp.tanh(a)
    z = a[:, 0]
    if ext and "kbias" in params:
        z0 = _mlp(ls, inp.at[:, -C.EXT:].set(0.))
        old = mask & (kind < C.NK)
        lse = jax.scipy.special.logsumexp(jnp.where(old, z, -jnp.inf))     # relative to the old candidates' mass, so e^kbias is a real probability scale. NO stop_gradient: autodiff must be the exact derivative of the sampled function (it would add a spurious ~P_new-sized push on the old logits)
        lse = jnp.where(jnp.isfinite(lse), lse, 0.)
        z = jnp.where(kind >= C.NK, params["kbias"][jnp.clip(kind - C.NK, 0, C.EXT_K - 1)] + lse + z - z0, z)
    return jnp.where(mask, z, -jnp.inf), h


def probs(params, S, x, kind, commit, mask, h):
    z, h = logits(params, S, x, kind, commit, mask, h)
    return jax.nn.softmax(z), h


# ---------------------------------------------------------------- json (Java Net.parse format)
def load_net_json(path):
    d = json.load(open(path))
    a = lambda v: jnp.asarray(np.array(v, np.float64), _fl())
    p = {"layers": [{"w": a(l["w"]), "b": a(l["b"])} for l in d["layers"]]}
    if "kbias" in d: p["kbias"] = a(d["kbias"])
    if "gru" in d:
        p["gru"] = {k: a(d["gru"][k]) for k in ("wih", "whh", "bih", "bhh")}
        p["wo"], p["bo"] = a(d["wo"]), a(d["bo"])
    return p


def save_net_json(params, path, k=3):
    f = lambda v: np.asarray(v, np.float64).tolist()
    d = {"layers": [{"w": f(l["w"]), "b": f(l["b"])} for l in params["layers"]], "k": k}
    if version_of(params) >= 2: d["obsVersion"] = 2
    if "kbias" in params: d["kbias"] = f(params["kbias"]); d["ext"] = True
    if "gru" in params:
        d["recurrent"] = True; d["hidden"] = int(params["layers"][0]["w"].shape[0])
        d["gru"] = {q: f(params["gru"][q]) for q in ("wih", "whh", "bih", "bhh")}; d["wo"] = f(params["wo"]); d["bo"] = f(params["bo"])
    json.dump(d, open(path + ".tmp", "w")); import os; os.replace(path + ".tmp", path)
