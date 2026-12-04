"""Env (spec 4.11, owner: lead): reset / observe / step for ONE world (vmap outside). One step = cfg.decide_every game ticks
(Arena.tick order, spec 5): player acts, perception, bodies + rocks. Echoes whose action ended get a Decision at the next step.
Echoes with < 2 candidates (no hunt) fall back to a scripted move (toward the last clue, else a patrol point near the nest),
standing in for the Java plan that runs without asking the policy. Reward = team-shared mappo.json terms."""
import types
import jax, jax.numpy as jnp
from . import activity as A, consts as C, world as W, blocks, flow, perception, echo_exec, player, spots, cands, obs, preal, extra as X, predictor as PR, director as D, memory as M, combat2
from .state import World, Echoes, Players, Rocks, Flow, Metrics, State, Decision

R_DMG, R_KILL, R_DEATH, R_TIME = .05, 5., -1., .004        # tools/mappo/mappo.json reward
NEVER = -2 ** 30
PATROL = 24.
FLOW_STEPS = 4                 # flow field refresh every 4 env steps (= 40 ticks) when step gets the unbatched step index t

def _f(): return jnp.zeros(()).dtype

# vmap axes: every State / World leaf is batched except the shared bank terrain world.base. Use as in_axes AND out_axes of every vmap of
# reset (in_axes (0, None, WA)) / observe / step / new_round, e.g. jax.vmap(env.step, (SA, None, ...), out_axes=(SA, 0, 0)).
WA = World(*(0,) * len(World._fields))._replace(base=None)
SA = State(*(0,) * len(State._fields))._replace(world=WA)

def _feet(w, cfg, x, z):
    i = jnp.clip(jnp.floor(x).astype(jnp.int32) - cfg.x0, 1, cfg.W - 2); k = jnp.clip(jnp.floor(z).astype(jnp.int32) - cfg.z0, 1, cfg.D - 2)
    return jnp.stack([i + cfg.x0 + .5, w.gh[i, k].astype(_f()), k + cfg.z0 + .5])

def _ok(w, cfg, p):
    c = W.bcell(p); return W.standable(w, cfg, c[0], c[1], c[2])

LAYOUT_SEP = 24.     # Java ArenaConfig.layoutSep

def _layout(w, cfg, key):
    """cfg.spawn_fix: Java layout "mixed" (Arena.place, layoutEachRound): per round one of ring (radius 3 round the nest) / groups (2-3 clusters, +-3 jitter) / scatter
    (every Echo alone) anywhere on the map, centres >= LAYOUT_SEP apart (relaxed with the tries), standable cells only; nest cell as fallback."""
    kk, kn, kc, kj = jax.random.split(key, 4); n = w.nest; E = C.E; TR = 48
    kind = jax.random.randint(kk, (), 0, 3); ng = jax.random.randint(kn, (), 2, 4)
    nc = _feet(w, cfg, n[0], n[2])
    cx = cfg.x0 + jax.random.uniform(kc, (E, TR)) * cfg.W; cz = cfg.z0 + jax.random.uniform(jax.random.fold_in(kc, 1), (E, TR)) * cfg.D
    cand = jax.vmap(jax.vmap(lambda x, z: _feet(w, cfg, x, z)))(cx, cz)                       # [E, TR, 3]
    okc = jax.vmap(jax.vmap(lambda p: _ok(w, cfg, p)))(cand)
    sep = LAYOUT_SEP * (1 - jnp.arange(TR) / 400.)                                             # Java relaxes 400 tries; TR tries here -> nearly constant
    cen = []
    for i in range(E):
        good = okc[i]
        for q in cen: good = good & (jnp.linalg.norm((cand[i, :, ::2] - q[::2]), axis=-1) >= sep)
        cen.append(jnp.where(good.any(), cand[i, jnp.argmax(good)], nc))
    cen = jnp.stack(cen)
    i = jnp.arange(E); ang = 2 * jnp.pi * i / E
    ring = jax.vmap(lambda x, z: _feet(w, cfg, x, z))(n[0] + 3 * jnp.cos(ang), n[2] + 3 * jnp.sin(ang))
    ring = jnp.where(jax.vmap(lambda p: _ok(w, cfg, p))(ring)[:, None], ring, nc)
    at = cen[jnp.where(kind == 1, i % ng, i)]
    jit = (jax.random.uniform(kj, (E, 2)) * 6 - 3)
    gr = jax.vmap(lambda p, j: _feet(w, cfg, p[0] + j[0], p[2] + j[1]))(at, jit)
    gr = jnp.where(jax.vmap(lambda p: _ok(w, cfg, p))(gr)[:, None], gr, at)
    return jnp.where(kind == 0, ring, jnp.where(kind == 1, gr, at))

def _spawn(w, cfg, key):
    """Echoes on a ring of radius 3-10 around the nest, the player spawn_dist away at the first standable of 8 random angles."""
    k1, k2, k3 = jax.random.split(key, 3); n = w.nest
    a = jax.random.uniform(k1, (C.E,)) * 2 * jnp.pi; r = 3 + 7 * jax.random.uniform(k2, (C.E,))
    ep = jax.vmap(lambda x, z: _feet(w, cfg, x, z))(n[0] + r * jnp.cos(a), n[2] + r * jnp.sin(a))
    ep = jnp.where(jax.vmap(lambda p: _ok(w, cfg, p))(ep)[:, None], ep, _feet(w, cfg, n[0], n[2]))
    if cfg.spawn_fix: ep = _layout(w, cfg, jax.random.fold_in(key, 91))
    pa = jax.random.uniform(k3) * 2 * jnp.pi + jnp.arange(8) * jnp.pi / 4
    pc = jax.vmap(lambda t: _feet(w, cfg, n[0] + cfg.spawn_dist * jnp.cos(t), n[2] + cfg.spawn_dist * jnp.sin(t)))(pa)
    good = jax.vmap(lambda p: _ok(w, cfg, p))(pc)
    pp = pc[jnp.argmax(good)]
    if (cfg.tfort_share > 0 or cfg.small_share > 0) and w.tfort is not None: pp = jnp.where(jnp.isnan(w.tfort[0]), pp, w.tfort)   # T-fortress map: start in its loot room
    return ep, pp

def _fresh(w, cfg, key, clock, rnd):
    f = _f(); E = C.E; nan3 = jnp.full((E, 3), jnp.nan, f); i32 = lambda v, n=E: jnp.full((n,), v, jnp.int32)
    ep, pp = _spawn(w, cfg, key)
    ec = Echoes(pos=ep, vel=jnp.zeros((E, 3), f), yaw=jnp.zeros(E, f), hp=jnp.full(E, cfg.e_health, f), alive=jnp.ones(E, bool),
                act_kind=i32(-1), act_tgt=nan3, act_idx=i32(0), act_t=i32(0), windup=i32(0), recover=i32(0), rock_cd=jnp.zeros(E, f),
                charges=i32(combat2.cmax(cfg) if cfg.echo_blasts else cfg.echo_charges), carried=i32(cfg.echo_blocks), brk_slot=i32(-1), next_decide=jnp.full(E, clock, jnp.int32),
                seen_pos=nan3, seen_look=nan3, seen_vel=jnp.zeros((E, 3), f), seen_tick=i32(-1), seen_direct=jnp.zeros(E, bool),
                heard_pos=nan3, heard_tick=i32(-1), mate_known=jnp.zeros((E, E), bool), strike_at=i32(-1),
                heard_sig=jnp.full((E, 12), jnp.nan, f), reply=jnp.full((E, 4), jnp.nan, f), reply_ready=jnp.zeros(E, bool),
                caller_dist=jnp.full(E, jnp.nan, f), visited=jnp.full((E, 8, 3), jnp.nan, f),
                c_kind=i32(-1), c_name=i32(-1), c_switched=i32(0), c_last=i32(NEVER), gru_h=jnp.zeros((E, cfg.gru), f),
                last_sig=i32(-2 ** 30) if cfg.sig_fix else None, stuck=i32(0) if cfg.replan_arrive else None,
                **(combat2.init(cfg, E) if cfg.echo_kb or cfg.echo_blasts else {}),
                **(A.fields(cfg, E, f) if cfg.activity else {}),
                hint_pos=nan3 if cfg.hint_mem else None, hint_tick=i32(-1) if cfg.hint_mem else None,
                **(dict(sight_run=i32(0), lv_until=i32(NEVER), lv_deep=jnp.zeros(E, bool), lv_tick=i32(NEVER), lv_pos=jnp.full((E, 4, 3), jnp.nan, f),
                        lv_p=jnp.zeros((E, 4), f), lv_dt=jnp.zeros((E, 4), jnp.int32)) if cfg.predictor else {}))
    d = w.nest - pp
    pl = Players(pos=pp[None], vel=jnp.zeros((1, 3), f), yaw=jnp.arctan2(-d[0], d[2])[None], hp=jnp.full(1, cfg.player_health, f),
                 dead=jnp.zeros(1, bool), escaped=jnp.zeros(1, bool), loot_t=i32(0, 1), sneak=jnp.zeros(1, bool), sprint=jnp.zeros(1, bool),
                 moving=jnp.zeros(1, bool), swung=jnp.zeros(1, bool), noise_t=i32(-10 ** 6, 1), blocks=i32(32, 1), swing_cd=i32(0, 1),
                 brk_slot=i32(-1, 1), h=jnp.zeros((1, player.PH), f), b2=player.body_init(cfg) if cfg.player_body2 else None,
                 bow=jnp.array([[cfg.bow_quiver, 0.]], f) if cfg.player_bow else None,
                 imm=jnp.array([-1., 0.], f) if cfg.player_iframes else None)
    z = jnp.zeros((), f); m1 = jnp.int32(-1)
    met = Metrics(dealt=z, taken=z, echo_deaths=jnp.int32(0), kills=jnp.int32(0), ttk=m1, first_detect=m1, breach_t=m1, escaped_t=m1, dealt_e=jnp.zeros(C.E, f))
    return ec, pl, met

def reset(key, cfg, world):
    """New world state from a bank map (World of one map)."""
    cfg.check(); k1, k2 = jax.random.split(key); f = _f()
    ec, pl, met = _fresh(world, cfg, k1, jnp.int32(0), 0)
    rk = Rocks(pos=jnp.zeros((C.NROCK, 3), f), vel=jnp.zeros((C.NROCK, 3), f), owner=jnp.full(C.NROCK, -1, jnp.int32), age=jnp.zeros(C.NROCK, jnp.int32))
    fl = flow.field(world, cfg, pl.pos[0])._replace(tick=jnp.int32(0))
    return State(world, ec, pl, rk, fl, met, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.array(False), k2, player.route_fields(world, cfg) if cfg.player_route or cfg.player_nn_v2 else None, X.init_scan() if cfg.exits else None, PR.init() if cfg.predictor else None, D.init(cfg) if cfg.director else None, M.init(cfg, jax.random.fold_in(k2, 77)) if M.on(cfg) else None)

def observe(state, cfg):
    """(Decision with leading axis E, need bool[E]). need = alive, idle and >= 2 candidates (else the scripted fallback runs in step)."""
    ids = jnp.arange(C.E); clock = state.clock
    def one(e):
        ctx = spots.planner_ctx(state, cfg, e)
        return cands.candidates(state.world, cfg, ctx, extra=X.extra(state, cfg, e, ctx))
    x, kind, idx, tgt, mask = jax.vmap(one)(ids)
    S = jax.vmap(lambda e: obs.obs_s(state, cfg, e))(ids)
    cm = jax.vmap(lambda e, k, i: obs.commit_feats(state.echoes, e, clock, k, i))(ids, kind, idx)
    cr = jnp.broadcast_to(obs.critic(state, cfg), (C.E, C.CN))
    ec = state.echoes
    need = ec.alive & (ec.next_decide <= clock) & (mask.sum(-1) >= 2)
    if cfg.director: need = need & ~D.hold(state)      # director job holders walk to their spot, no policy decision
    if cfg.activity: need = need & A.mode_is(ec, A.HUNT)   # Java asks HuntBrain only while the activity is HUNT (WITHDRAW / RECOVER / EXPLORE run idle())
    return Decision(S, x, kind, idx, tgt, mask, cm, cr), need

STAGE, FRONTIER = 10., 32.   # Territory press stage (s.at - esc*10); EchoBehaviour.choose FRONTIER = min(32, ROAM)

def pack_target(s, cfg, e, a):
    """Java non-hunt walk target for Echo e (a = random angle): Territory.step target = the freshest player fact of any alive Echo < CONTACT;
    its order puts free members at the stage (10 short of the player on the pack side, esc = centroid -> player). No sighting: Explore scout = FRONTIER around home."""
    ec = s.echoes; ok = ec.alive & (ec.seen_tick >= 0) & (s.clock - ec.seen_tick < spots.CONTACT) & jnp.isfinite(ec.seen_pos).all(-1)
    tp = ec.seen_pos[jnp.argmax(jnp.where(ok, ec.seen_tick, NEVER))]
    cen = (ec.pos * ec.alive[:, None]).sum(0) / jnp.maximum(ec.alive.sum(), 1)
    d = (tp - cen).at[1].set(0.); esc = d / jnp.maximum(jnp.linalg.norm(d), 1e-6)
    st = tp - esc * STAGE
    home = s.world.nest
    to = jnp.where(ok.any(), st, home + FRONTIER * jnp.array([jnp.cos(a), 0., jnp.sin(a)]))
    return _feet(s.world, cfg, to[0], to[2])

def _sel(c, a, b): return jax.tree_util.tree_map(lambda x, y: jnp.where(c, x, y), a, b)

def _choose(s, cfg, dec, need, choice, key):
    """Latch choices (policy for need, scripted fallback for idle Echoes without candidates)."""
    ec = s.echoes; idle = ec.alive & (ec.next_decide <= s.clock)
    ks = jax.random.split(key, C.E)
    hold = D.hold(s) if cfg.director else None
    if cfg.director: need = need & ~hold
    if cfg.activity: need = need & A.mode_is(ec, A.HUNT)
    for e in range(C.E):
        a = jax.random.uniform(ks[e]) * 2 * jnp.pi
        known = jnp.isfinite(s.echoes.seen_pos[e]).all()
        if cfg.contact_gate: known = known & (s.clock - jnp.maximum(s.echoes.seen_tick[e], s.echoes.heard_tick[e]) < spots.CONTACT)   # lapsed: back to the territory
        patrol = _feet(s.world, cfg, s.world.nest[0] + PATROL * jnp.cos(a) * jax.random.uniform(ks[e], minval=.3), s.world.nest[2] + PATROL * jnp.sin(a))
        if cfg.pack_fix: patrol = pack_target(s, cfg, e, a)
        fk = C.K["move/w"]
        if cfg.activity:      # only HUNT Echoes chase the clue; EXPLORE patrols, WITHDRAW runs away (activity.withdraw_target), RECOVER freezes (Java idle())
            md = s.echoes.act_mode[e]
            known = known & (md == A.HUNT)
        ftgt = jnp.where(known, s.echoes.seen_pos[e], patrol)
        if cfg.activity:
            ftgt = jnp.where(md == A.WITHDRAW, A.withdraw_target(s, cfg, e, lambda x, z: _feet(s.world, cfg, x, z)), jnp.where(md == A.RECOVER, s.echoes.pos[e], ftgt))
            fk = jnp.where(md == A.WITHDRAW, C.K["move/r"], jnp.where(md == A.RECOVER, C.K["freeze"], C.K["move/w"]))
        if cfg.director: ftgt = jnp.where(hold[e], s.dir.spot[e], ftgt)
        fb = types.SimpleNamespace(kind=jnp.atleast_1d(jnp.asarray(fk)), idx=jnp.zeros(1, jnp.int32), tgt=ftgt[None])
        c = choice[e]; de = types.SimpleNamespace(kind=dec.kind[e], idx=dec.idx[e], tgt=dec.tgt[e])
        sp = echo_exec.start(s, cfg, e, c, de)
        sp = sp._replace(echoes=obs.commit_chose(sp.echoes, e, s.clock, dec.kind[e, c], dec.idx[e, c]))
        sf = echo_exec.start(s, cfg, e, 0, fb)
        s = s._replace(echoes=_sel(need[e], sp.echoes, _sel(idle[e] & ~need[e], sf.echoes, s.echoes)))   # start() only touches echoes
    return s

def _unstick(s, cfg, a, d, ex):
    """Stuck memory in the (otherwise unused) player GRU state h[0:4] = (x, z, tick of snapshot, stuck_until). Every 20 game ticks: wants to walk (move < 8), nobody within 6 blocks,
    moved < 1 block -> stuck for 40 ticks: first half break the block ahead (verb 3), second half sidestep 90 degrees."""
    p = s.players; h = p.h[0]; pos = p.pos[0]; clock = s.clock.astype(jnp.float32)
    due = clock - h[2] >= 20
    moved = jnp.hypot(pos[0] - h[0], pos[2] - h[1])
    stuck = due & (h[2] > 0) & (a[0] < 8) & ~(ex & (d < 6.)) & (moved < 1.)
    until = jnp.where(stuck, clock + 40, h[3])
    hh = jnp.where(due, h.at[0].set(pos[0]).at[1].set(pos[2]).at[2].set(clock + 1.), h).at[3].set(until)
    act = (clock < until) & (a[0] < 8)
    half = clock < until - 20
    a2 = jnp.where(half, a.at[2].set(3), a.at[0].set((a[0] + 2) % 8))
    return jnp.where(act, a2, a), hh

def _tick(s, cfg, pparams, key):
    k1, k2, k3 = jax.random.split(key, 3)
    hp0 = s.echoes.hp
    wd = None
    if pparams is None and not cfg.player_learn:
        a = player.scripted(s, cfg, k1); _, d_, ex_ = player._nearest(s)
        a, hh = _unstick(s, cfg, a, d_, ex_); s = s._replace(players=s.players._replace(h=hh[None]))
    elif cfg.player_learn:      # learned player (ppo_player.py): the driver decided this env step's action (preal.hold); limits via preal.gate
        a = preal.held(s, 5 if cfg.player_body2 else 4); i_, d, ex = player._nearest(s)
        if cfg.player_body2: a = a.at[4].set(jnp.where((s.players.b2[0, player.B_EAT] > 0) & (s.players.b2[0, player.B_APL] > 0), player.BODY_EAT, a[4]))     # eating is a committed 32-tick action (an interrupt restarts it): once started it runs to the end
        live = ~(s.players.dead[0] | s.players.escaped[0]); ready = ex & (d <= cfg.player_reach) & (s.players.swing_cd[0] == 0) & live
        if cfg.player_nn_v2: s, sw = preal.gate(s, cfg, ready & (a[2] == 1), i_, d, jax.random.fold_in(k1, 7)); a = a.at[2].set(jnp.where(a[2] == 1, jnp.where(sw, 1, 0), a[2]))   # the net's own swing
        else:
            if cfg.player_route: a, wd = player.route_act(s, cfg, a)
            else:
                a, hh = _unstick(s, cfg, a, d, ex); s = s._replace(players=s.players._replace(h=hh[None]))
            s, sw = preal.gate(s, cfg, ready, i_, d, jax.random.fold_in(k1, 7)); a = a.at[2].set(jnp.where(sw, 1, a[2]))                                       # fight-back rule as the BC player
    elif cfg.player_nn_v2:
        a, h = player.act(pparams, player.obs(s, cfg), jnp.zeros_like(s.players.h[0]), k1)     # distilled on obs v2 Java traces: every decision (fight, place, break, route) is the net's
        s = s._replace(players=s.players._replace(h=h[None]))
    else:
        a, h = player.act(pparams, player.obs(s, cfg), jnp.zeros_like(s.players.h[0]), k1)   # distilled player is feed-forward (bc_loss trains with h = 0 per sample)
        if not cfg.player_fix or cfg.player_route: s = s._replace(players=s.players._replace(h=h[None]))   # player_fix: keep _unstick's stuck memory in h (the feed-forward GRU h is unused)
        _, d, ex = player._nearest(s)     # scripted fight-back rule: the traces hold only ~60 attack samples, so the distilled head never swings; swing whenever an Echo is in reach and the cooldown is up
        if cfg.player_route: a, wd = player.route_act(s, cfg, a)      # flow-field route replaces unstick
        else:
            a, hh = _unstick(s, cfg, a, d, ex)       # navigation helper: a walker that makes no progress breaks ahead, then sidesteps
            s = s._replace(players=s.players._replace(h=hh[None]))
        a = a.at[2].set(jnp.where(ex & (d <= cfg.player_reach) & (s.players.swing_cd[0] == 0) & ~(s.players.dead[0] | s.players.escaped[0]), 1, a[2]))
    if cfg.player_bow: s, a = player.bow_tick(s, cfg, a, k3)      # before the move: drawing holds the player still
    if cfg.echo_kb or cfg.player_sweep: i_sw = player._nearest(s)[0]       # the Echo this swing targets (combat2.after_player)
    s = player.tick(s, cfg, a, k1, wd)
    if cfg.echo_kb or cfg.player_sweep: s = combat2.after_player(s, cfg, i_sw)
    if cfg.player_regen:   # Java Player.java:168 natural regeneration playerRegen 1/80 hp per game tick while food >= 18 (food/exhaustion not modelled: always fed)
        P = s.players; live = ~(P.dead | P.escaped); s = s._replace(players=P._replace(hp=jnp.where(live, jnp.minimum(cfg.player_health, P.hp + cfg.dt / 80.), P.hp)))
    s = s._replace(echoes=perception.sense(s, cfg, k2, s.echoes.hp < hp0))
    if cfg.activity: s = A.update(s, cfg, hp0, jax.random.fold_in(k3, 17))      # activity.py Selector (after sensing: contact / hit ticks are current)
    s = echo_exec.tick(s, cfg, k3)
    ec = s.echoes; s = s._replace(echoes=ec._replace(alive=ec.alive & (ec.hp > 0)))
    m = s.metrics; seen = jnp.any(s.echoes.seen_tick >= 0)
    s = s._replace(metrics=m._replace(first_detect=jnp.where((m.first_detect < 0) & seen, s.clock - s.round_start, m.first_detect)))
    return s._replace(clock=s.clock + cfg.dt)       # clock stays in game ticks: one sim tick = cfg.dt game ticks

def _restore(w, cfg, do):
    """blocks.restore as one batched update (oldest log entry per cell wins), writes dropped unless `do` (no whole-world select under vmap).
    Per restored cell: bit-plane words get an exact add-delta (new - cur bit, wrapping u32: distinct bits per cell so the sum is exact), its overlay entry takes the old type.
    Then overlay entries equal to the base type are freed (compaction: player edits that were undone, restored cells)."""
    c, n = w.chg_cell, jnp.arange(C.NCHG)
    ok = n < w.chg_n
    ic, kc, yc = jnp.clip(c[:, 0] - cfg.x0, 0, cfg.W - 1), jnp.clip(c[:, 2] - cfg.z0, 0, cfg.D - 1), jnp.clip(c[:, 1] - C.Y0, 0, C.H - 1)
    lin = W.lin_idx(cfg, ic, kc, yc)                                                  # scalar cell id
    o = jnp.argsort(lin, stable=True); sl = lin[o]                                     # stable: oldest entry first in each group; valid entries precede invalid ones
    head = jnp.concatenate([jnp.ones(1, bool), sl[1:] != sl[:-1]])                     # first (oldest) entry of each cell, O(N) instead of an [N, N] compare
    first = ok & jnp.zeros(C.NCHG, bool).at[o].set(head) & do
    old = w.chg_old
    word, sh = yc >> 5, (yc & 31).astype(jnp.uint32)
    def plane(p, tab):
        d = jnp.where(first, (jnp.asarray(tab)[old].astype(jnp.uint32) - ((p[ic, kc, word] >> sh) & 1)) << sh, jnp.uint32(0)).astype(jnp.uint32)
        return p.at[jnp.where(first, ic, cfg.W + 1), kc, word].add(d, mode="drop")      # out of range -> dropped
    s = W.ovl_slots(lin); e = w.ovl[s]
    match = (e >= 0) & ((e >> 8) == lin[:, None]); has = match.any(-1)
    slot = jnp.take_along_axis(s, jnp.argmax(match, -1)[:, None], 1)[:, 0]
    ne = jnp.where(old == w.base[w.map, ic, kc, yc], -1, (lin << 8) | old.astype(jnp.int32))
    ovl = w.ovl.at[jnp.where(first & has, slot, C.NOV)].set(ne, mode="drop")
    l = ovl >> 8; y = l % C.H; r = l // C.H; k = r % cfg.D; i = r // cfg.D
    same = (ovl >= 0) & ((ovl & 255) == w.base[w.map, jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1), jnp.clip(y, 0, C.H - 1)])
    ovl = jnp.where(do & same, -1, ovl)
    z = lambda a: jnp.where(do, jnp.zeros_like(a), a)
    return w._replace(solid=plane(w.solid, C.SOLID), opq=plane(w.opq, C.OPAQUE), ovl=ovl, ovl_n=jnp.where(do, (ovl >= 0).sum().astype(w.ovl_n.dtype), w.ovl_n),
                      chg_n=z(w.chg_n), brk_on=z(w.brk_on), brk_prog=z(w.brk_prog))

def new_round(s, cfg, key, do=True):
    """Next round where `do`: world restored (gated scatter), fresh bodies; flow refreshes on its own schedule."""
    w = _restore(s.world, cfg, jnp.asarray(do))
    ec, pl, met = _fresh(w, cfg, key, s.clock, s.round + 1)
    met = met._replace(acc=s.metrics.acc)                                              # reward accumulators (None by default) are owned by the trainer, which zeroes them when the round ends
    small = (ec, pl, met, jnp.full(C.NROCK, -1, jnp.int32), s.clock, s.round + 1, jnp.array(False))
    old = (s.echoes, s.players, s.metrics, s.rocks.owner, s.round_start, s.round, s.done)
    ec, pl, met, ro, rs, rd, dn = _sel(do, small, old)                                 # small fields only: never the grid or Flow (rocks: owner only)
    s = s._replace(world=w, echoes=ec, players=pl, metrics=met, rocks=s.rocks._replace(owner=ro), round_start=rs, round=rd, done=dn)
    return s._replace(mem=M.round_reset(s.mem, cfg, jnp.asarray(do))) if M.on(cfg) else s

def refresh_flow(s, cfg):
    return s._replace(flow=flow.field(s.world, cfg, s.players.pos[0], crowd=(s.echoes.pos, s.echoes.alive) if cfg.crowd else None)._replace(tick=s.clock))

def refresh_flow_batch(s, cfg, chunk=128):
    """BATCHED State (axes SA) -> State with every world's Flow recomputed, `chunk` worlds at a time (lax.map over chunks of a vmap):
    the field's [80, 80, H] volumes then live for `chunk` worlds only, so peak memory no longer grows with the batch.
    Drivers call it under their own lax.cond(t % FLOW_STEPS == 0) and step with flow=False (same result: _choose never moves the player)."""
    B = s.clock.shape[0]; K = B // chunk if B > chunk and B % chunk == 0 else 1
    base, w = s.world.base, s.world._replace(base=None)
    one = lambda w1, p, c, cr: flow.field(w1._replace(base=base), cfg, p, crowd=cr)._replace(tick=c)
    f = lambda a: jax.vmap(one)(*a)
    a = (w, s.players.pos[:, 0], s.clock, (s.echoes.pos, s.echoes.alive) if cfg.crowd else None)
    if K == 1: return s._replace(flow=f(a))
    a = jax.tree_util.tree_map(lambda x: x.reshape((K, B // K) + x.shape[1:]), a)
    fl = jax.lax.map(f, a)
    return s._replace(flow=jax.tree_util.tree_map(lambda x: x.reshape((B,) + x.shape[2:]), fl))

def step(state, cfg, choice, pparams, key, dec=None, need=None, t=None, flow_inside=True, rkey=None, cutoff_value=None):
    """Apply choices, run decide_every game ticks (cfg.ticks_per_step sim ticks of cfg.dt game ticks each), auto-reset finished rounds. -> (State, reward f32[], info).
    t: UNBATCHED env-step index (vmap in_axes None): the flow field refreshes under a real lax.cond every FLOW_STEPS steps
    (a batched predicate would turn the cond into a select and compute it every step). t=None refreshes every step.
    info: done, kill (player killed this step), echo_death bool[E], round_len, escaped, dealt (round totals valid when done)."""
    cfg.check()
    if dec is None: dec, need = observe(state, cfg)
    k0, k1, k2 = jax.random.split(key, 3)
    s = _choose(state, cfg, dec, need, choice, k0)
    pre = s      # start of the tick loop (memory.update compares it with the end)
    if not flow_inside: pass                                                        # driver refreshed it (refresh_flow_batch)
    elif t is None: s = refresh_flow(s, cfg)
    else: s = s._replace(flow=jax.lax.cond(t % FLOW_STEPS == 0, lambda f: refresh_flow(s, cfg).flow, lambda f: f, s.flow))   # cond over Flow only
    alive0, dealt0, dead0, dealt_e0 = s.echoes.alive, s.metrics.dealt, s.players.dead[0], s.metrics.dealt_e
    s = jax.lax.fori_loop(0, cfg.ticks_per_step, lambda i, c: _tick(c, cfg, pparams, jax.random.fold_in(k1, i)), s)
    p, m = s.players, s.metrics
    kill = p.dead[0] & ~dead0
    ed = alive0 & ~s.echoes.alive
    s = s._replace(metrics=m._replace(ttk=jnp.where(kill, s.clock - s.round_start, m.ttk),
                                      escaped_t=jnp.where(p.escaped[0] & (m.escaped_t < 0), s.clock - s.round_start, m.escaped_t),
                                      breach_t=jnp.where((m.breach_t < 0) & (s.world.chg_n > 0), s.clock - s.round_start, m.breach_t)))
    if M.on(cfg): s = M.update(pre, s, cfg, need)      # echo memory / hit log / claims / pressure (memory.py)
    rl = s.clock - s.round_start
    done = p.dead[0] | p.escaped[0] | ~s.echoes.alive.any() | (rl >= cfg.round_ticks)
    r = R_DMG * (s.metrics.dealt - dealt0) + R_KILL * kill + R_DEATH * ed.sum() - R_TIME * cfg.decide_every / C.TPS
    info = dict(done=done, kill=kill, echo_death=ed, round_len=rl, escaped=p.escaped[0], dealt=s.metrics.dealt,
                ttk=s.metrics.ttk, breach_t=s.metrics.breach_t, first_detect=s.metrics.first_detect)
    # cooperation signals for reward files (all per world, this step's window, before the auto-reset)
    ech = s.echoes; seen_now = ech.alive & ech.seen_direct & (ech.seen_tick >= 0) & (s.clock - ech.seen_tick < cfg.decide_every)
    info.update(dealt_win=s.metrics.dealt - dealt0, dealt_e=s.metrics.dealt_e - dealt_e0, n_dealers=((s.metrics.dealt_e - dealt_e0) > 0).sum(),
                n_alive=ech.alive.sum(), n_seeing=seen_now.sum(), player_seen=seen_now.any(), player_hp=p.hp[0],
                dist=jnp.linalg.norm(ech.pos - p.pos[0], axis=-1), alive=ech.alive,
                escape_prevented=done & ~p.escaped[0] & ~kill, fort_breached=(m.breach_t < 0) & (s.metrics.breach_t >= 0), forced_out=jnp.array(False))
    if cfg.sight_bonus: info.update(seen_e=seen_now)
    if cfg.activity: info.update(act_mode=ech.act_mode)      # per-Echo activity at the end of the step (0 EXPLORE, 1 HUNT, 2 WITHDRAW, 3 RECOVER); PPO masks non-HUNT steps through `need`
    info.update(p_loot_t=p.loot_t[0] >= cfg.loot_ticks, p_dead_t=p.dead[0])      # behaviour.py loot% (also in the learn block as p_loot)
    if cfg.player_learn:    # player reward inputs (round totals, valid before the auto-reset below)
        info.update(p_dmg=s.metrics.taken, p_hp=p.hp[0], p_loot=p.loot_t[0] >= cfg.loot_ticks, p_dead=p.dead[0], p_kills=s.metrics.kills, p_pos=p.pos[0], p_blocks=p.blocks[0])
    if cfg.exits: s = X.scan_step(s, cfg)       # the player's flood scan as Java feeds it (every 20 ticks, 100-tick cache); the planner's exits and exits_covered read it
    if cfg.exits: info["exits_covered"] = X.exits_covered(s, cfg)   # player-room exits with an Echo on or heading to them (exits.py); absent when the flag is off
    if cfg.predictor: s = pred_step(s, cfg)   # Arena.feedLive: the player's live predictor every 20 ticks (after the flood scan, as Java)
    if cfg.director:
        s, di = D.tick(s, cfg, kill, done, jax.random.fold_in(k2, 5)); info.update(di)      # Territory.step + job orders (director.py); before the round resets
    if cutoff_value is not None:
        timeout = (rl >= cfg.round_ticks) & ~(p.dead[0] | p.escaped[0])
        info["bootv"] = jnp.where(timeout & ech.alive, cutoff_value(s), 0.)
    s = new_round(s, cfg, k2 if rkey is None else rkey, done)      # rkey: caller-supplied per-(world, round) spawn key, independent of how long the round ran (yardstick --shared-rng)
    return s, r, info

def pred_step(s, cfg):
    """Feed the live predictor once per 20-tick boundary crossed by this step (Arena.feedLive at clock % 20 == 0; skipped while the player is dead)."""
    P = s.pred; rl = s.clock - s.round_start; ft = s.round_start + (rl // 20) * 20
    fire = ~s.players.dead[0] & ((P.rs != s.round_start) | (ft > P.tick[-1]))
    ex = X.cached_exits(s) if cfg.exits else None
    return s._replace(pred=jax.lax.cond(fire, lambda P: PR.feed(P, ft, s.players.pos[0], s.players.yaw[0], ex, s.round_start), lambda P: P, P))
