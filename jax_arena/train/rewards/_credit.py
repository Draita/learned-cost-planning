"""Per-Echo difference-credit helpers for Eureka reward files (round 4). All functions take the BATCHED pre-step state `st`, the post-step `info` (as train/ppo.py
passes them to `reward(st, info, cfg)`) and return float32 [B, E] unless noted; dead Echoes (pre-step) get 0 on the per-step terms. Pure jnp, no side effects.
Credit idea: an Echo's share of a team outcome = the outcome minus what it would be without that Echo's contribution, split fairly when several Echoes contribute
(damage share of the kill; sight held while OTHERS deal damage; sole/shared blocking of the escape path; flank partner exists only because of this Echo).
Limit: an Echo that died before the kill step keeps only the reward it earned up to its death (GAE cuts the window at death)."""
import jax.numpy as jnp
F = jnp.float32
# R4 shared base (fit_fast.py): kill x (1 + .5 x (1 - t/round_ticks)) + .003 x damage - DEATH per Echo death - ESC on escape, TIME per GAME second (trainer, hz-independent)
DEATH = .03; DMG = .003; FAST = .5; ESC = .3; TIME = .0017; ROUND_TICKS = 3000
def fast_base(st, info, death=None):
    d = DEATH if death is None else death; kill = info["kill"].astype(F); frac = jnp.clip(1. - info["round_len"].astype(F) / ROUND_TICKS, 0., 1.)
    return DMG * info["dealt_win"] + kill * (1. + FAST * frac) - d * info["echo_death"].astype(F).sum(-1) - ESC * (info["done"] & info["escaped"]).astype(F)
MIN_DMG = 1.0            # an Echo counts as contributor to a kill after >= 1 raw damage this round (a hit = 4)
BLOCK_R = 3.5            # blocks from the player->exit segment that count as standing in the escape path
EXIT_R = 5.0             # blocks from the exit that count as holding it
NEAR_R = 7.0             # engagement radius around the player
FLANK_R = 8.0            # both flankers must be within this of the player
def _xz(a): return a[..., jnp.array([0, 2])]
def _pl(st): return st.players.pos[:, 0]                                    # [B,3]
def alive_pre(st): return st.echoes.alive.astype(F)                          # [B,E]
def n_alive(st): return alive_pre(st).sum(-1)                                # [B]

def damage_share(info):
    """This step's damage share per Echo (sums to 1 when anyone hit, else 0)."""
    d = info["dealt_e"].astype(F); return d / jnp.maximum(d.sum(-1, keepdims=True), 1e-6)
def round_share(st, info):
    """Round-cumulative melee damage share per Echo (incl. this step): the Echo's part of the kill (sums to 1 when anyone hit)."""
    c = st.metrics.dealt_e.astype(F) + info["dealt_e"].astype(F); return c / jnp.maximum(c.sum(-1, keepdims=True), 1e-6)
def contributors(st, info):
    """bool [B,E] Echoes with >= MIN_DMG damage this round so far."""
    return (st.metrics.dealt_e + info["dealt_e"]) >= MIN_DMG
def kill_credit(st, info):
    """Team kill (the player died this step) split by damage share: sums to kill over Echoes. Zero when nobody hit."""
    return info["kill"].astype(F)[:, None] * round_share(st, info)
def assist_credit(st, info):
    """Kill x damage share x number of contributors: a contributor's full share scaled so that an equal team split gives each contributor `kill`.
    Sums to kill x n_contrib; only Echoes that dealt damage earn it, non-engaging mates earn 0."""
    n = contributors(st, info).sum(-1).astype(F)[:, None]
    return kill_credit(st, info) * n * contributors(st, info).astype(F)

def sees_prev(st, cfg):
    """bool [B,E] Echo saw the player directly within the last decision window (state is pre-step, so this is the sight it held while choosing)."""
    e = st.echoes; return e.alive & e.seen_direct & (e.seen_tick >= 0) & ((st.clock[:, None] - e.seen_tick) < cfg.decide_every)
def others_dealt(info):
    """bool [B,E] some OTHER Echo dealt melee damage this step."""
    d = info["dealt_e"].astype(F); return (d.sum(-1, keepdims=True) - d) > 0.
def near_player(st, r=NEAR_R):
    """bool [B,E] live Echo within r blocks (3D, pre-step) of the player."""
    return st.echoes.alive & (jnp.linalg.norm(st.echoes.pos - _pl(st)[:, None], axis=-1) < r)
def sight_hold(st, info, cfg):
    """1 where this Echo held sight of the player while at least one other Echo dealt damage AND it stood within NEAR_R of the player (a spotter that hangs back and stares earns nothing:
    it must be in the fight)."""
    return (sees_prev(st, cfg) & others_dealt(info) & near_player(st)).astype(F)

def exit_geometry(st):
    """Per Echo (pre-step): along-path fraction t of its projection on player->exit (xz), distance to that segment, distance to exit. -> t[B,E], seg_d[B,E], exit_d[B,E]"""
    p = _xz(_pl(st))[:, None]; ex = _xz(st.world.exit)[:, None]; e = _xz(st.echoes.pos)
    s = ex - p; l2 = jnp.maximum((s * s).sum(-1), 1e-6); t = ((e - p) * s).sum(-1) / l2
    c = p + jnp.clip(t, 0., 1.)[..., None] * s
    return t, jnp.linalg.norm(e - c, axis=-1), jnp.linalg.norm(e - ex, axis=-1)
def looted(info):
    """bool [B] the player holds the loot and lives (escape phase)."""
    return info["p_loot_t"].astype(bool) & ~info["p_dead_t"].astype(bool)
def blockers(st, info):
    """bool [B,E] live Echo standing in the escape path (ahead of the player on the player->exit line) or holding the exit, while the player is in its escape phase."""
    t, sd, xd = exit_geometry(st)
    return st.echoes.alive & looted(info)[:, None] & (((t > .15) & (t < 1.05) & (sd < BLOCK_R)) | (xd < EXIT_R))
PATH_R = 10.0            # a blocker only counts while the player is within this many blocks of it (no exit camping while the player is far away)
def block_credit(st, info):
    """Shapley share of the 'escape path blocked' outcome (1 per step when blocked): each blocker gets 1/n_blockers, so a lone blocker (whose removal opens the path) gets 1.
    Only blockers with the player within PATH_R count."""
    b = (blockers(st, info) & near_player(st, PATH_R)).astype(F); return b / jnp.maximum(b.sum(-1, keepdims=True), 1.)
def chasers(st, info):
    """bool [B,E] live Echo close to the player and NOT ahead of it on the exit line (pushing from the side/behind) in the escape phase."""
    t, _, _ = exit_geometry(st); d = jnp.linalg.norm(st.echoes.pos - _pl(st)[:, None], axis=-1)
    return st.echoes.alive & looted(info)[:, None] & (d < NEAR_R) & (t <= .15)
def sandwich(st, info):
    """float [B,E]: both roles populated at once (a blocker ahead AND a chaser behind the looted player) AND the pack lands damage in that window: every member of either role earns 1
    (role split: the roles complete each other; no pay without hits)."""
    bl, ch = blockers(st, info) & near_player(st, PATH_R), chasers(st, info); both = (bl.any(-1) & ch.any(-1) & (info["dealt_win"] > 0))[:, None]
    return ((bl | ch) & both).astype(F)

def mate_dist(st, cap=40.):
    """[B,E] distance to the nearest LIVE mate (3D), `cap` when there is none."""
    a = st.echoes.alive; d = jnp.linalg.norm(st.echoes.pos[:, :, None] - st.echoes.pos[:, None], axis=-1)
    ok = a[:, :, None] & a[:, None] & ~jnp.eye(a.shape[-1], dtype=bool); return jnp.minimum(jnp.where(ok, d, cap).min(-1), cap)
def cohesion(st, info, lo=2.5, hi=8.0):
    """1 where the Echo has a live mate within [lo, hi] blocks, but ONLY in a window where the team deals damage (distance only conditions an outcome, never pays by itself)."""
    md = mate_dist(st); hit = (info["dealt_win"] > 0)[:, None]
    return (st.echoes.alive & (md >= lo) & (md <= hi) & hit).astype(F)

def flank_cos(st):
    """[B,E] smallest cosine between this Echo's bearing to the player and any near mate's bearing (both within FLANK_R, xz); 1 when no near mate. < 0 = flanking from opposite sides."""
    d = _xz(st.echoes.pos) - _xz(_pl(st))[:, None]; r = jnp.linalg.norm(d, axis=-1); u = d / jnp.maximum(r, 1e-3)[..., None]
    m = st.echoes.alive & (r < FLANK_R); c = jnp.einsum("bik,bjk->bij", u, u)
    ok = m[:, :, None] & m[:, None] & ~jnp.eye(m.shape[-1], dtype=bool)
    return jnp.where(m, jnp.where(ok, c, 1.).min(-1), 1.)
def flank(st, info=None, cos=0.):
    """1 for each Echo that has a flank partner > acos(cos) (90 deg) apart: a flank only exists with both flankers (each is the other's difference)."""
    return (flank_cos(st) < cos).astype(F)
def flank_landed(st, info):
    """Flank credit paid only while the pack lands damage this step (outcome-linked: no flank farming without hits)."""
    return flank(st) * (info["dealt_win"] > 0).astype(F)[:, None]

def tactic_stats(st, info, cfg):
    """Per-step tactic indicators, float [B] each, for the training log and tactics.py. Means over steps are the per-round rates.
    engagers = Echoes dealing damage this step (when >= 1), mate_d = mean nearest-mate distance of live Echoes, flank = a flank pair exists, blocks = escape path blocked,
    ambush = an Echo waiting/ambushing within 8 of exit or nest, roles = distinct action kinds among live Echoes, any_dealer = >= 1 Echo dealt damage."""
    from jax_arena import consts as C
    f = lambda x: x.astype(F); a = st.echoes.alive; af = f(a); n = jnp.maximum(af.sum(-1), 1.)
    nd = f(info["n_dealers"]); md = mate_dist(st)
    ex = st.world.exit; ne = st.world.nest; ep = st.echoes.pos
    dxe = jnp.linalg.norm((ep - ex[:, None])[..., jnp.array([0, 2])], axis=-1); dxn = jnp.linalg.norm((ep - ne[:, None])[..., jnp.array([0, 2])], axis=-1)
    ak = st.echoes.act_kind; waitk = (ak == C.K["move/w"]) | (ak == C.K["wait"]) | (ak == C.K["ambush"])
    roles = jnp.stack([((ak == k) & a).any(-1) for k in range(len(C.KINDS))], -1).sum(-1)
    return dict(any_dealer=f(nd >= 1), engagers=nd * f(nd >= 1), sim2=f(nd >= 2), mate_d=(md * af).sum(-1) / n, flank=f(flank(st).max(-1) > 0),
                flank_n=f(flank(st).sum(-1)), blocks=f(blockers(st, info).any(-1)), ambush=f((waitk & a & ((dxe < 8.) | (dxn < 8.))).any(-1)), roles=f(roles),
                looted=f(looted(info)), alive=n, near=f(((info["dist"] < FLANK_R) & info["alive"]).any(-1)),
                kill=f(info["kill"]), kill_contrib=f(info["kill"]) * contributors(st, info).sum(-1).astype(F))
TACTIC_KEYS = ["any_dealer", "engagers", "sim2", "mate_d", "flank", "flank_n", "blocks", "ambush", "roles", "looted", "alive", "near", "kill", "kill_contrib"]
def tactic_summary(sums, n):
    """Per-iteration tactic metrics from the SUM over steps x worlds of each tactic_stats key (n = number of step-worlds): assists/kill, simultaneous engagers, flank rate, escape blocks, ambush rate, role diversity, nearest-mate distance."""
    d = lambda a, b: float(a) / max(float(b), 1e-9)
    g = dict(zip(TACTIC_KEYS, sums))
    return dict(t_assists_per_kill=d(g["kill_contrib"], g["kill"]), t_sim_engage=d(g["engagers"], g["any_dealer"]), t_flank_rate=d(g["flank"], g["near"]), t_escape_block=d(g["blocks"], g["looted"]),
                t_ambush=d(g["ambush"], n), t_roles=d(g["roles"], n), t_mate_dist=d(g["mate_d"], n))


# ---- deferred (kill-time) payment: per-Echo round accumulators in State.metrics.acc (trainer: train/ppo.py load_acc; zeroed when a round ends) ----
def deferred_pay(st, acc_new, info, cap=2.):
    """[B,E] paid only on the kill step: kill x mean over channels of min(E x this Echo's share of the pack's events in that channel, cap). An equal split gives every Echo `kill`; an Echo with
    no events gets 0; an escape or timeout pays nothing (no income while the round runs, so prolonging a round cannot farm it)."""
    tot = acc_new.sum(1, keepdims=True); share = jnp.where(tot > 0, acc_new / jnp.maximum(tot, 1e-6), 0.) * acc_new.shape[1]
    return info["kill"].astype(F)[:, None] * jnp.minimum(share, cap).mean(-1)
def escape_blame(st, acc_new, info):
    """[B,E] in [0,1], nonzero only on the step the player ESCAPES: 1 - min(E x this Echo's share of the round's role events, 1) (single channel acc). An Echo that earned the whole pack's blocking/sandwich
    events is blamed 0, one with none 1 (all 1 when nobody did anything). Used negatively (punish the absent role): deferred to the escape step, so nothing can be farmed by prolonging the round.
    Replaces a pay-on-kill term: on BC v2 no round is both looted and a kill (a looted player escapes or the round times out), so the kill-paid channel was always 0."""
    tot = acc_new.sum(1, keepdims=True); share = jnp.where(tot > 0, acc_new / jnp.maximum(tot, 1e-6), 0.) * acc_new.shape[1]
    return (info["done"] & info["escaped"]).astype(F)[:, None] * (1. - jnp.minimum(share.mean(-1), 1.))
def acc_add(st, *chan):
    """New accumulator = old + this step's per-Echo counts (each [B,E]), channels stacked on the last axis."""
    return st.metrics.acc + jnp.stack([c.astype(F) for c in chan], -1)
def recent_damage(st, info, decay):
    """[B,E] decayed own damage (time constant ~3 s of game time at decay = exp(-.5/3)): old accumulator x decay + this step's damage; the new accumulator of followup channels."""
    return st.metrics.acc[..., 0] * decay + info["dealt_e"].astype(F)
def followup(st, info, decay, cos=.5, thresh=1.):
    """[B,E] own damage dealt this step that lands while some OTHER Echo dealt damage in the last ~3 s from a bearing > acos(cos)=60 deg away (split attention on the player).
    Paid only on the hitter's own damage: no hit, no pay."""
    rec = recent_damage(st, info, decay)
    d = _xz(st.echoes.pos) - _xz(_pl(st))[:, None]; r = jnp.linalg.norm(d, axis=-1); u = d / jnp.maximum(r, 1e-3)[..., None]; c = jnp.einsum("bik,bjk->bij", u, u)
    ok = (rec >= thresh)[:, None, :] & (c < cos) & ~jnp.eye(c.shape[-1], dtype=bool)
    return info["dealt_e"].astype(F) * ok.any(-1).astype(F)
def solo_death(st, info, mate_r=8.):
    """[B,E] 1 for an Echo that dies with no other live Echo within mate_r blocks of the player (a lone engagement)."""
    d = jnp.linalg.norm(st.echoes.pos - _pl(st)[:, None], axis=-1); mate = info["alive"] & (d < mate_r)
    nm = mate.sum(-1, keepdims=True) - mate.astype(jnp.int32); return (info["echo_death"] & (nm == 0)).astype(F)
