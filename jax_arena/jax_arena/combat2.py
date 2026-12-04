"""Java combat pieces missing from the JAX Arena, each behind its own Cfg flag (all default False = bit-identical).
  Cfg.armor_mc     Player.hurt (Player.java:344): dmg = raw * (1 - min(20, max(arm/5, arm - 4 raw/(tough + 8))) / 25) per blow, with cfg.player_armor / player_tough.
                   Replaces the dmg_taken multiplier for Echo strikes, rocks and blasts (iframes / shield / absorption then work on the armoured number, as Java).
  Cfg.echo_kb      Arena.knockEcho (real bodies): Phys.knock(dx, dz, s) with s = kb * 2/3 * (1 - kb_resist), kb = .6 (1.2 when the player sprints):
                   v = v/2 + dir * s on the Echo's push, which relaxes .454 per game tick (echo_exec adds it to the wish and zeroes an axis a wall stops); kbCancel zeroes the wind-up.
  Cfg.player_sweep Player.swing: a charged sword hit from the ground without sprinting also hits every other living Echo within 1 block of the target for 1.
  Cfg.echo_blasts  Echo.java 374-383 / Arena.blast / HuntPlanner charge: the break verb at the target in reach (eye <= reach + 1.5) PLANS A CHARGE instead of digging when
                   chargeCost(left) = FUSE 3 + RISK 3 + refill_s * (max - (left - 1)) / max / HORIZON 40 < hand seconds of the non-strong solid cells in the blast
                   (radius 1.5) that lie in the 1-wide, 2-tall corridor Echo -> player (blastClears); fuse blast_fuse ticks; one charge back per blast_refill ticks; blast breaks
                   those blocks (blocks.blast, logged) and hurts every Echo but the setter within 2 blocks of the cell centre and the player, blastDamage(d) raw.
                   Deviations: the planner re-think each 40 ticks is not run (a primed fuse keeps the Echo waiting, no hand work); one blast per world per tick (others one tick later).
Not ported: Siege (multi-territory expansion fixture), see docs/jax-java-gap.md."""
import jax, jax.numpy as jnp
from . import consts as C, world as W, blocks as B

FUSE_COST, RISK, HORIZON, REFILL_S, REACH_BRK = 3., 3., 40., 120., 4.5

def armor(cfg, raw):
    """Java Player.hurt armour + toughness on one blow (any shape)."""
    a = cfg.player_armor
    return raw * (1 - jnp.minimum(20., jnp.maximum(a / 5, a - 4 * raw / (cfg.player_tough + 8))) / 25)

def cmax(cfg): return cfg.charge_max or cfg.echo_charges or 1

def hit_player(P, cfg, raw, epos, now):
    """Strikes / blasts on the player (raw f32[E], origin epos f32[E, 3]) with armour, shield, iframes, absorption -> (Players, landed damage in raw units f32[E])."""
    from . import player
    c1 = cfg._replace(dmg_taken=1.) if cfg.armor_mc else cfg
    dmg = armor(cfg, raw) if cfg.armor_mc else raw
    if cfg.player_body2: P, eff = player.hurt(P, c1, dmg, epos, now)
    else:
        eff = dmg
        if cfg.player_iframes: P, eff = player.iframes(P, c1, dmg, now)
        t = eff.sum() * c1.dmg_taken
        P = P._replace(hp=P.hp.at[0].add(-t), dead=P.dead.at[0].set(P.dead[0] | (P.hp[0] - t <= 0)))
    return P, jnp.where(dmg > 0, eff * raw / jnp.where(dmg > 0, dmg, 1.), 0.)

# ------------------------------------------------------------------ knockback + sweep
def after_player(s, cfg, i):
    """After player.tick: i = the nearest Echo the swing targeted (computed before the tick). Applies echo_kb and player_sweep for a landed hit (Players.swung)."""
    from . import player
    P, Ec, m = s.players, s.echoes, s.metrics
    hit = P.swung[0]; pos = P.pos[0]
    if cfg.echo_kb:
        d = (Ec.pos[i] - pos)[::2]; n = jnp.linalg.norm(d)
        u = jnp.where(n > 1e-6, d / jnp.maximum(n, 1e-6), 0.)
        st = jnp.where(P.sprint[0], 1.2, .6) * 2 / 3 * (1 - cfg.kb_resist)
        kv = Ec.kbv[i] / 2 + u * st
        Ec = Ec._replace(kbv=Ec.kbv.at[i].set(jnp.where(hit, kv, Ec.kbv[i])), windup=Ec.windup.at[i].set(jnp.where(hit, 0, Ec.windup[i])))
    if cfg.player_sweep:
        ground = player._hit(s.world, cfg, pos.at[1].add(-.02))
        d = jnp.linalg.norm(Ec.pos - Ec.pos[i], axis=-1)
        sw = hit & ground & ~P.sprint[0] & Ec.alive & (Ec.hp > 0) & (jnp.arange(C.E) != i) & (d < 1. + 1e-9)
        hp = Ec.hp - sw; dead = sw & (hp <= 0); nd = dead.sum()
        Ec = Ec._replace(hp=hp, alive=Ec.alive & ~dead)
        m = m._replace(taken=m.taken + sw.sum().astype(m.taken.dtype), kills=m.kills + nd.astype(m.kills.dtype), echo_deaths=m.echo_deaths + nd.astype(m.echo_deaths.dtype))
    return s._replace(echoes=Ec, metrics=m)

def kb_step(cfg, kv, pos, npos, wish):
    """Relax the push after the move: a wall (move shorter than wished) zeroes that axis, then * (1 - .454) per game tick."""
    mv = (npos - pos)[::2]; w = wish[::2]
    kv = jnp.where(jnp.abs(mv) < jnp.abs(w) - 1e-6, 0., kv)
    return kv * (1 - .454) ** cfg.dt

# ------------------------------------------------------------------ charges
_OFF = jnp.array(B._OFF, jnp.int32)

def cheaper(w, cfg, pos, goal, cell, left):
    """HuntPlanner: chargeCost(left) < blastClears (hand seconds of the non-strong solid blast cells inside the body corridor pos -> goal)."""
    cost = FUSE_COST + RISK + REFILL_S * (cmax(cfg) - (left - 1)) / cmax(cfg) / HORIZON
    cs = cell[None] + _OFF
    bs = jax.vmap(lambda c: W.break_seconds(w, cfg, c[0], c[1], c[2]))(cs)
    sol = jax.vmap(lambda c: W.solid(w, cfg, c[0], c[1], c[2]))(cs)
    ok = sol & (bs > 0) & (bs < cfg.strong_break_seconds)
    fy, ty = jnp.floor(pos[1]).astype(jnp.int32), jnp.floor(goal[1]).astype(jnp.int32)
    px, pz = cs[:, 0] + .5, cs[:, 2] + .5
    vx, vz = goal[0] - pos[0], goal[2] - pos[2]; L = vx * vx + vz * vz
    t = jnp.where(L < 1e-9, 0., jnp.clip(((px - pos[0]) * vx + (pz - pos[2]) * vz) / jnp.maximum(L, 1e-9), 0., 1.))
    sd = jnp.hypot(px - pos[0] - t * vx, pz - pos[2] - t * vz)
    ok = ok & (cs[:, 1] >= jnp.minimum(fy, ty)) & (cs[:, 1] <= jnp.maximum(fy, ty) + 1) & (sd <= .8)
    hand = jnp.where(ok, bs / cfg.echo_break_rate, 0.).sum()
    return (hand > 0) & (cost < hand)

def init(cfg, E):
    f = jnp.zeros(()).dtype
    return dict(kbv=jnp.zeros((E, 2), f), fuse_at=jnp.full(E, -1, jnp.int32), fuse_cell=jnp.zeros((E, 3), jnp.int32), chg_used=jnp.zeros(E, jnp.int32))

def _sel_world(c, a, b):
    ba = a.base
    return jax.tree_util.tree_map(lambda x, y: jnp.where(c, x, y), a._replace(base=None), b._replace(base=None))._replace(base=ba)

def fuse_step(s, cfg, r, w):
    """Echo.java 374-383 after the tick's block work. r = echo_exec._plan dicts ([E] leading axis; r["charge"] = this Echo is charging this tick).
    -> (w, dict of the new Echoes fields + charges, echo damage f32[E] (blast), player damage f32[] raw, blast centre f32[3])."""
    Ec, clock = s.echoes, s.clock; E = C.E
    alive = r["alive"]
    ch, cu = Ec.charges, Ec.chg_used
    ref = alive & (ch < cmax(cfg)) & (clock - cu >= cfg.blast_refill)
    ch = ch + ref; cu = jnp.where(ref, clock, cu)
    due = alive & (Ec.fuse_at >= 0) & (clock >= Ec.fuse_at)
    e = jnp.argmax(due); go = due.any()
    cell = Ec.fuse_cell[e]; ctr = cell.astype(Ec.pos.dtype) + jnp.array([.5, .5, .5], Ec.pos.dtype)
    wb, _ = B.blast(w, cfg, cell)
    w = _sel_world(go, wb, w)
    d = jnp.linalg.norm(r["npos"] - ctr, axis=-1)
    bd = B.blast_damage(d)
    ehurt = jnp.where(go & alive & (jnp.arange(E) != e) & (d < B.BLAST_HURT_R), bd, 0.)
    P = s.players; pd = jnp.linalg.norm(P.pos[0] - ctr)
    pdmg = jnp.where(go & ~(P.dead[0] | P.escaped[0]) & (pd < B.BLAST_HURT_R), B.blast_damage(pd), 0.)
    fa = jnp.where(due & (jnp.arange(E) == e), -1, Ec.fuse_at)
    prime = r["charge"] & (fa < 0) & (ch > 0) & alive & ~(due & (jnp.arange(E) == e))
    fa = jnp.where(prime, clock + cfg.blast_fuse, fa)
    fc = jnp.where(prime[:, None], r["cell"], Ec.fuse_cell)
    ch = ch - prime; cu = jnp.where(prime, clock, cu)
    return w, dict(charges=ch, chg_used=cu, fuse_at=fa, fuse_cell=fc), ehurt, pdmg, ctr
