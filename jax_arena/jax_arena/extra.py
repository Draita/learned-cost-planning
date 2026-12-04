"""cands.Extra (HuntPlanner.reserved / HuntPlanner.exits) from the frozen State, as close to Java as the State allows.
Java: EchoBehaviour.pack() sets reserved = the 3x3x3 Vec.cell block around the `at` of EVERY unexpired intent fact of every other Echo (null when there is none);
HuntBrain sets exits = DirectorHunt.exits(liveView) = the exits of the player's flood memory (FloodSpace openings, odds 0.5 .. p(60)), null until the player
view has a room scan.
Approximations (no State field holds intent facts or the player's flood memory):
- reserved: only the targets of known mates that run a move action (Ctx.m_tgt = act_tgt); stale intent facts of mates that since stopped or left
  hearing range, and facts of unknown Echoes, are missed. All NaN (null) when no mate has a target. Cells keep Java's (x+.5, y, z+.5) form.
- exits (default): the flood openings are not recoverable from State, so the list is EMPTY (Cfg.exits=True computes them: exits.py) (guards_exit = 0 wherever Java has a known exit list with no exit within
  4 blocks of the spot, which is the usual case) and exits_known = prey known and >= SCAN_TICKS ticks into the round (the first player scan lands then).
  Misses spots within 4 blocks of a real opening (odds ~0.5) and the ~2 Echoes whose own sighting predates the first view."""
from typing import NamedTuple
import jax, jax.numpy as jnp
from . import cands, spots, world as Wd

SCAN_TICKS = 26
NE = 8

def from_ctx(ctx, round_age):
    f = ctx.here.dtype
    r = cands.default_extra(ctx).reserved
    known = jnp.isfinite(ctx.prey[0])
    return cands.Extra(r, jnp.full((NE, 4), jnp.nan, f), known & (round_age >= SCAN_TICKS))

def extra(state, cfg, e, ctx=None):
    """-> cands.Extra for Echo e. Pass the Ctx already built by spots.planner_ctx(state, cfg, e) to avoid rebuilding it.
    cfg.exits: exits = the last flood scan of the player's room (exits.py, cached like Java's feedLive: scan_step) instead of EMPTY."""
    ctx = spots.planner_ctx(state, cfg, e) if ctx is None else ctx
    ex = from_ctx(ctx, state.clock - state.round_start)
    if cfg.exits: ex = ex._replace(exits=cached_exits(state).astype(ctx.here.dtype))
    return ex

FEED = 20; CACHE_TICKS = 100
class Scan(NamedTuple):
    """Java's player flood memory as far as the exits go: Arena.feedLive scans at clock % 20 == 0 from the player's cell; FloodSpace.observe reuses the previous scan while it is
    < CACHE_TICKS old and still contains the player's cell. feed/at = absolute clock of the last feed / last real scan (< round_start = none this round)."""
    feed: jnp.ndarray; at: jnp.ndarray; org: jnp.ndarray; cover: jnp.ndarray; exits: jnp.ndarray

def init_scan():
    n = jnp.int32(-10 ** 6)
    return Scan(n, n, jnp.zeros(3, jnp.float32), jnp.array(False), jnp.full((NE, 4), jnp.nan, jnp.float32))

def cached_exits(state):
    """f32[NE, 4] the exits of the player's last scan this round (all NaN before the first one)."""
    sc = state.xscan
    return jnp.where(sc.at >= state.round_start, sc.exits, jnp.nan)

def scan_step(s, cfg):
    """End of an env step: the feed(s) due in the steps's window. Reuse approximation: Java's cells.contains(player cell) -> same cover class as the scan origin and within the scan radius (32)."""
    from . import exits
    sc, pos = s.xscan, s.players.pos[0]
    rl = s.clock - s.round_start
    fire = (sc.feed < s.round_start) | (rl // FEED > (sc.feed - s.round_start) // FEED)
    ft = s.round_start + (rl // FEED) * FEED
    def feed(sc):
        cover = exits.covered(s.world, cfg, pos)
        reuse = (sc.at >= s.round_start) & (ft - sc.at < CACHE_TICKS) & (cover == sc.cover) & (jnp.linalg.norm(pos - sc.org) <= exits.R)
        ex = jax.lax.cond(reuse, lambda: sc.exits, lambda: exits.exits_at(s.world, cfg, pos).astype(jnp.float32))
        return Scan(ft, jnp.where(reuse, sc.at, ft), jnp.where(reuse, sc.org, pos.astype(jnp.float32)), jnp.where(reuse, sc.cover, cover), ex)
    return s._replace(xscan=jax.lax.cond(fire, feed, lambda sc: sc, sc))

def exits_covered(state, cfg, guard=4.0):
    """i32[]: player-room exits with an alive Echo within `guard` blocks (cands guards_exit radius) or heading there (act_tgt). Eureka reward hook (info['exits_covered'])."""
    ex = cached_exits(state)
    ev = jnp.isfinite(ex[:, 0]); ec = state.echoes
    near = jnp.where(ec.alive[None, :], Wd.dist(ec.pos[None, :, :], ex[:, None, :3]) <= guard, False)
    tg = jnp.where(ec.alive[None, :] & jnp.isfinite(ec.act_tgt[None, :, 0]), Wd.dist(ec.act_tgt[None, :, :], ex[:, None, :3]) <= guard, False)
    return (ev & (near | tg).any(-1)).sum().astype(jnp.int32)
