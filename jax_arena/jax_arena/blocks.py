"""Block changes (spec 4.3): shared break progress slots, place, blast, round-end restore. Ports Echo BREAK (coopBreak progress), Arena.blast/echoSet/restoreEcho.
Single world, jittable, dtype-agnostic. `seconds` passed to work() is bare-hand progress (caller adds echo_break_rate/TPS per tick per breaker)."""
import jax, jax.numpy as jnp
from . import consts as C, world as W

BLAST_R, BLAST_HURT_R = 1.5, 2.0   # Arena.BLAST_R, BLAST_HURT_R
_OFF = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx * dx + dy * dy + dz * dz) ** .5 <= BLAST_R]  # 19 cells

_SOL, _OPQ = jnp.asarray(C.SOLID), jnp.asarray(C.OPAQUE)

def write(w, cfg, ic, kc, yc, block, do):
    """Write `block` at the in-grid local cell (ic, kc, yc) where `do`: bit planes exact, overlay entry upserted (last write wins). A full 4-slot probe
    window drops the type entry only (the planes stay authoritative for passability / sight)."""
    block = jnp.asarray(block, jnp.uint8)
    word, sh = yc >> 5, (yc & 31).astype(jnp.uint32)
    def plane(p, tab):
        old = p[ic, kc, word]
        return p.at[ic, kc, word].set(jnp.where(do, (old & ~(jnp.uint32(1) << sh)) | (tab[block].astype(jnp.uint32) << sh), old))
    lin = W.lin_idx(cfg, ic, kc, yc); s = W.ovl_slots(lin); e = w.ovl[s]
    match, empty = (e >= 0) & ((e >> 8) == lin), e < 0
    has = match.any(); j = jnp.where(has, jnp.argmax(match), jnp.argmax(empty)); put = do & (has | empty.any())
    slot = s[j]
    return w._replace(solid=plane(w.solid, _SOL), opq=plane(w.opq, _OPQ),
                      ovl=w.ovl.at[slot].set(jnp.where(put, (lin << 8) | block.astype(jnp.int32), w.ovl[slot])),
                      ovl_n=w.ovl_n + (put & ~has).astype(w.ovl_n.dtype))

def _set(w, cfg, cell, block, do, log):
    """Arena.echoSet: record the old block in the change log (when log), then write. `do` False = no-op. Out-of-grid cells are ignored."""
    i, k, y = cell[0] - cfg.x0, cell[2] - cfg.z0, cell[1] - C.Y0   # cell = (x, y, z) world
    do = do & (i >= 0) & (k >= 0) & (i < cfg.W) & (k < cfg.D) & (y >= 0) & (y < C.H)
    ic, kc, yc = jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1), jnp.clip(y, 0, C.H - 1)
    old = W.type_at(w, cfg, ic, kc, yc)
    n = w.chg_n; j = jnp.minimum(n, C.NCHG - 1); lg = do & log & (n < C.NCHG)
    return write(w, cfg, ic, kc, yc, block, do)._replace(
                      chg_cell=w.chg_cell.at[j].set(jnp.where(lg, cell, w.chg_cell[j])),
                      chg_old=w.chg_old.at[j].set(jnp.where(lg, old, w.chg_old[j])),
                      chg_n=n + lg.astype(n.dtype))

def work(w, cfg, cell, seconds, log=True):
    """Add `seconds` of work to the cell's shared slot (allocate on first touch). At progress >= Room.breakSeconds the cell becomes AIR, the slot frees
    and the change is logged. Non-solid -> done at once (nothing changes); break_seconds < 0 (bedrock/outer wall) never breaks. -> (w, done)."""
    cell = jnp.asarray(cell, jnp.int32)
    bs = W.break_seconds(w, cfg, cell[0], cell[1], cell[2])
    live = bs > 0
    mine = w.brk_on & jnp.all(w.brk_cell == cell, axis=1)
    has = mine.any()
    free = ~w.brk_on
    # slot: own slot, else first free, else evict the least progressed
    s = jnp.where(has, jnp.argmax(mine), jnp.where(free.any(), jnp.argmax(free), jnp.argmin(w.brk_prog)))
    p0 = jnp.where(has, w.brk_prog[s], 0.0)
    p = p0 + seconds
    done = live & (p >= bs - 1e-4)
    keep = live & ~done
    w = w._replace(brk_cell=w.brk_cell.at[s].set(jnp.where(live, cell, w.brk_cell[s])),
                   brk_prog=w.brk_prog.at[s].set(jnp.where(keep, p, 0.0).astype(w.brk_prog.dtype)),
                   brk_on=w.brk_on.at[s].set(jnp.where(live, keep, w.brk_on[s])))
    w = _set(w, cfg, cell, C.AIR, done, log)
    return w, done | (bs == 0)

def place(w, cfg, cell, block, log=True):
    """Place `block` into AIR or WATER only; logged when log."""
    cell = jnp.asarray(cell, jnp.int32)
    t = W.at(w, cfg, cell[0], cell[1], cell[2])
    return _set(w, cfg, cell, block, (t == C.AIR) | (t == C.WATER), log)

def blast(w, cfg, cell):
    """Arena.blast cell set: offsets within BLAST_R of the cell centre (3x3x3 minus corners) that are solid, breakable (s > 0) and not strong
    (s < strong_break_seconds). All become AIR, logged as Echo changes. -> (w, number cleared)."""
    cell = jnp.asarray(cell, jnp.int32)
    n = jnp.int32(0)
    for dx, dy, dz in _OFF:
        c = cell + jnp.array([dx, dy, dz], jnp.int32)
        s = W.break_seconds(w, cfg, c[0], c[1], c[2])
        ok = W.solid(w, cfg, c[0], c[1], c[2]) & (s > 0) & (s < cfg.strong_break_seconds)
        w = _set(w, cfg, c, C.AIR, ok, True); n = n + ok.astype(jnp.int32)
    return w, n

def blast_damage(d):
    """Arena.blastDamage: floor((i^2 + i) / 2 * 7 * R + 1), i = max(0, 1 - d / R)."""
    i = jnp.maximum(0.0, 1 - d / BLAST_HURT_R)
    return jnp.floor((i * i + i) / 2 * 7 * BLAST_HURT_R + 1)

def free_stale(w, keep_mask):
    """Free break slots not in keep_mask (bool[NBRK]), e.g. progress nobody touched for coopDecay."""
    return w._replace(brk_on=w.brk_on & keep_mask, brk_prog=jnp.where(keep_mask, w.brk_prog, 0.0))

def restore(w, cfg):
    """Arena.restoreEcho: undo the change log newest first, then clear the log and every break slot. (cfg needed for the grid origin.)"""
    def body(j, w):
        i = C.NCHG - 1 - j
        c = w.chg_cell[i]; ok = i < w.chg_n
        x, z, y = jnp.clip(c[0] - cfg.x0, 0, cfg.W - 1), jnp.clip(c[2] - cfg.z0, 0, cfg.D - 1), jnp.clip(c[1] - C.Y0, 0, C.H - 1)
        return write(w, cfg, x, z, y, w.chg_old[i], ok)
    w = jax.lax.fori_loop(0, C.NCHG, body, w)
    return w._replace(chg_n=jnp.zeros_like(w.chg_n), brk_on=jnp.zeros_like(w.brk_on), brk_prog=jnp.zeros_like(w.brk_prog))
