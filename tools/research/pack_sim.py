"""Fast vectorised pack-fight sim: 1 player vs 4 Echoes, coordination policies. Run: python pack_sim.py [seeds]
Gate constants mirror Java: Pressure.Limits.DEFAULT (perPlayer 2, warning 60t; core zone z<=0 has no cap/quiet),
Activity.Opportunity(1200, .8) in goapmod.Behaviour, TERRITORY 64 / CHASE_MAX 128 (pack engages inside core)."""
import sys
import numpy as np

E = 4; TICKS = 1200; WARNING = 60            # Pressure.Limits.warning
PER_PLAYER_CAP = 2                            # Limits.perPlayer (border zone, not core)
DICE = 0.8 * 0.75                             # Opportunity base .8 * hunger(>=.5, ~.75) * hp 1 * budget 1 (core)
NOTICE_SPREAD = 200                           # ticks over which independent Echoes begin (P0)
ESPEED = 0.24                                 # blocks/tick (4.8 b/s vs player 4.3; player stands and fights)
REACH, ECD, PCD, IFR = 3.0, 20, 12, 10        # reach, echo cooldown 1s, sword cooldown 0.6s, invuln frames
TURN = np.radians(15)                         # player turn rate/tick (300 deg/s)
CONE = np.radians(60); RING = 5.0
SLOTS = np.radians([0, 120, -120, 180])
POLICIES = ["P0", "P0cap2", "P1", "P2", "P3k1", "P3k2", "P4k1", "P4k2"]
GEAR = {"iron": (6.0, 0.6), "stone": (5.0, 0.0)}   # sword dmg, damage absorbed fraction


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def run(policy, ehp=20, edmg=3, gear="iron", N=1000, seed=0):
    rng = np.random.default_rng(seed)
    sd, absorb = GEAR[gear]
    k = 1 if "k1" in policy else 2
    ang0 = rng.uniform(-np.pi, np.pi, N)[:, None] + rng.uniform(-.8, .8, (N, E))   # pack comes from one side
    r0 = rng.uniform(24, 32, (N, E))
    ex, ey = r0 * np.cos(ang0), r0 * np.sin(ang0)
    hp = np.full((N, E), float(ehp)); alive = np.ones((N, E), bool)
    cd = rng.integers(0, ECD, (N, E)).astype(float)
    p0 = policy.startswith("P0")
    if p0:
        joined = rng.random((N, E)) < DICE
        if policy == "P0cap2":
            joined &= np.cumsum(joined, 1) <= PER_PLAYER_CAP
        start = np.where(joined, rng.integers(0, NOTICE_SPREAD, (N, E)), 10**9)
    else:
        joined = np.ones((N, E), bool)
        start = np.zeros((N, E)) + rng.integers(0, 20, (N, 1))
    warn = start.min(1)
    f = rng.uniform(-np.pi, np.pi, N); php = np.full(N, 20.0); pcd = np.zeros(N); pif = np.zeros(N)
    go = np.zeros(N, bool); tok = np.zeros((N, E), bool)
    done = ~joined.any(1); endt = np.full(N, TICKS); won = np.zeros(N, bool)
    first_arr = np.full((N, E), np.inf); attacks = np.zeros(N); back = np.zeros(N)
    buckets = np.zeros((N, TICKS // 20 + 2)); ang_sum = np.zeros(N); ang_n = np.zeros(N)
    t_first = np.full(N, np.inf); t_quiet = np.zeros(N); t_eng = np.zeros(N)
    idx = np.arange(N)
    ones = np.ones((N, E), bool)
    for t in range(TICKS):
        if done.all():
            break
        live = joined & alive & (t >= start) & ~done[:, None]
        d = np.hypot(ex, ey) + 1e-9; b = np.arctan2(ey, ex); rel = wrap(b - f[:, None])
        # ---- echo intent: strike (may attack), tgt_player (move at player) else hold/orbit/slot point
        if p0 or policy == "P1":
            strike = ones; tgt_player = ones; tx = ty = np.zeros((N, E))
        elif policy == "P2":
            inring = (d <= RING + .5) | ~live
            go |= (inring.all(1) & live.any(1))
            strike = tgt_player = go[:, None] & ones
            tx, ty = RING * np.cos(b), RING * np.sin(b)
        else:
            tok &= live
            free = k - tok.sum(1)
            pri = np.where(np.abs(rel) > np.pi / 2, -100.0, 0.0) if policy.startswith("P4") else 0.0
            score = np.where(live & ~tok, d + pri + np.where(cd > 0, 8, 0), np.inf)
            order = np.argsort(score, 1)
            for j in range(E):
                col = order[:, j]; ok = (free > 0) & np.isfinite(score[idx, col])
                tok[idx[ok], col[ok]] = True; free = free - ok
            strike = tgt_player = tok
            if policy.startswith("P3"):
                a = b + .5; tx, ty = RING * np.cos(a), RING * np.sin(a)
            else:
                sl = f[:, None] + SLOTS[None, :]; rr = np.where(np.arange(E) == 0, 4.0, RING)[None, :]
                tx, ty = rr * np.cos(sl), rr * np.sin(sl)
        tx = np.where(tgt_player, 0, tx); ty = np.where(tgt_player, 0, ty)
        vx, vy = tx - ex, ty - ey; vd = np.hypot(vx, vy) + 1e-9
        stop = np.where(tgt_player, 1.5, 0.0)
        step = np.clip(vd - stop, 0, ESPEED) * live
        ex = ex + vx / vd * step; ey = ey + vy / vd * step
        d = np.hypot(ex, ey) + 1e-9; b = np.arctan2(ey, ex); rel = wrap(b - f[:, None])
        # ---- metrics bookkeeping
        arr = live & (d <= REACH + .5) & np.isinf(first_arr); first_arr[arr] = t
        eng = live.any(1) & ~done
        t_first = np.where(eng & np.isinf(t_first), t, t_first)
        engaged = eng & (t >= t_first)
        t_eng += engaged; t_quiet += engaged & ~(live & (d <= REACH)).any(1)
        near = live & (d <= 8); n = near.sum(1); m2 = (n >= 2) & ~done
        if m2.any():
            c = (np.cos(b) * near).sum(1); s = (np.sin(b) * near).sum(1)
            R = np.clip(np.hypot(c, s) / np.maximum(n, 1), .01, 1)
            ang_sum += np.where(m2, np.degrees(np.sqrt(-2 * np.log(R))), 0); ang_n += m2
        # ---- echo attacks
        cd = np.maximum(cd - 1, 0); pif = np.maximum(pif - 1, 0)
        att = live & strike & (d <= REACH) & (cd <= 0) & (t >= warn + WARNING)[:, None]
        cd[att] = ECD
        anyatt = att.any(1)
        na = att.sum(1)
        attacks += na; back += (att & (np.abs(rel) > np.pi / 2)).sum(1)
        buckets[:, t // 20] += na
        landed = anyatt & (pif <= 0)
        php -= np.where(landed, edmg * (1 - absorb), 0); pif[landed] = IFR
        tok &= ~att
        # ---- player: attack then turn
        pcd = np.maximum(pcd - 1, 0)
        cand = live & (d <= REACH) & (np.abs(rel) <= CONE)
        dd = np.where(cand, d, np.inf); tgt = dd.argmin(1)
        can = np.isfinite(dd[idx, tgt]) & (pcd <= 0) & ~done
        hp[idx[can], tgt[can]] -= sd; pcd[can] = PCD
        ex[idx[can], tgt[can]] += np.cos(b[idx, tgt])[can]; ey[idx[can], tgt[can]] += np.sin(b[idx, tgt])[can]
        alive &= ~(hp <= 0)
        want = np.where(live & alive & (d <= 6), d, np.where(live & alive, d + 100, np.inf))
        wt = want.argmin(1); has = np.isfinite(want[idx, wt])
        da = wrap(b[idx, wt] - f)
        f = np.where(has & ~done, f + np.clip(da, -TURN, TURN), f)
        # ---- end
        pdead = php <= 0
        allgone = ~(joined & alive).any(1)
        fin = (pdead | allgone) & ~done
        won |= fin & ~pdead; endt = np.where(fin, t, endt); done |= fin
    m = joined.any(1)
    sync = (buckets * (buckets >= 2)).sum(1) / np.maximum(buckets.sum(1), 1)
    arrived = np.isfinite(first_arr).sum(1) >= 2
    fa = np.where(np.isfinite(first_arr), first_arr, np.nan)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        spread = (np.nanmax(fa, 1) - np.nanmin(fa, 1)) / 20

    def mean(x, mask=m):
        x = x[mask]; x = x[np.isfinite(x)]
        return float(x.mean()) if len(x) else float("nan")
    return dict(win=float(won[m].mean()), ttk=mean(endt / 20, m & won),
                edeath=mean((joined & ~alive).sum(1).astype(float)), joined=mean(joined.sum(1).astype(float)),
                spread=mean(spread, m & arrived), angle=mean(ang_sum / np.maximum(ang_n, 1), m & (ang_n > 0)),
                sync=mean(sync, m & (attacks > 0)), back=float(back[m].sum() / max(attacks[m].sum(), 1)),
                quiet=mean(t_quiet / np.maximum(t_eng, 1), m & (t_eng > 0)),
                hpleft=mean(np.maximum(php, 0), m & won))


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    out = ["# Pack sim results\n", f"{N} seeds per cell. Generated by echo_entity/tools/research/pack_sim.py.\n",
           "## Baseline stats (echo hp20 dmg3)\n",
           "| policy | gear | win% | ttk s | echo deaths | joined | arrival spread s | angle spread deg | sync strikes% | back-hit% | un-attacked% | hp left (wins) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in POLICIES:
        for g in GEAR:
            r = run(p, 20, 3, g, N)
            out.append(f"| {p} | {g} | {r['win']*100:.0f} | {r['ttk']:.1f} | {r['edeath']:.2f} | {r['joined']:.2f} | {r['spread']:.1f} | {r['angle']:.0f} | {r['sync']*100:.0f} | {r['back']*100:.0f} | {r['quiet']*100:.0f} | {r['hpleft']:.1f} |")
    out += ["\n## Win% grid: iron / stone, rows echo hp, cols echo dmg\n", "| policy | hp \\ dmg | 3 | 4 | 6 |", "|---|---|---|---|---|"]
    for p in POLICIES:
        for hp in (20, 30, 40):
            cells = []
            for dm in (3, 4, 6):
                a = run(p, hp, dm, "iron", N)["win"]; s = run(p, hp, dm, "stone", N)["win"]
                cells.append(f"{a*100:.0f} / {s*100:.0f}")
            out.append(f"| {p} | {hp} | " + " | ".join(cells) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
