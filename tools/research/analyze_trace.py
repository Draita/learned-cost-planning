#!/usr/bin/env python3
"""Analyze <world>/echo_entity/research_trace.csv: why Echoes rarely attack, never together.

Usage: analyze_trace.py TRACE.csv [more.csv ...] [--json] [--near 12] [--gap 200]

Suppression funnel (per echo-second, only seconds where the Echo saw a player):
  saw -> wanted hunt -> pressure allowed -> plan reaches player -> in reach -> struck
each stage lost is attributed to the gate that stopped it. Coordination metrics are per encounter
(a run of rows with an Echo hunting or near a player, split by --gap ticks of quiet).
Rows are sampled (every 5 ticks plus events), so seconds are approximate.
"""
import argparse, csv, json, statistics, sys
from collections import Counter, defaultdict

STAGES = ["saw", "wanted", "allowed", "plan", "reach", "struck"]


def f(row, k, d=float("nan")):
    v = row.get(k, "")
    try:
        return float(v) if v != "" else d
    except ValueError:
        return d


def b(row, k):
    return row.get(k, "") in ("1", "true", "True")


def load(paths):
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("tick", "").isdigit():
                    r["_t"] = int(r["tick"])
                    rows.append(r)
    rows.sort(key=lambda r: r["_t"])
    return rows


def has_attack(plan):
    return any(s.split("/")[0] in ("attack", "chase") for s in plan.split(">")) if plan else False


def stage_flags(rs):
    """One echo-second -> (set of stages reached, reason it stopped at the next one)."""
    seen = any(b(r, "seen") for r in rs)
    if not seen:
        return None, None
    hunting = any(r["activity"] == "HUNT" for r in rs)
    wanted = hunting or any(b(r, "approved") or r["pressure"] in ("allow", "deny") for r in rs)
    allowed = hunting or any(b(r, "approved") or r["pressure"] == "allow" for r in rs)
    plan = any(r["activity"] == "HUNT" and has_attack(r["plan"]) for r in rs)
    reach = any(b(r, "in_reach") for r in rs)
    struck = any(b(r, "strike") or b(r, "landed") for r in rs)
    got = ["saw"] + [n for n, ok in zip(STAGES[1:], [wanted, allowed, plan, reach, struck]) if ok]
    # the funnel is a chain: a later stage only counts when every earlier one was reached
    chain = []
    for n, ok in zip(STAGES, [True, wanted, allowed, plan, reach, struck]):
        if not ok:
            break
        chain.append(n)
    if len(chain) == len(STAGES):
        return chain, None
    nxt = STAGES[len(chain)]
    return chain, reason(nxt, rs)


def reason(stage, rs):
    c = Counter()
    for r in rs:
        if stage == "wanted":
            if r["pressure"] == "roll-no":
                c["roll lost (chance %s)" % (r["chance"] or "?")] += 1
            elif f(r, "zone") > 1 and not b(r, "licensed"):
                c["outside territory, unlicensed"] += 1
            elif not b(r, "known"):
                c["player not known"] += 1
            else:
                c["activity " + (r["activity"] or "?")] += 1
        elif stage == "allowed":
            c[r["veto"] or "denied (no veto logged)"] += 1
        elif stage == "plan":
            if r["activity"] != "HUNT":
                c["not hunting (" + (r["activity"] or "?") + ")"] += 1
            elif not r["plan"]:
                c["no plan"] += 1
            elif not has_attack(r["plan"]):
                c["plan has no attack step (" + (r["goal"] or "?") + ")"] += 1
            else:
                c["other"] += 1
        elif stage == "reach":
            if not b(r, "has_path") and not b(r, "in_reach"):
                c["no path"] += 1
            else:
                c["not close enough (dist>%s)" % "reach"] += 1
        elif stage == "struck":
            if b(r, "hold_fire"):
                c["hold fire: " + (r["may_reason"] or r["may"] or "not cleared")] += 1
            elif r["may"] == "deny":
                c["mayStrike denied: " + r["may_reason"]] += 1
            else:
                c["intent " + (r["intent"] or "none") + ", plan " + (r["goal"] or "none")] += 1
    return c.most_common(1)[0][0] if c else "unknown"


def funnel(rows):
    secs = defaultdict(list)
    for r in rows:
        secs[(r["echo"], r["_t"] // 20)].append(r)
    reached = Counter()
    drops = {s: Counter() for s in STAGES}
    for rs in secs.values():
        chain, why = stage_flags(rs)
        if chain is None:
            continue
        for n in chain:
            reached[n] += 1
        if why is not None:
            drops[STAGES[len(chain)]][why] += 1
    return reached, drops, len(secs)


def encounters(rows, near, gap):
    """Per player: runs of rows where some Echo hunts or is within `near` blocks, split by `gap` quiet ticks."""
    by = defaultdict(list)
    for r in rows:
        if r["activity"] == "HUNT" or f(r, "dist") <= near:
            by[r["player"]].append(r)
    out = []
    for pl, rs in by.items():
        cur = [rs[0]]
        for r in rs[1:]:
            if r["_t"] - cur[-1]["_t"] > gap:
                out.append((pl, cur))
                cur = []
            cur.append(r)
        out.append((pl, cur))
    return out


def circ_spread(angles):
    """Smallest arc (degrees) holding every angle."""
    a = sorted(x % 360 for x in angles)
    if len(a) < 2:
        return 0.0
    gaps = [a[i + 1] - a[i] for i in range(len(a) - 1)] + [a[0] + 360 - a[-1]]
    return 360 - max(gaps)


def med(xs):
    xs = [x for x in xs if x == x]
    return statistics.median(xs) if xs else None


def coordination(rows, near, gap):
    enc = encounters(rows, near, gap)
    arrivals, ang, dur, gaps, multi, with_strike = [], [], [], [], 0, 0
    windows = defaultdict(set)  # (player, 1s window) -> echoes striking
    backs = [0, 0]
    prev = {}
    for r in rows:  # strike onsets, one per attack run
        k = r["echo"]
        s = b(r, "strike")
        if s and not prev.get(k):
            windows[(r["player"], r["_t"] // 20)].add(k)
        prev[k] = s
        if b(r, "landed"):
            backs[1] += 1
            if abs(f(r, "bearing", 0)) > 90:
                backs[0] += 1
    for pl, rs in enc:
        t0, t1 = rs[0]["_t"], rs[-1]["_t"]
        dur.append((t1 - t0) / 20)
        first = {}
        for r in rs:
            if f(r, "dist") <= near and r["echo"] not in first:
                first[r["echo"]] = r["_t"]
        if len(first) >= 2:
            arrivals.append((max(first.values()) - min(first.values())) / 20)
        ticks = defaultdict(list)
        for r in rs:
            if f(r, "dist") <= near and r["bearing"] != "":
                ticks[r["_t"] // 5].append(f(r, "bearing"))
        sp = [circ_spread(v) for v in ticks.values() if len(v) >= 2]
        if sp:
            ang.append(statistics.mean(sp))
        st = sorted(r["_t"] for r in rs if b(r, "strike"))
        if st:
            with_strike += 1
        edges = [t0] + st + [t1]
        gaps.append(max(y - x for x, y in zip(edges, edges[1:])) / 20)
        if len({r["echo"] for r in rs if b(r, "strike")}) >= 2:
            multi += 1
    nwin = len(windows)
    return {
        "encounters": len(enc),
        "encounters_with_strike": with_strike,
        "encounters_two_echoes_struck": multi,
        "arrival_spread_s_median": med(arrivals),
        "arrival_spread_s_max": max(arrivals) if arrivals else None,
        "angular_spread_deg_median": med(ang),
        "strike_windows": nwin,
        "strike_windows_multi_echo_pct": round(100 * sum(len(v) >= 2 for v in windows.values()) / nwin, 1) if nwin else None,
        "landed_hits": backs[1],
        "back_hit_pct": round(100 * backs[0] / backs[1], 1) if backs[1] else None,
        "longest_unattacked_gap_s": max(gaps) if gaps else None,
        "median_unattacked_gap_s": med(gaps),
        "fight_duration_s_median": med(dur),
        "fight_duration_s_max": max(dur) if dur else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", nargs="+")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--near", type=float, default=12, help="blocks counted as at the player")
    ap.add_argument("--gap", type=int, default=200, help="quiet ticks that end an encounter")
    a = ap.parse_args()
    rows = load(a.trace)
    if not rows:
        print("no rows", file=sys.stderr)
        return 1
    reached, drops, nsec = funnel(rows)
    coord = coordination(rows, a.near, a.gap)
    res = {
        "rows": len(rows), "echoes": len({r["echo"] for r in rows}), "echo_seconds": nsec,
        "funnel": [{"stage": s, "echo_seconds": reached[s],
                    "pct_of_saw": round(100 * reached[s] / reached["saw"], 1) if reached["saw"] else None,
                    "lost_here": dict(drops[STAGES[i + 1]].most_common(5)) if i + 1 < len(STAGES) else {}}
                   for i, s in enumerate(STAGES)],
        "coordination": coord,
    }
    if a.json:
        print(json.dumps(res, indent=1))
        return 0
    print("rows %d  echoes %d  echo-seconds %d" % (res["rows"], res["echoes"], nsec))
    print("%-8s %8s %7s  %s" % ("stage", "secs", "%saw", "top reasons the NEXT stage was missed"))
    for i, st in enumerate(res["funnel"]):
        why = "; ".join("%s x%d" % kv for kv in list(st["lost_here"].items())[:3])
        print("%-8s %8d %7s  %s" % (st["stage"], st["echo_seconds"], "" if st["pct_of_saw"] is None else "%.1f" % st["pct_of_saw"], why))
    print("coordination")
    for k, v in coord.items():
        print("  %-32s %s" % (k, "-" if v is None else round(v, 2) if isinstance(v, float) else v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
