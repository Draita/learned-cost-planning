"""Summarise post_contact.py timelines: first hit -> end, hits, melee/rock, hit cadence, hp trajectory, outcome. Usage: python post_contact_sum.py f.json [...]"""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    R = json.load(open(f))["rows"]; n = len(R); out = []
    for r in R:
        tl = r["tl"]; hit_steps = [t for t in tl if t[1] > 0]
        fh = hit_steps[0][0] if hit_steps else None
        ev = [x for t in hit_steps for x in t[5]]                       # per-Echo raw damage events (one per Echo per 10-tick step)
        hp = [t[2] for t in tl]; ticks = [t[0] for t in hit_steps]
        gaps = np.diff(ticks) if len(ticks) > 1 else []
        out.append(dict(kill=r["kill"], esc=r["esc"], len=r["len"], fh=fh, nev=len(ev), melee=sum(1 for j, x in ev if x >= 3), rock=sum(1 for j, x in ev if x < 3), raw=sum(t[1] for t in hit_steps),
                        minhp=min(hp) if hp else 20, gaps=list(gaps), hit_steps=len(hit_steps), deaths=sum(t[4] for t in tl), span=(ticks[-1] - ticks[0]) if ticks else 0))
    g = lambda k, m=None: np.array([o[k] for o in out if (m is None or m(o)) and o[k] is not None], float)
    print(f, n, "kill %.3f esc %.3f timeout %.3f" % (g("kill").mean(), g("esc").mean(), 1 - g("kill").mean() - g("esc").mean()))
    for nm, m in (("all", lambda o: True), ("kill", lambda o: o["kill"]), ("esc", lambda o: o["esc"]), ("timeout", lambda o: not o["kill"] and not o["esc"])):
        k = [o for o in out if m(o)]
        if not k: continue
        ge = lambda key, mm=None: np.array([o[key] for o in k if o[key] is not None], float)
        fhv = ge("fh"); allg = np.concatenate([o["gaps"] for o in k]) if any(len(o["gaps"]) for o in k) else np.array([0])
        print("  %-7s n=%d len %.0f firsthit_med %.0f hit-rounds %.2f | Echo-hit events %.1f (melee %.1f rock %.1f) raw %.1f -> hp %.1f | hit-steps %.1f span(first-last hit) %.0f | gap med %.0f p25 %.0f p75 %.0f | minhp %.1f deaths %.2f" % (
            nm, len(k), ge("len").mean(), np.median(fhv) if len(fhv) else -1, np.mean([o["fh"] is not None for o in k]), ge("nev").mean(), ge("melee").mean(), ge("rock").mean(), ge("raw").mean(), ge("raw").mean() * .48,
            ge("hit_steps").mean(), ge("span").mean(), np.median(allg), np.percentile(allg, 25), np.percentile(allg, 75), ge("minhp").mean(), ge("deaths").mean()))
    # contact-no-kill: why rounds end
    cn = [o for o in out if o["fh"] is not None and not o["kill"]]
    print("  contact but no kill: %.2f of rounds; escaped %.2f timeout %.2f" % (len(cn) / n, np.mean([o["esc"] for o in cn]), np.mean([not o["esc"] for o in cn])))
    # burst structure: fraction of hit steps with >=2 Echoes dealing in same step, hits in first 100 ticks after first hit
    b100 = [];
    for r in R:
        hs = [t for t in r["tl"] if t[1] > 0]
        if hs: b100.append(sum(len(t[5]) for t in hs if t[0] - hs[0][0] < 100))
    print("  Echo-hit events within 100 ticks of first hit: %.2f (mean) ; multi-Echo steps share %.2f" % (np.mean(b100), np.mean([len(t[5]) >= 2 for r in R for t in r["tl"] if t[1] > 0])))
