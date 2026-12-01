"""Parse MAPPO1 experience files (see Mappo.java) into flat arrays and SMDP returns."""
import glob, os, struct, numpy as np
from net import SN, CN, KINDS, XN


def parse_file(path):
    buf = open(path, "rb").read()
    assert buf[:6] == b"MAPPO1", path
    xn, sn, cn, kn = struct.unpack_from(">iiii", buf, 6)
    assert (xn, sn, cn, kn) == (XN, SN, CN, KINDS), f"{path}: header {(xn, sn, cn, kn)} != code {(XN, SN, CN, KINDS)}"
    p = 22; N = len(buf)
    rounds = []
    cur = None
    while p < N:
        r = buf[p]; p += 1
        if r == 0x52:  # R
            cur = {"round": struct.unpack_from(">i", buf, p)[0], "D": [], "E": [], "X": {}, "end": None, "kill": 0}; p += 4; rounds.append(cur)
        elif r == 0x5A:  # Z
            cur["end"], cur["kill"] = struct.unpack_from(">ib", buf, p); p += 5
        elif r == 0x45:  # E
            tick, typ, val = struct.unpack_from(">ibf", buf, p); p += 9; cur["E"].append((tick, typ, val))
        elif r == 0x58:  # X
            tick, echo = struct.unpack_from(">ih", buf, p); p += 6; cur["X"][echo] = tick
        elif r == 0x44:  # D
            tick, echo, n, chosen, logp = struct.unpack_from(">ihhhf", buf, p); p += 14
            s = np.frombuffer(buf, ">f4", SN, p); p += 4 * SN
            c = np.frombuffer(buf, ">f4", CN, p); p += 4 * CN
            m = n * (1 + 4 * XN)
            blk = np.frombuffer(buf, np.uint8, m, p).reshape(n, 1 + 4 * XN); p += m
            cur["D"].append((tick, echo, n, chosen, logp, s, c, blk[:, 0], blk[:, 1:]))
        else:
            raise ValueError(f"{path}: bad record {r} at {p - 1}")
    return rounds


def build(gen_dir, cfg):
    """Flat numpy arrays: per decision (s, c, n, off, chosen, logp, rew, dt, last) and per candidate (kind, x), plus round stats."""
    rw = cfg["reward"]; g = cfg["gamma"]
    S, C, Ns, Ch, Lp, Tk, Rew, Dt, Last, KD, XX, traj = [], [], [], [], [], [], [], [], [], [], [], []
    stats = {"rounds": 0, "kills": 0, "events": [0, 0, 0], "decisions": 0, "end_ticks": 0}
    nd = 0
    for f in sorted(glob.glob(os.path.join(gen_dir, "exp-*.bin"))):
        for rd in parse_file(f):
            if rd["end"] is None: continue  # unfinished round (crash): drop
            stats["rounds"] += 1; stats["kills"] += rd["kill"]; stats["end_ticks"] += rd["end"]
            ev = np.array(rd["E"], dtype=np.float64).reshape(-1, 3)
            for _, ty, _ in rd["E"]: stats["events"][ty] += 1
            per = {}
            for d in rd["D"]: per.setdefault(d[1], []).append(d)
            for echo, ds in per.items():
                ds.sort(key=lambda d: d[0])
                stop = rd["X"].get(echo, rd["end"]) + 1  # an Echo's trajectory ends when it dies, else with the round
                start = nd
                for k, d in enumerate(ds):
                    tick, _, n, chosen, logp, s, c, kind, x = d
                    nxt = max(ds[k + 1][0] if k + 1 < len(ds) else stop, tick + 1)
                    m = (ev[:, 0] >= tick) & (ev[:, 0] < nxt)
                    r = 0.0
                    for t_e, ty, v in ev[m]:
                        val = (rw["damage"] * v) if ty == 0 else rw["kill"] if ty == 1 else rw["echoDeath"]
                        r += val * g ** ((t_e - tick) / 20.0)
                    r -= rw["timeCostPerSec"] * (nxt - tick) / 20.0
                    S.append(s); C.append(c); Ns.append(n); Ch.append(chosen); Lp.append(logp); Tk.append(tick)
                    Rew.append(r); Dt.append((nxt - tick) / 20.0); Last.append(k + 1 == len(ds))
                    KD.append(kind); XX.append(x)
                    nd += 1
                traj.append((start, nd - start))
    stats["decisions"] = nd
    if nd == 0: return None, stats
    a = {
        "s": np.stack(S).astype(np.float32), "c": np.stack(C).astype(np.float32), "n": np.array(Ns, np.int32), "chosen": np.array(Ch, np.int32),
        "logp": np.array(Lp, np.float32), "rew": np.array(Rew, np.float64), "dt": np.array(Dt, np.float64), "last": np.array(Last, bool), "tick": np.array(Tk),
        "kind": np.concatenate(KD).astype(np.int64), "x": np.concatenate(XX).copy().view(">f4").astype(np.float32), "traj": np.array(traj, np.int64),
    }
    a["off"] = np.concatenate([[0], np.cumsum(a["n"])[:-1]]).astype(np.int64)
    return a, stats


def gae(rew, dt, last, v, traj, gamma, lam):
    """Per-trajectory SMDP GAE: delta = r + gamma^dt V' - V (V' = 0 after the last decision, a death / round end counted terminal), A = delta + gamma^dt lam A'."""
    adv = np.zeros_like(rew)
    for st, ln in traj:
        acc = 0.0
        for k in range(st + ln - 1, st - 1, -1):
            gd = gamma ** dt[k]
            nv = 0.0 if last[k] else v[k + 1]
            acc = rew[k] + gd * nv - v[k] + (0.0 if last[k] else gd * lam * acc)
            adv[k] = acc
    return adv
