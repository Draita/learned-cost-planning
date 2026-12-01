"""Warm start: behaviour-clone the current hunter from shadow-mode experience (Arena -Darena.mappo.mode=shadow: the planner decides, the files hold the exact actor inputs
and the candidate the planner's own first step matched). Masked cross-entropy for the actor (softmax over the offered candidates), Monte-Carlo returns for the critic.
  python bc.py --gen DIR [DIR ...] --out weights-00.json [--ckpt ckpt.pt]
Prints the held-out top-1 agreement with the planner and the agreement of a uniform actor (the chance baseline).
"""
import argparse, json, os, sys, time, numpy as np, torch
import net as N, data as D
from train import seg_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(N.HERE, "mappo.json")); ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--ckpt"); ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.cfg)); bc = cfg["bc"]
    torch.manual_seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    parts = [D.build(g, cfg) for g in a.gen]
    parts = [p for p in parts if p[0] is not None]
    if not parts: sys.exit("no decisions in " + str(a.gen))
    d = parts[0][0] if len(parts) == 1 else merge([p[0] for p in parts])
    n = len(d["n"])
    St = N.t_torch(torch.tensor(d["s"], device=dev)); Ct = N.t_torch(torch.tensor(d["c"], device=dev))
    X = torch.tensor(d["x"], device=dev); tx = torch.cat([N.t_torch(X), torch.isnan(X).float()], 1); del X
    kind = torch.tensor(d["kind"], device=dev); off = torch.tensor(d["off"], device=dev); cnt = torch.tensor(d["n"], device=dev).long(); ch = torch.tensor(d["chosen"], device=dev).long()
    actor = N.actor(cfg["hidden"]).to(dev); critic = N.critic(cfg["hidden"]).to(dev)
    # decisions are split by whole trajectory so the held-out score is honest
    tr = d["traj"]; rng = np.random.default_rng(cfg["seed"]); hold = rng.random(len(tr)) < bc["holdout"]
    is_hold = np.zeros(n, bool)
    for (st, ln), h in zip(tr, hold):
        if h: is_hold[st:st + ln] = True
    tri = torch.tensor(np.where(~is_hold)[0], device=dev); hoi = torch.tensor(np.where(is_hold)[0], device=dev)
    # critic target: discounted return of the shared reward (GAE with v = 0, lambda = 1)
    ret = torch.tensor(D.gae(d["rew"], d["dt"], d["last"], np.zeros(n), tr, cfg["gamma"], 1.0), device=dev).float()
    oa = torch.optim.Adam(actor.parameters(), lr=bc["lr"]); oc = torch.optim.Adam(critic.parameters(), lr=bc["lr"])
    mb = bc["minibatch"]

    def agree(idx):
        if len(idx) == 0: return float("nan"), float("nan"), float("nan")
        hits = nll = uni = 0.0
        with torch.no_grad():
            for i in range(0, len(idx), 65536):
                sel = idx[i:i + 65536]
                lp, _, _ = seg_forward(actor, St, kind, tx, off, cnt, ch, sel, dev)
                nll += float(-lp.sum()); uni += float((1.0 / cnt[sel].float()).sum())
        return nll / len(idx), uni / len(idx)
    def top1(idx):
        if len(idx) == 0: return float("nan")
        ok = 0
        with torch.no_grad():
            for i in range(0, len(idx), 16384):
                sel = idx[i:i + 16384]
                c = cnt[sel]; B = len(sel)
                rep = torch.repeat_interleave(torch.arange(B, device=dev), c); first = torch.cumsum(c, 0) - c
                cidx = off[sel][rep] + torch.arange(int(c.sum()), device=dev) - first[rep]
                z = actor(torch.cat([St[sel][rep], tx[cidx], torch.nn.functional.one_hot(kind[cidx], N.KINDS).float()], 1)).squeeze(1)
                best = torch.full((B,), -1e30, device=dev).scatter_reduce(0, rep, z, "amax")
                # argmax index within each decision
                pos = torch.arange(len(z), device=dev) - first[rep]
                arg = torch.zeros(B, dtype=torch.long, device=dev).scatter_reduce(0, rep, torch.where(z >= best[rep], pos, torch.full_like(pos, 1 << 30)), "amin", include_self=False)
                ok += int((arg == ch[sel]).sum())
        return ok / len(idx)
    t0 = time.time()
    for ep in range(bc["epochs"]):
        perm = tri[torch.randperm(len(tri), device=dev)]
        for i in range(0, len(perm), mb):
            sel = perm[i:i + mb]
            lp, _, _ = seg_forward(actor, St, kind, tx, off, cnt, ch, sel, dev)
            loss = -lp.mean(); oa.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); oa.step()
            vl = ((critic(Ct[sel]).squeeze(1) - ret[sel]) ** 2).mean(); oc.zero_grad(); vl.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); oc.step()
        if ep % 5 == 4 or ep == bc["epochs"] - 1:
            tn, un = agree(tri); hn, hu = agree(hoi)
            print(f"epoch {ep + 1}: train nll {tn:.3f} (uniform {un:.3f}) | held-out nll {hn:.3f}, top1 {top1(hoi):.3f}, uniform-actor prob of planner pick {hu:.3f}", flush=True)
    for p in list(actor.parameters()) + list(critic.parameters()):
        if not torch.isfinite(p).all(): sys.exit("NaN weights")
    N.export(actor, a.out)
    if a.ckpt: torch.save({"critic": critic.state_dict(), "opt_c": oc.state_dict()}, a.ckpt)
    print(json.dumps({"decisions": n, "rounds": sum(p[1]["rounds"] for p in parts), "mean_cands": float(d["n"].mean()), "heldout_top1": top1(hoi), "chance_top1": float((1 / d["n"][is_hold]).mean()) if is_hold.any() else None, "secs": round(time.time() - t0, 1)}))


def merge(ds):
    out = {k: np.concatenate([x[k] for x in ds]) for k in ["s", "c", "n", "chosen", "logp", "rew", "dt", "last", "tick", "kind", "x"]}
    base = 0; tr = []; offs = []; coff = 0
    for x in ds:
        tr.append(x["traj"] + base); offs.append(x["off"] + coff); base += len(x["n"]); coff += len(x["kind"])
    out["traj"] = np.concatenate(tr); out["off"] = np.concatenate(offs)
    return out


if __name__ == "__main__":
    main()
