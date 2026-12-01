"""One MAPPO generation: read experience, PPO-update actor + centralised critic, write next weights.

  python train.py --init W.json                          write an initial actor (and ckpt)
  python train.py --gen DIR --weights W_g.json --out W_g+1.json [--ckpt ckpt.pt] [--stats stats.csv]
"""
import argparse, json, os, sys, time, numpy as np, torch
import net as N
import data as D


def _dist(net, inp, rep, B, dev):
    z = net(inp).squeeze(1)
    m = torch.full((B,), -1e30, device=dev).scatter_reduce(0, rep, z, "amax")
    sm = torch.zeros(B, device=dev).index_add_(0, rep, torch.exp(z - m[rep]))
    lse = m + torch.log(sm)
    return z, lse, z - lse[rep]


def seg_forward(actor, st, kind_t, tx_cat, off, cnt, chosen, sel, dev, ref=None):
    """Per-decision log-softmax over candidates, for decisions `sel`. Returns logp(chosen), entropy, KL(ref || actor) (zeros without ref)."""
    c = cnt[sel]; B = len(sel)
    rep = torch.repeat_interleave(torch.arange(B, device=dev), c)
    first = torch.cumsum(c, 0) - c
    pos = torch.arange(int(c.sum()), device=dev) - first[rep]
    cidx = off[sel][rep] + pos
    inp = torch.cat([st[sel][rep], tx_cat[cidx], torch.nn.functional.one_hot(kind_t[cidx], N.KINDS).float()], 1)
    z, lse, lp = _dist(actor, inp, rep, B, dev)
    pick = z[first + chosen[sel]] - lse
    ent = -torch.zeros(B, device=dev).index_add_(0, rep, torch.exp(lp) * lp)
    kl = torch.zeros(B, device=dev)
    if ref is not None:
        with torch.no_grad(): _, _, lr = _dist(ref, inp, rep, B, dev)
        kl = torch.zeros(B, device=dev).index_add_(0, rep, torch.exp(lr) * (lr - lp))
    return pick, ent, kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(N.HERE, "mappo.json"))
    ap.add_argument("--init"); ap.add_argument("--gen"); ap.add_argument("--weights"); ap.add_argument("--out")
    ap.add_argument("--ckpt"); ap.add_argument("--bc"); ap.add_argument("--genindex", type=int, default=0); ap.add_argument("--stats"); ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    actor = N.actor(cfg["hidden"]).to(dev); critic = N.critic(cfg["hidden"]).to(dev)
    if a.init:
        N.export(actor, a.init); print("init", a.init, "in", N.IN); return
    N.load(actor, a.weights)
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg["lr"], eps=1e-5); opt_c = torch.optim.Adam(critic.parameters(), lr=cfg["lr"], eps=1e-5)
    if a.ckpt and os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location=dev)
        critic.load_state_dict(ck["critic"]); opt_c.load_state_dict(ck["opt_c"])
        if "opt_a" in ck: opt_a.load_state_dict(ck["opt_a"])
    ref = None; klc = 0.0
    if a.bc and cfg.get("klBc", 0) > 0:
        ref = N.actor(cfg["hidden"]).to(dev); N.load(ref, a.bc); ref.eval()
        klc = cfg["klBc"] * cfg.get("klDecay", 0.7) ** a.genindex
    t0 = time.time()
    d, st = D.build(a.gen, cfg)
    row = {"rounds": st["rounds"], "kills": st["kills"], "decisions": st["decisions"], "echo_deaths": st["events"][2], "dmg_events": st["events"][0],
           "mean_round_s": st["end_ticks"] / max(1, st["rounds"]) / 20, "parse_s": round(time.time() - t0, 1)}
    if d is None:
        print("no decisions", row); sys.exit(2)
    n = len(d["n"])
    S = torch.tensor(d["s"], device=dev); C = torch.tensor(d["c"], device=dev)
    St = N.t_torch(S)
    X = torch.tensor(d["x"], device=dev)
    tx_cat = torch.cat([N.t_torch(X), torch.isnan(X).float()], 1); del X
    kind_t = torch.tensor(d["kind"], device=dev); off = torch.tensor(d["off"], device=dev); cnt = torch.tensor(d["n"], device=dev).long()
    chosen = torch.tensor(d["chosen"], device=dev).long(); logp_old_java = torch.tensor(d["logp"], device=dev)
    Ct = N.t_torch(C)
    # values and advantages with the critic as it stands
    with torch.no_grad():
        v = torch.cat([critic(Ct[i:i + 65536]).squeeze(1) for i in range(0, n, 65536)]).double().cpu().numpy()
        # logp under the current actor (must equal Java's logp: same weights, float32 vs double)
        allsel = torch.arange(n, device=dev)
        lp0 = torch.cat([seg_forward(actor, St, kind_t, tx_cat, off, cnt, chosen, allsel[i:i + 65536], dev)[0] for i in range(0, n, 65536)])
    row["logp_java_diff_max"] = float((lp0 - logp_old_java).abs().max()); row["logp_java_diff_mean"] = float((lp0 - logp_old_java).abs().mean())
    adv = D.gae(d["rew"], d["dt"], d["last"], v, d["traj"], cfg["gamma"], cfg["lambda"])
    ret = adv + v
    row["kl_coef"] = klc; row["ret_mean"] = float(ret.mean()); row["ret_std"] = float(ret.std()); row["rew_mean"] = float(d["rew"].mean()); row["adv_std"] = float(adv.std())
    adv_n = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8), device=dev).float(); ret_t = torch.tensor(ret, device=dev).float()
    lp_old = logp_old_java  # behaviour policy's own record; the diff above bounds float error
    mb = cfg["minibatch"]; clipf = []; klbcs = []; kls = []; ents = []; pls = []; vls = []
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, mb):
            sel = perm[i:i + mb]
            lp, ent, klbc = seg_forward(actor, St, kind_t, tx_cat, off, cnt, chosen, sel, dev, ref)
            ratio = torch.exp(lp - lp_old[sel])
            pl = -torch.min(ratio * adv_n[sel], torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv_n[sel]).mean()
            loss_a = pl - cfg["entropy"] * ent.mean()
            if cfg.get("entropyFloor"): loss_a = loss_a + cfg.get("entropyFloorCoef", 1.0) * torch.clamp(cfg["entropyFloor"] - ent.mean(), min=0)
            if ref is not None and klc > 0: loss_a = loss_a + klc * klbc.mean()
            opt_a.zero_grad(); loss_a.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg["gradClip"]); opt_a.step()
            vl = ((critic(Ct[sel]).squeeze(1) - ret_t[sel]) ** 2).mean()
            opt_c.zero_grad(); (cfg["valueCoef"] * vl).backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg["gradClip"]); opt_c.step()
            clipf.append(float(((ratio - 1).abs() > cfg["clip"]).float().mean())); kls.append(float((lp_old[sel] - lp).mean()))
            ents.append(float(ent.mean())); klbcs.append(float(klbc.mean().detach())); pls.append(float(pl)); vls.append(float(vl))
    exp_var = 1 - float(np.var(ret - v) / (np.var(ret) + 1e-12))
    row.update(entropy=float(np.mean(ents[:max(1, len(ents) // cfg["epochs"])])), entropy_end=float(np.mean(ents[-max(1, len(ents) // cfg["epochs"]):])),
               kl_bc=float(np.mean(klbcs)) if klbcs else 0.0, approx_kl=float(np.mean(kls)), clipfrac=float(np.mean(clipf)), policy_loss=float(np.mean(pls)), value_loss=float(np.mean(vls)), explained_var=exp_var,
               mean_cands=float(d["n"].mean()), nan_loss=int(any(np.isnan(x) for x in pls + vls)), train_s=round(time.time() - t0, 1), device=str(dev))
    for p in list(actor.parameters()) + list(critic.parameters()):
        if not torch.isfinite(p).all(): row["nan_weights"] = 1; print("NaN weights, not exporting", row); sys.exit(3)
    N.export(actor, a.out)
    if a.ckpt: torch.save({"critic": critic.state_dict(), "opt_c": opt_c.state_dict(), "opt_a": opt_a.state_dict()}, a.ckpt)
    if a.stats:
        new = not os.path.exists(a.stats)
        with open(a.stats, "a") as f:
            if new: f.write(",".join(row) + "\n")
            f.write(",".join(str(round(x, 5)) if isinstance(x, float) else str(x) for x in row.values()) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
