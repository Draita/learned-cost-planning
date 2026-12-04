"""Echo states binned by contact age (JAX): contact = newest own sighting/sound (seen_tick, heard_tick), bins fresh <100 / 100-600 / 600-1200 / >1200 or none; also by the
evidence age the policy sees (S/x evidence_age, includes the director hint). Per bin (and early/late phase, late = round tick >= 900): Echo-steps per round, running action kind shares,
chosen decision kind shares (need decisions), belief error (last-known / hint place vs the true player), distance Echo -> belief, Echo -> player, hint staleness,
and how contact is regained (sight / sound / hint, origin bin, distance). Same flags/args as timing_diag.py. Out: json. Java twin: contact_java.py."""
import argparse, json, os, sys
_LOCK = None
if __name__ == "__main__" and "--gpu-owner" in sys.argv:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from jax_arena import gpu_lock as _gl
    _o = sys.argv[sys.argv.index("--gpu-owner") + 1]; _LOCK = _gl.Lock(_o, _o, pidcheck=True); _LOCK.acquire(wait=True); _LOCK.start_heartbeat()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs, consts as C, player
from jax_arena.state import Cfg
import gap_diag as G
EDGES = np.array([100, 600, 1200]); NBN = 4; BN = ["fresh<100", "100-600", "600-1200", ">1200/none"]; EVE = np.array([100, 600, 1200])
KN = C.KINDS + C.XKINDS; NK = len(KN)

def bin_of(age): return np.searchsorted(EDGES, age, side="right")      # age (ticks, inf = none) -> 0..3

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--worlds", type=int, default=100); ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--maps", type=int, default=8); ap.add_argument("--seed", type=int, default=900000); ap.add_argument("--flags", default="spawn_fix")
    ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--set", default=""); ap.add_argument("--kernels", default="warp"); ap.add_argument("--out"); ap.add_argument("--gpu-owner"); ap.add_argument("--hintc", action="store_true", help="contact age also counts the director hint (Java contact = joinHunt/know too)")
    a = ap.parse_args()
    if _LOCK is not None: import atexit; atexit.register(_LOCK.release)
    fl = {f: True for f in a.flags.split(",") if f}
    ex = {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in a.set.split(",") if kv)}
    cfg = Cfg.load(**ex, terrain="biomes", kernels=a.kernels, hz=20, player_damage=6., dmg_taken=.48, **fl)
    params = obs.load_net_json(a.weights); B = a.worlds
    bank = worldgen.take(worldgen.make_bank(a.seed, a.maps, cfg), np.arange(B) % a.maps)
    key = jax.random.PRNGKey(a.seed)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, B), cfg, bank)
    step = G.build_step(cfg, params, True, player.load_params(a.pparams), True)
    quota = -(-a.rounds // B); cap = quota * (cfg.round_ticks // cfg.decide_every + 2) + 10
    cnt = np.zeros(B, int); rounds = 0; prev = None
    Z = lambda *s: np.zeros(s)
    # [phase, bin]
    n = Z(2, NBN); runk = Z(2, NBN, NK); deck = Z(2, NBN, NK); ndec = Z(2, NBN); dist_p = Z(2, NBN); bel_err = Z(2, NBN); n_bel = Z(2, NBN); d_bel = Z(2, NBN)
    hint_n = Z(2, NBN); hint_err = Z(2, NBN); hint_age = Z(2, NBN); spd = Z(2, NBN); known = Z(2, NBN); ev_dec = Z(2, NBN); n_ev = Z(2, NBN); offk = Z(2, NBN, NK); dwait = Z(2, NBN)
    regain = Z(2, NBN, 4); regain_d = Z(2, NBN, 4); regain_n = Z(2, NBN)          # origin bin (1..3 meaningful), source: sight / sound / hint / other
    hb = lambda t: 0
    for i in range(cap):
        key, k = jax.random.split(key)
        ec = st.echoes; clk = np.asarray(st.clock); rs = np.asarray(st.round_start); rl = clk - rs
        al = np.asarray(ec.alive); pos = np.asarray(ec.pos); pp = np.asarray(st.players.pos[:, 0]); sk = np.asarray(ec.seen_tick); ht = np.asarray(ec.heard_tick)
        sd = np.asarray(ec.seen_direct); sps = np.asarray(ec.seen_pos); ak = np.asarray(ec.act_kind)
        hn = np.asarray(ec.hint_tick) if cfg.hint_mem else np.full_like(sk, -1); hps = np.asarray(ec.hint_pos) if cfg.hint_mem else np.full(sps.shape, np.nan)
        c = clk[:, None]; newest = np.maximum(sk, ht)
        if a.hintc: newest = np.maximum(newest, hn)
        cage = np.where(newest >= 0, c - newest, 1e9).astype(float); hage = np.where(hn >= 0, c - hn, 1e9).astype(float)
        bn = bin_of(cage); ph = (rl >= 900).astype(int)[:, None] * np.ones_like(bn)
        if prev is not None:
            newr = rs != prev["rs"]
            # regain: previous bin >= 1 (stale) -> fresh now, classify by which field moved
            fresh_now = (bn == 0) & al & prev["al"] & ~newr[:, None]; was = prev["bn"]
            sig_sight = (sk != prev["sk"]) & sd; sig_sound = (ht != prev["ht"]) & ~sig_sight; sig_hint = (hn != prev["hn"]) & ~sig_sight & ~sig_sound
            src = np.where(sig_sight, 0, np.where(sig_sound, 1, np.where(sig_hint, 2, 3)))
            dpl = np.linalg.norm((pos - pp[:, None])[..., ::2], axis=-1)
            for w in np.nonzero(fresh_now.any(1))[0]:
                for e in np.nonzero(fresh_now[w])[0]:
                    if was[w, e] >= 1:
                        p_ = ph[w, e]; regain[p_, was[w, e], src[w, e]] += 1; regain_d[p_, was[w, e], src[w, e]] += dpl[w, e]; regain_n[p_, was[w, e]] += 1
        prev = dict(rs=rs.copy(), al=al.copy(), bn=bn.copy(), sk=sk.copy(), ht=ht.copy(), hn=hn.copy(), pos=pos.copy())
        # per Echo-step stats
        live = al & np.array([cnt[w] < quota for w in range(B)])[:, None]
        dpl = np.linalg.norm((pos - pp[:, None])[..., ::2], axis=-1)
        fin = np.isfinite(sps).all(-1) & (sk >= 0)
        d_s = np.linalg.norm((sps - pp[:, None])[..., ::2], axis=-1); d_e = np.linalg.norm((sps - pos)[..., ::2], axis=-1)
        fh = np.isfinite(hps).all(-1) & (hn >= 0); dh = np.linalg.norm((hps - pp[:, None])[..., ::2], axis=-1)
        kn_ = (c - newest < 1200) & (newest >= 0)
        st, r, info = step(st, jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info)
        pos2 = np.asarray(st.echoes.pos); sp_ = np.linalg.norm((pos2 - pos)[..., ::2], axis=-1) * 100 / cfg.decide_every     # blocks per 100 ticks (overwritten by the new round: masked below)
        ok = live & ~inf["done"][:, None]
        need = inf["need"] & live; ck = inf["ck"]; x14 = inf["dXc"][..., 14]; off = inf["doff"]
        for p_ in (0, 1):
            for b_ in range(NBN):
                m = live & (bn == b_) & (ph == p_)
                n[p_, b_] += m.sum(); known[p_, b_] += (m & kn_).sum(); dist_p[p_, b_] += dpl[m].sum()
                mk = m & fin; n_bel[p_, b_] += mk.sum(); bel_err[p_, b_] += d_s[mk].sum(); d_bel[p_, b_] += d_e[mk].sum()
                mh = m & fh; hint_n[p_, b_] += mh.sum(); hint_err[p_, b_] += dh[mh].sum(); hint_age[p_, b_] += np.minimum(hage[mh], 6000).sum()
                mo = m & ok; spd[p_, b_] += sp_[mo].sum()
                runk[p_, b_] += np.bincount(ak[m & (ak >= 0)], minlength=NK)[:NK]
                md = need & (bn == b_) & (ph == p_); ndec[p_, b_] += md.sum()
                deck[p_, b_] += np.bincount(ck[md & (ck >= 0)], minlength=NK)[:NK]
                offk[p_, b_] += off[md][:, :min(off.shape[-1], NK)].sum(0) if md.any() else 0
                me = md & np.isfinite(x14); ev_dec[p_, b_] += x14[me].sum(); n_ev[p_, b_] += me.sum()
        for w in np.nonzero(inf["done"])[0]:
            if cnt[w] < quota: rounds += 1
            cnt[w] += 1
        if (cnt >= quota).all(): break
    R = max(rounds, 1); q = lambda a_, b_: (a_ / np.maximum(b_, 1))
    res = dict(rounds=rounds, flags=a.flags, set=a.set, bins=BN, phases=["early<900", "late>=900"], kinds=KN,
               echo_steps_per_round=(n / R).round(1).tolist(), known_share=q(known, n).round(3).tolist(), dist_player=q(dist_p, n).round(1).tolist(),
               belief_err=q(bel_err, n_bel).round(1).tolist(), dist_to_belief=q(d_bel, n_bel).round(1).tolist(), hint_share=q(hint_n, n).round(3).tolist(),
               hint_err=q(hint_err, hint_n).round(1).tolist(), hint_age_ticks=q(hint_age, hint_n).round(0).tolist(), speed_bp100=q(spd, n).round(2).tolist(),
               run_kind_share=q(runk, runk.sum(-1, keepdims=True)).round(3).tolist(), decisions_per_round=(ndec / R).round(2).tolist(), dec_kind_share=q(deck, deck.sum(-1, keepdims=True)).round(3).tolist(),
               dec_evidence_age_s=q(ev_dec, n_ev).round(1).tolist(), offered=q(offk, ndec[..., None]).round(2).tolist(),
               regain_per_round=(regain / R).round(3).tolist(), regain_src=["sight", "sound", "hint", "other"], regain_dist=q(regain_d, regain).round(1).tolist())
    print(json.dumps(res))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
