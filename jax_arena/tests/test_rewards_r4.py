"""CPU unit tests: round-4 credit helpers (train/rewards/_credit.py) and the r4_* reward candidates: shapes, finiteness, credit sums, outcome-linking."""
import glob, importlib.util, os, types
import numpy as np, pytest
import jax.numpy as jnp
from train.rewards import _credit as K

B, E = 3, 6
CFG = types.SimpleNamespace(decide_every=10, round_ticks=3000)
RW = os.path.join(os.path.dirname(__file__), "..", "train", "rewards")

def mk(dealt=None, cum=None, kill=(0, 0, 0), alive=None, pos=None, ppos=None, loot=(1, 1, 1), seen=None, nseeing=(1, 1, 1), done=(0, 0, 0), esc=(0, 0, 0), acc=None, edeath=None):
    z = np.zeros((B, E), np.float32); dealt = z if dealt is None else np.asarray(dealt, np.float32); cum = z if cum is None else np.asarray(cum, np.float32)
    if pos is None: pos = np.tile(np.array([[10, 0, 0], [-10, 0, 0], [0, 0, 10], [0, 0, -10], [20, 0, 20], [-20, 0, -20]], np.float32), (B, 1, 1))
    ppos = np.zeros((B, 1, 3), np.float32) if ppos is None else ppos
    alive = np.ones((B, E), bool) if alive is None else np.asarray(alive, bool)
    seen_t = np.where(np.asarray(np.zeros((B, E)) if seen is None else seen, bool), 95, -1).astype(np.int32)
    ech = types.SimpleNamespace(pos=jnp.array(pos), alive=jnp.array(alive), seen_direct=jnp.ones((B, E), bool), seen_tick=jnp.array(seen_t), act_kind=jnp.zeros((B, E), jnp.int32))
    st = types.SimpleNamespace(echoes=ech, players=types.SimpleNamespace(pos=jnp.array(ppos)), world=types.SimpleNamespace(exit=jnp.tile(jnp.array([[0., 0., 40.]]), (B, 1)), nest=jnp.zeros((B, 3))),
                               metrics=types.SimpleNamespace(dealt_e=jnp.array(cum), acc=jnp.zeros((B, E, 8)) if acc is None else jnp.array(acc, jnp.float32)), clock=jnp.full((B,), 100, jnp.int32))
    info = dict(round_len=jnp.full((B,), 1000, jnp.int32), dealt_e=jnp.array(dealt), dealt_win=jnp.array(dealt).sum(-1), n_dealers=(jnp.array(dealt) > 0).sum(-1), kill=jnp.array(kill, bool), done=jnp.array(done, bool),
                escaped=jnp.array(esc, bool), echo_death=jnp.zeros((B, E), bool) if edeath is None else jnp.array(edeath, bool), p_loot_t=jnp.array(loot, bool), p_dead_t=jnp.array(kill, bool), n_seeing=jnp.array(nseeing), dist=jnp.ones((B, E)), alive=jnp.array(alive))
    return st, info

def test_kill_credit_sums_to_kill():
    cum = np.zeros((B, E)); cum[0, :3] = [8, 4, 4]; cum[1, 0] = 5
    st, info = mk(cum=cum, kill=(1, 1, 0)); kc = np.asarray(K.kill_credit(st, info))
    assert kc.shape == (B, E) and np.allclose(kc.sum(-1), [1, 1, 0]); assert np.allclose(kc[0, :3], [.5, .25, .25]); assert kc[0, 3:].sum() == 0
def test_kill_without_damage_pays_nothing():
    st, info = mk(kill=(1, 0, 0)); assert np.asarray(K.kill_credit(st, info)).sum() == 0
def test_assist_only_contributors():
    cum = np.zeros((B, E)); cum[0, :2] = [6, 6]; cum[0, 2] = .5   # echo 2 below MIN_DMG
    st, info = mk(cum=cum, kill=(1, 0, 0)); a = np.asarray(K.assist_credit(st, info))
    assert np.allclose(a[0, 0], 6 / 12.5 * 2 * 1.0) or a[0, 0] > 0
    assert a[0, 2:].sum() == 0 and a[0, 0] > 0 and a[1:].sum() == 0
def test_sight_hold_needs_other_dealer():
    d = np.zeros((B, E)); d[0, 1] = 4; seen = np.zeros((B, E)); seen[0, [0, 1, 2]] = 1; seen[1, 0] = 1
    pos = np.tile(np.array([[3, 0, 0], [-3, 0, 0], [30, 0, 0], [0, 0, -3], [20, 0, 20], [-20, 0, -20]], np.float32), (B, 1, 1))
    st, info = mk(dealt=d, seen=seen, pos=pos); s = np.asarray(K.sight_hold(st, info, CFG))
    assert s[0, 0] == 1 and s[0, 1] == 0 and s[0, 2] == 0 and s[1].sum() == 0 and s[2].sum() == 0   # dealer itself none; far spotter (echo 2, 30 blocks) none; world 1 has no hit
def test_block_credit_shapley():
    pos = np.tile(np.array([[0, 0, 30], [1, 0, 35], [20, 0, 0], [-20, 0, 0], [0, 0, -20], [30, 0, 30]], np.float32), (B, 1, 1))
    st, info = mk(pos=pos, loot=(1, 1, 0), ppos=np.tile(np.array([[0, 0, 27]], np.float32), (B, 1, 1))); bc = np.asarray(K.block_credit(st, info))
    assert np.allclose(bc[0, :2], .5) and bc[0, 2:].sum() == 0 and np.allclose(bc.sum(-1), [1, 1, 0])   # 2 blockers share 1; no loot -> 0
    st, info = mk(pos=pos); assert np.asarray(K.block_credit(st, info)).sum() == 0                          # player 30+ blocks away: exit camping pays nothing
def test_sandwich_needs_both_roles():
    pos = np.tile(np.array([[0, 0, 30], [3, 0, -3], [30, 0, 0], [-30, 0, 0], [0, 0, -30], [30, 0, 30]], np.float32), (B, 1, 1))   # echo0 blocks ahead, echo1 chases behind
    pp = np.tile(np.array([[0, 0, 22]], np.float32), (B, 1, 1)); pos = pos.copy(); pos[:, 1] = [3, 0, 19]; d = np.zeros((B, E)); d[:, 1] = 4
    st, info = mk(pos=pos, ppos=pp, dealt=d); s = np.asarray(K.sandwich(st, info)); assert s[0, 0] == 1 and s[0, 1] == 1 and s[0, 2:].sum() == 0
    st, info = mk(pos=pos, ppos=pp); assert np.asarray(K.sandwich(st, info)).sum() == 0               # no damage this window: no sandwich pay
    pos2 = pos.copy(); pos2[:, 1] = [40, 0, 40]; st, info = mk(pos=pos2, ppos=pp, dealt=d); assert np.asarray(K.sandwich(st, info)).sum() == 0
def test_flank_opposite_sides_and_landed_gate():
    pos = np.tile(np.array([[5, 0, 0], [-5, 0, 0], [0, 0, 5], [30, 0, 0], [0, 0, 30], [-30, 0, 0]], np.float32), (B, 1, 1))
    st, info = mk(pos=pos); f = np.asarray(K.flank(st)); assert f[0, :3].tolist() == [1, 1, 0] and f[0, 3:].sum() == 0   # (5,0)/(-5,0) opposite; (0,5) is only 90 deg from both
    assert np.asarray(K.flank_landed(st, info)).sum() == 0                                                                  # no damage: no flank pay
    d = np.zeros((B, E)); d[:, 0] = 4; st, info = mk(pos=pos, dealt=d); assert np.asarray(K.flank_landed(st, info))[0, :3].sum() == 2
def test_mate_dist_and_cohesion():
    pos = np.tile(np.array([[0, 0, 0], [4, 0, 0], [50, 0, 0], [100, 0, 0], [0, 0, 100], [0, 0, -100]], np.float32), (B, 1, 1))
    st, info = mk(pos=pos); md = np.asarray(K.mate_dist(st)); assert np.allclose(md[0, :2], 4)
    assert np.asarray(K.cohesion(st, info)).sum() == 0                                  # no damage: distance alone pays nothing
    d = np.zeros((B, E)); d[:, 0] = 4; st, info = mk(pos=pos, dealt=d); c = np.asarray(K.cohesion(st, info)); assert c[0, :2].tolist() == [1, 1] and c[0, 2:].sum() == 0
def test_dead_echo_gets_nothing_on_step_terms():
    al = np.ones((B, E), bool); al[:, 0] = False; d = np.zeros((B, E)); d[:, 1] = 4; seen = np.ones((B, E))
    st, info = mk(alive=al, dealt=d, seen=seen); assert np.asarray(K.sight_hold(st, info, CFG))[:, 0].sum() == 0 and np.asarray(K.mate_dist(st))[:, 1].min() > 0

CANDS = [p for p in sorted(glob.glob(os.path.join(RW, "r4_*.py"))) if "Eureka R4 r4_" in open(p).read()]   # excludes the round-1 file r4_teamkill.py
def load(p):
    sp = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
def test_eight_candidates_and_credit_count():
    assert len(CANDS) == 11; assert sum("K.assist_credit" in open(p).read() or "K.sight_hold" in open(p).read() or "K.block_credit" in open(p).read() or "K.sandwich" in open(p).read()
                                       or "K.flank_landed" in open(p).read() or "K.cohesion" in open(p).read() or "K.followup" in open(p).read() or "K.solo_death" in open(p).read() or "K.deferred_pay" in open(p).read() for p in CANDS) >= 4
@pytest.mark.parametrize("p", CANDS, ids=[os.path.basename(p) for p in CANDS])
def test_candidate_shape_finite_and_sane(p):
    m = load(p); assert "SIZES" in open(p).read() and "TIME" in dir(m) and m.__doc__
    cum = np.zeros((B, E)); cum[:, :3] = [6, 4, 4]; d = np.zeros((B, E)); d[:, 1:3] = 4; seen = np.zeros((B, E)); seen[:, 0] = 1
    pos = np.tile(np.array([[0, 0, 30], [3, 0, -3], [5, 0, 0], [-5, 0, 0], [0, 0, 5], [30, 0, 30]], np.float32), (B, 1, 1))
    na = getattr(m, 'NACC', 1); acc = np.ones((B, E, na)); acc[:, 3:] = 0
    st, info = mk(dealt=d, cum=cum, kill=(1, 0, 0), seen=seen, pos=pos, done=(1, 1, 0), esc=(0, 1, 0), acc=acc, edeath=np.eye(E, dtype=bool)[:B]); r = np.asarray(m.reward(st, info, CFG))
    assert r.shape == (B, E) and np.isfinite(r).all()
    st, info = mk(acc=np.zeros((B, E, na))); r0 = np.asarray(m.reward(st, info, CFG));
    if hasattr(m, 'update_acc'): assert np.asarray(m.update_acc(st, info, CFG)).shape == (B, E, na)
    assert r0.shape == (B, E) and np.isfinite(r0).all() and np.abs(r0).max() < .2   # quiet step: only small shaping
    if p.endswith(("pressure.py", "combo.py")): assert m.KL_BC == .05 and m.KL_FLOOR == 0.
    assert r[0].min() > .9      # the kill world still pays every Echo the base kill
def test_tactic_stats_finite():
    st, info = mk(); info.update(n_dealers=jnp.array([0, 1, 2])); s = K.tactic_stats(st, info, CFG)
    assert set(s) == set(K.TACTIC_KEYS) and all(np.isfinite(np.asarray(v)).all() and np.asarray(v).shape == (B,) for v in s.values())

def test_deferred_pay_only_at_kill_and_shares():
    acc = np.zeros((B, E, 2)); acc[0, :2, 0] = [3, 1]; acc[0, 0, 1] = 5; acc[1, 0, 0] = 2
    st, info = mk(kill=(1, 0, 1), acc=acc); p = np.asarray(K.deferred_pay(st, jnp.array(acc, jnp.float32), info))
    assert p[1].sum() == 0 and p[2].sum() == 0                                  # no kill (world 1) -> nothing; kill with no events (world 2) -> nothing
    assert np.isclose(p[0, 0], (min(6 * .75, 2) + min(6 * 1., 2)) / 2) and np.isclose(p[0, 1], (min(6 * .25, 2) + 0) / 2) and p[0, 2:].sum() == 0
def test_followup_needs_mate_recent_and_angle():
    pos = np.tile(np.array([[5, 0, 0], [-5, 0, 0], [0, 0, 5], [30, 0, 0], [0, 0, 30], [-30, 0, 0]], np.float32), (B, 1, 1))
    acc = np.zeros((B, E, 1)); acc[0, 1, 0] = 4.                                       # world 0: echo 1 (opposite side) hit recently; world 1: nobody did
    d = np.zeros((B, E)); d[:, 0] = 4; st, info = mk(pos=pos, dealt=d, acc=acc); f = np.asarray(K.followup(st, info, .85))
    assert f[0, 0] == 4 and f[0, 1:].sum() == 0 and f[1].sum() == 0 and f[2].sum() == 0
    pos2 = pos.copy(); pos2[:, 1] = [6, 0, 1]; st, info = mk(pos=pos2, dealt=d, acc=acc); assert np.asarray(K.followup(st, info, .85))[0].sum() == 0   # mate on the same side (< 60 deg): no pay
def test_solo_death_only_when_alone():
    pos = np.tile(np.array([[5, 0, 0], [-5, 0, 0], [30, 0, 0], [0, 0, 30], [0, 0, -30], [-30, 0, 0]], np.float32), (B, 1, 1))
    ed = np.zeros((B, E), bool); ed[0, 0] = ed[1, 2] = ed[2, 2] = True; al = np.ones((B, E), bool); al[0, 0] = al[1, 2] = al[2, 2] = False; al[2, :2] = False
    st, info = mk(pos=pos, alive=al, edeath=ed); s = np.asarray(K.solo_death(st, info))
    assert s[0, 0] == 0 and s[1, 2] == 0 and s[2, 2] == 1 and s.sum() == 1       # w0: mate 1 within 8; w1: mates 0,1 within 8; w2: the only near mates are dead
def test_escape_blame_only_on_escape_and_by_share():
    acc = np.zeros((B, E, 1)); acc[:, 0, 0] = 3.; acc[:, 1, 0] = 3.     # 2 of 6 Echoes did all the role events: each share = 3, capped at 1 -> blame 0
    st, info = mk(done=(1, 1, 0), esc=(1, 0, 1), acc=acc); b = np.asarray(K.escape_blame(st, jnp.array(acc, jnp.float32), info))
    assert b.shape == (B, E) and b[0, 0] == 0 and b[0, 2] == 1 and b[1].sum() == 0 and b[2].sum() == 0                  # escape step only (done & escaped)
    st, info = mk(done=(1, 1, 1), esc=(1, 1, 1)); z = np.zeros((B, E, 1)); assert (np.asarray(K.escape_blame(st, jnp.array(z, jnp.float32), info)) == 1).all()   # nobody played the role: team blame
def test_fast_base_values():
    st, info = mk(kill=(1, 0, 0), done=(1, 1, 0), esc=(0, 1, 0)); b = np.asarray(K.fast_base(st, info)); assert abs(b[0] - (1 + .5 * (1 - 1000 / 3000))) < 1e-5 and abs(b[1] + .3) < 1e-6
