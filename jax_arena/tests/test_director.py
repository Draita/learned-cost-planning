"""Cfg.director (director.py), mirroring core TerritoryTest hunt cases: gather picks a pack-side meeting spot and holds the pack, staging, strike release after
GATHER_MAX with the hint set, timing (every 100 ticks), half the pack dead fails the hunt and starts the recovery, wounded stays home, short-handed no hunt."""
import numpy as np, jax, jax.numpy as jnp
import pytest
from jax_arena import consts as C, director as D
from jax_arena.state import Cfg
from test_echo_exec import mk

CFG = Cfg(W=100, D=100, x0=0, z0=0, contact_gate=True, hint_mem=True, director=True)
PL = np.array([70.5, 64, 50.5])

def world(n_alive=6, hp=None, seen=True, clock=1200, ppos=PL):
    s = mk([10.5, 64, 50.5], ppos, CFG)
    E = C.E; f = jnp.float32
    pos = np.zeros((E, 3), np.float32); pos[:, 0] = 8.5 + 2 * np.arange(E); pos[:, 1] = 64; pos[:, 2] = 50.5
    al = np.arange(E) < n_alive
    seen_pos = np.full((E, 3), np.nan, np.float32); st = np.full(E, -1, np.int32)
    if seen: seen_pos[0] = ppos; st[0] = clock - 10
    ec = s.echoes._replace(pos=jnp.asarray(pos), alive=jnp.asarray(al), hp=jnp.asarray(hp if hp is not None else np.full(E, 20., np.float32)),
                           seen_pos=jnp.asarray(seen_pos), seen_tick=jnp.asarray(st), hint_pos=jnp.full((E, 3), jnp.nan, f), hint_tick=jnp.full(E, -1, jnp.int32))
    return s._replace(echoes=ec, clock=jnp.int32(clock), dir=D.init(CFG))

def tk(s, kill=False, done=False): return D.tick(s, CFG, jnp.array(kill), jnp.array(done), jax.random.PRNGKey(0))

def adv(s, n):
    return s._replace(clock=s.clock + n)

def test_obs_dim_and_mask():
    o, m, _ = D.observe(world(), CFG)
    assert o.shape == (D.OD,) and m.shape == (D.NA,) and bool(m[0]) and bool(m[1]) and bool(m[2])
    assert D.scripted(o, m) >= D.A_GATHER and D.scripted(o, m) < D.NA

def test_gather_holds_pack_at_pack_side_meeting_spot():
    s, info = tk(world())
    d = s.dir
    assert bool(d.on) and not bool(d.strike) and bool(info["dir_fire"])
    assert int(d.act) == 5, "ring 18, pack side"
    assert int(d.part.sum()) == 6 and bool(D.hold(s).all()), "every healthy member has a job and holds"
    sp = np.asarray(d.spot)
    cen = np.asarray(s.echoes.pos).mean(0)
    for p in sp:     # 18 blocks short of the player on the pack's side (+-2 slot offset)
        assert abs(np.linalg.norm(p[::2] - PL[::2]) - 18) < 3.5 and p[0] < PL[0]
    assert bool((s.echoes.next_decide <= s.clock).all()), "holders re-decide at once"

def test_strike_after_gather_max_releases_and_hints():
    s, _ = tk(world())
    s, i = tk(adv(s, 50)); assert not bool(i["dir_fire"]) and not bool(s.dir.strike), "fires only every 100 ticks"
    s, i = tk(adv(s, 50)); assert bool(i["dir_fire"]) and int(i["dir_act"]) == D.A_STRIKE
    assert bool(s.dir.strike) and not bool(D.hold(s).any())
    assert bool((s.echoes.hint_tick == s.clock).all()) and np.allclose(np.asarray(s.echoes.hint_pos)[:, ::2], PL[::2], atol=1)

def test_staging_spot_ten_short():
    s = world(); o, m, aux = D.observe(s, CFG)
    d = s.dir
    cand = np.asarray(aux[3]); assert abs(np.linalg.norm(cand[8][::2] - PL[::2]) - D.STAGE) < 1.5
    D.NN_POLICY = lambda o, m, k: jnp.int32(D.A_STAGE)
    try: s2, _ = tk(s)
    finally: D.NN_POLICY = None
    assert int(s2.dir.act) == D.A_STAGE and bool(D.hold(s2).all())
    assert np.all(np.abs(np.linalg.norm(np.asarray(s2.dir.spot)[:, ::2] - PL[::2], axis=-1) - 10) < 3.5)

def test_wounded_stays_home_and_short_handed_no_hunt():
    hp = np.full(C.E, 20., np.float32); hp[1] = 2.
    s, _ = tk(world(hp=hp)); assert int(s.dir.part.sum()) == 5 and not bool(s.dir.part[1])
    s, _ = tk(world(n_alive=1)); assert not bool(s.dir.on), "one member: no hunt"
    s, _ = tk(world(seen=False)); assert not bool(s.dir.on), "no fresh player fact: no hunt"

def test_half_pack_dead_fails_then_recovery_then_new_hunt():
    s, _ = tk(world(n_alive=4))
    al = np.asarray(s.echoes.alive).copy(); al[:2] = False
    s = s._replace(echoes=s.echoes._replace(alive=jnp.asarray(al)), clock=s.clock + 10)
    s, _ = tk(s); assert not bool(s.dir.on) and int(s.dir.rec) == int(s.clock) + D.RECOVERY
    s = s._replace(echoes=s.echoes._replace(alive=jnp.ones(C.E, bool), seen_tick=s.echoes.seen_tick.at[0].set(s.clock + 90)))
    s, i = tk(adv(s, 100)); assert not bool(s.dir.on), "recovering: no new hunt"
    s = s._replace(echoes=s.echoes._replace(seen_tick=s.echoes.seen_tick.at[0].set(s.clock + D.RECOVERY - 10)))
    s, i = tk(adv(s, D.RECOVERY)); assert bool(s.dir.on)

def test_ttl_and_kill_end_hunt():
    s, _ = tk(world())
    k, _ = tk(adv(s, 10), kill=True); assert not bool(k.dir.on) and int(k.dir.rec) < int(k.clock), "a win is no failure"
    t, _ = tk(adv(s, D.HUNT_TTL)); assert int(t.dir.rec) == int(t.clock) + D.RECOVERY

def test_onme_and_attacked_release_holder():
    s, _ = tk(world())
    pos = np.asarray(s.echoes.pos).copy(); pos[2] = PL + [-3, 0, 0]
    s = s._replace(echoes=s.echoes._replace(pos=jnp.asarray(pos)))
    s, _ = tk(adv(s, 10)); h = np.asarray(D.hold(s)); assert not h[2] and h[[0, 1, 3, 4, 5]].all(), "onMe: released"
    hp = np.asarray(s.echoes.hp).copy(); hp[3] -= 4
    s = s._replace(echoes=s.echoes._replace(hp=jnp.asarray(hp)))
    s, _ = tk(adv(s, 10)); assert not bool(D.hold(s)[3]), "attacked: released"

def test_jit_and_vmap():
    s = world(); B = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), s)
    f = jax.jit(jax.vmap(lambda x: D.tick(x, CFG, jnp.array(False), jnp.array(False), jax.random.PRNGKey(0))))
    r, i = f(B); assert r.dir.on.shape == (2,) and bool(r.dir.on.all()) and i["dir_obs"].shape == (2, D.OD)

def test_check_requires_gates():
    with pytest.raises(ValueError): Cfg(director=True).check()

def test_omniscient_sees_unseen_player():
    c = CFG._replace(director_omniscient=True); s = world(seen=False)
    o, m, _ = D.observe(s, c); assert o.shape == (D.OD,) and o[D.O_HAS] == 1 and o[D.O_OMNI] != 0
    assert D.observe(s, CFG)[0][D.O_HAS] == 0
    r, _ = D.tick(s, c, jnp.array(False), jnp.array(False), jax.random.PRNGKey(0)); assert bool(r.dir.on)

def test_nn_director_hook_and_gear_block(tmp_path, monkeypatch):
    from jax_arena import director_nn as N
    c = CFG._replace(director="nn"); s = world(seen=False)
    o, m, _ = D.observe(s, c)
    assert o.shape == (D.OD,) and bool(jnp.isfinite(o).all()) and float(o[D.O_GEAR + 6]) == pytest.approx(1 - c.dmg_taken) and float(o[D.O_GEAR + 7]) == pytest.approx(c.player_damage / 10)
    p = N.init(jax.random.PRNGKey(0), D.OD, D.NA); f = tmp_path / "d.json"; N.save(p, str(f)); monkeypatch.setenv("DIRECTOR_NN", str(f))
    a = N.default_policy()(o, m, None); assert bool(m[a])
    r, info = D.tick(s, c, jnp.array(False), jnp.array(False), jax.random.PRNGKey(0)); assert bool(m[info["dir_act"]]) or int(info["dir_act"]) == D.A_IDLE

# ---- director_full (Territory extras) ----
CF = CFG._replace(director_full=True)
def tkf(s, kill=False, done=False): return D.tick(s, CF, jnp.array(kill), jnp.array(done), jax.random.PRNGKey(0))

def test_full_default_off_unchanged_and_ignores_omniscient():
    assert not Cfg().director_full
    c = CF._replace(director_omniscient=True); s = world(seen=False)
    assert D.observe(s, c)[0][D.O_HAS] == 0, "scripted full director needs a real sighting"
    r, _ = D.tick(s, c, jnp.array(False), jnp.array(False), jax.random.PRNGKey(0)); assert not bool(r.dir.on)

def test_full_idle_timeout_is_no_defeat_engaged_timeout_is():
    s, _ = tkf(world())
    t, _ = tkf(adv(s, D.HUNT_TTL)); assert not bool(t.dir.on) and int(t.dir.rec) < int(t.clock), "nobody struck: no recovery"
    s2 = adv(s, 20); s2 = s2._replace(metrics=s2.metrics._replace(dealt=s2.metrics.dealt + 3.))
    s2, _ = tkf(s2); assert int(s2.dir.hits) == 1
    t, _ = tkf(adv(s2, D.HUNT_TTL)); assert int(t.dir.rec) == int(t.clock) + D.RECOVERY
    assert int(t.dir.funt.max()) == int(t.clock) + D.FAIL_TTL and np.allclose(np.asarray(t.dir.fpos[0]), PL, atol=1)

def test_full_meeting_spot_avoids_defeat_site_and_one_member_stages():
    s = world()
    a, _ = tkf(s); sp = np.asarray(a.dir.spot)
    stage = [i for i in range(C.E) if abs(np.linalg.norm(sp[i, ::2] - PL[::2]) - 10) < 3.5]; assert len(stage) == 1, "one press member at the stage"
    far = [np.linalg.norm(sp[i, ::2] - PL[::2]) for i in range(C.E) if i not in stage]; assert all(abs(f - 18) < 3.5 or abs(f - 26) < 3.5 for f in far)
    site = sp[[i for i in range(C.E) if i not in stage][0]].copy()
    d = s.dir._replace(fpos=s.dir.fpos.at[0].set(jnp.asarray(site)), funt=s.dir.funt.at[0].set(s.clock + 5000)); b, _ = tkf(s._replace(dir=d))
    sp2 = np.asarray(b.dir.spot); mate = [i for i in range(C.E) if np.linalg.norm(sp2[i, ::2] - PL[::2]) > 14]
    assert np.linalg.norm(sp2[mate[0], ::2] - site[::2]) > np.linalg.norm(sp[mate[0], ::2] - site[::2]) - 1e-3

def test_full_hint_only_once_per_hunt():
    s, _ = tkf(world()); s, _ = tkf(adv(s, 100)); assert bool(s.dir.strike); t0 = int(s.clock)
    s = s._replace(echoes=s.echoes._replace(hint_tick=jnp.full(C.E, t0, jnp.int32)))
    s, i = tkf(adv(s, 100)); assert bool(i["dir_fire"]) and int(i["dir_act"]) == D.A_STRIKE
    assert bool((s.echoes.hint_tick == t0).all()), "no re-hint while the strike runs"
