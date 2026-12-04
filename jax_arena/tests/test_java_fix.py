"""Cfg.sig_fix (Java signal cooldown via Echoes.last_sig) and Cfg.throw_fix (Java throw sight / range checks), at 20 Hz and 10 Hz."""
import sys
import numpy as np, pytest, jax, jax.numpy as jnp
from jax_arena import consts as C, echo_exec as X, spots as S
import test_echo_exec as TE
from test_echo_exec import mk, dec

K = C.K
C20 = TE.CFG; C10 = C20._replace(hz=10)

@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    for k, v in TE._stub_modules().items():
        monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setattr(sys.modules["jax_arena"], k.split(".")[1], v, raising=False)

_tick = jax.jit(lambda s, cfg: (lambda t: t._replace(clock=t.clock + cfg.dt))(X.tick(s, cfg, jax.random.PRNGKey(0))), static_argnums=1)

def _sight(s, cfg, on):                      # Echo 0 sees the player right now (fresh sighting) or never
    ec = s.echoes
    if on: ec = ec._replace(seen_direct=ec.seen_direct.at[0].set(True), seen_tick=ec.seen_tick.at[0].set(s.clock), seen_pos=ec.seen_pos.at[0].set(s.players.pos[0]))
    return s._replace(echoes=ec)

def run(s, cfg, ticks, sight=True):          # game ticks; a sighting refreshed every sim tick
    rocks, ended = [], None
    for _ in range(ticks // cfg.dt):
        s = _tick(_sight(s, cfg, sight), cfg)
        rocks.append(int((s.rocks.owner >= 0).sum()))
        if ended is None and int(s.echoes.act_kind[0]) == -1: ended = int(s.clock)
    return s, max(rocks), ended

def test_defaults_identical():
    a = X.start(mk([10.5, 64, 10.5], [20.5, 64, 10.5]), C20, 0, 0, dec("throw", [20.5, 64, 10.5]))
    b = X.start(mk([10.5, 64, 10.5], [20.5, 64, 10.5]), C20._replace(sig_fix=False, throw_fix=False), 0, 0, dec("throw", [20.5, 64, 10.5]))
    assert a.echoes.last_sig is None
    for _ in range(20): a, b = _tick(a, C20), _tick(b, C20)
    assert all(bool(np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))

@pytest.mark.parametrize("cfg", [C20, C10], ids=["hz20", "hz10"])
def test_sig_fix_cooldown(cfg):
    cfg = cfg._replace(sig_fix=True)
    s = mk([10.5, 64, 10.5], [30.5, 64, 10.5], cfg)
    s = s._replace(clock=jnp.int32(500), echoes=s.echoes._replace(last_sig=jnp.full(cfg.echoes, -2 ** 30, jnp.int32)))
    ready = lambda st: bool(S.planner_ctx(st, cfg, 0).signal_ready)
    assert ready(s)
    s = X.start(s, cfg, 0, 0, dec("signalA", [0, 0, 0]))
    assert int(s.echoes.last_sig[0]) == 500
    for dtk in (1, 199):
        assert not ready(s._replace(clock=jnp.int32(500 + dtk)))
    assert ready(s._replace(clock=jnp.int32(700)))
    s3 = s._replace(echoes=s.echoes._replace(last_sig=jnp.full(cfg.echoes, -2 ** 30, jnp.int32)))
    s3 = X.start(s3, cfg, 0, 0, dec("signalE", [0, 0, 0]))
    assert int(s3.echoes.last_sig[0]) == -2 ** 30

@pytest.mark.parametrize("cfg", [C20, C10], ids=["hz20", "hz10"])
def test_throw_fix(cfg):
    cfg = cfg._replace(throw_fix=True); ww = int(cfg.rock_windup)
    mkt = lambda pp: X.start(mk([10.5, 64, 10.5], pp, cfg), cfg, 0, 0, dec("throw", pp))
    # no sight: ends on the first tick, no rock, no cooldown charged
    s, nr, ended = run(mkt([20.5, 64, 10.5]), cfg, 60, sight=False)
    assert ended == cfg.dt and nr == 0 and float(s.echoes.rock_cd[0]) == 0. and float(s.players.hp[0]) == 20.
    assert int(s.echoes.next_decide[0]) == 0   # clock at the failing tick (redecide at once)
    # sight in range: rock at windup end, cooldown set at windup start, hits
    s0 = mkt([20.5, 64, 10.5]); assert float(s0.echoes.rock_cd[0]) == 0.
    s, nr, ended = run(s0, cfg, ww - cfg.dt)
    assert nr == 0
    s, nr, ended = run(s, cfg, 2 * cfg.dt)
    assert nr == 1
    s, nr, ended = run(s0, cfg, 80)
    assert abs(float(s.players.hp[0]) - (20. - cfg.rock_damage)) < 1e-5
    s1 = run(s0, cfg, cfg.dt)[0]
    assert abs(float(s1.echoes.rock_cd[0]) - (cfg.rock_windup + cfg.rock_recovery) / 20) < 1e-5
    # out of range (> 16 + 2): fails at once
    s, nr, ended = run(mkt([32.5, 64, 10.5]), cfg, 60)
    assert ended == cfg.dt and nr == 0 and float(s.players.hp[0]) == 20.
    # stale sighting (older than perceive_every): fails
    s = mkt([20.5, 64, 10.5]); s = s._replace(clock=jnp.int32(50))
    s = _sight(s, cfg, True)._replace(clock=jnp.int32(50 + cfg.perceive_every + 1))
    s = _tick(s, cfg)
    assert int(s.echoes.act_kind[0]) == -1

def test_intrude_fix_pack_territory():
    """Cfg.intrude_fix: intrusion from the pack's last known player place vs the nest territory (Java EchoBehaviour zone), not only the Echo's own sighting."""
    cfg = C20._replace(intrude_fix=True)
    s = mk([10.5, 64, 10.5], [20.5, 64, 10.5], cfg)
    it = lambda st, c, e: float(S.planner_ctx(st, c, e).intrusion)
    assert it(s, cfg, 1) == 0.                                            # nobody knows the player
    s1 = _sight(s, cfg, True)
    assert it(s1, C20, 1) == 0. and it(s1, cfg, 1) == 1.                  # Echo 1 never saw it: legacy 0, fix = the pack's knowledge inside the territory
    far = s1._replace(echoes=s1.echoes._replace(seen_pos=s1.echoes.seen_pos.at[0].set(s1.world.nest + jnp.array([1.5 * cfg.territory, 0., 0.]))))
    assert abs(it(far, cfg, 0) - .5) < 1e-4                               # z = .5 over the border: fades to .5

def test_contact_gate():
    """Cfg.contact_gate: hunt (planner hunt_on) only while the Echo's own newest clue is < CONTACT = 1200 ticks old (EchoBehaviour known); default: always."""
    cfg = C20._replace(contact_gate=True)
    s = mk([10.5, 64, 10.5], [30.5, 64, 10.5], cfg)._replace(clock=jnp.int32(2000))
    on = lambda st, c=cfg: bool(S.planner_ctx(st, c, 0).hunt_on)
    assert not on(s) and bool(S.planner_ctx(s, C20, 0).hunt_on)                           # never knew: gated off, default on
    seen = lambda t: s._replace(echoes=s.echoes._replace(seen_direct=s.echoes.seen_direct.at[0].set(True), seen_tick=s.echoes.seen_tick.at[0].set(t),
                                                         seen_pos=s.echoes.seen_pos.at[0].set(s.players.pos[0])))
    assert on(seen(2000)) and on(seen(2000 - 1199)) and not on(seen(2000 - 1200))

def test_pack_target():
    """Cfg.pack_fix: no pack sighting < CONTACT -> Explore scout point 32 from home (nest); fresh sighting by any Echo -> Territory press stage,
    10 blocks short of that sighting on the side of the pack centroid."""
    from jax_arena import env
    cfg = C20._replace(contact_gate=True, pack_fix=True)
    s = mk([10.5, 64, 10.5], [30.5, 64, 10.5], cfg)._replace(clock=jnp.int32(2000))
    t = np.asarray(env.pack_target(s, cfg, 0, 0.))
    nx, nz = float(s.world.nest[0]), float(s.world.nest[2])
    assert t[0] == min(np.floor(nx + 32), cfg.x0 + cfg.W - 2) + .5 and t[2] == np.floor(nz) + .5          # angle 0: +x, clamped to the map
    ec = s.echoes; alive = np.asarray(ec.alive); cen = np.asarray(ec.pos)[alive].mean(0); P = np.asarray(s.players.pos[0])
    j = int(np.nonzero(alive)[0][-1])     # the last alive Echo (a mate when there are two) holds the fact
    s2 = s._replace(echoes=ec._replace(seen_tick=ec.seen_tick.at[j].set(1500), seen_pos=ec.seen_pos.at[j].set(s.players.pos[0])))
    d = (P - cen)[[0, 2]]; want = P[[0, 2]] - 10 * d / np.linalg.norm(d)
    t2 = np.asarray(env.pack_target(s2, cfg, 0, 0.))
    assert np.abs(t2[[0, 2]] - want).max() < 1.
    s3 = s2._replace(echoes=s2.echoes._replace(seen_tick=s2.echoes.seen_tick.at[j].set(2000 - 1200)))                 # lapsed: scout again
    assert np.allclose(np.asarray(env.pack_target(s3, cfg, 0, 0.)), t)


@pytest.mark.parametrize("cfg", [C20, C10], ids=["hz20", "hz10"])
def test_rock_fix(cfg):
    """Cfg.rock_fix: a sightless throw waits (act_t held at 0, no cooldown, no end) and starts the windup on the first tick with a sighting; out of range still ends."""
    cfg = cfg._replace(throw_fix=True, rock_fix=True, replan=True); ww = int(cfg.rock_windup)
    mkt = lambda pp: X.start(mk([10.5, 64, 10.5], pp, cfg), cfg, 0, 0, dec("throw", pp))
    s0 = mkt([20.5, 64, 10.5])
    s, nr, ended = run(s0, cfg, 200, sight=False)                       # no sight for 200 ticks: still throwing, nothing happened
    assert ended is None and nr == 0 and int(s.echoes.act_t[0]) == 0 and float(s.echoes.rock_cd[0]) == 0. and int(s.echoes.act_kind[0]) == K["throw"]
    s, nr, ended = run(s, cfg, ww + 2 * cfg.dt)                          # sighting arrives: normal windup from t = 0, rock at the end
    assert nr == 1
    s, _, _ = run(s, cfg, 80)
    assert abs(float(s.players.hp[0]) - (20. - cfg.rock_damage)) < 1e-5
    s, nr, ended = run(mkt([32.5, 64, 10.5]), cfg, 60)                  # out of range with sight: fails at once as before
    assert ended == cfg.dt and nr == 0
    s, nr, ended = run(mkt([20.5, 64, 10.5])._replace(), cfg._replace(rock_fix=False), 60, sight=False)   # flag off: the old end-at-once
    assert ended == cfg.dt
