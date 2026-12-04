"""Sim-fidelity flags (audit 2026-12-03): Cfg.seen_goal (B1) and Cfg.player_iframes (B2)(the KL-decay resume check, B3, is in test_ppo.py)."""
import jax, jax.numpy as jnp
from test_echo_exec import mk, dec, stubs, f32, K, CFG, C    # noqa: F401  (stubs is an autouse fixture)
from jax_arena import echo_exec as X, player as PL
from jax_arena.state import Cfg

def runc(s, n, cfg):
    f = jax.jit(lambda s: (lambda t: t._replace(clock=t.clock + 1))(X.tick(s, cfg, jax.random.PRNGKey(0))))
    for _ in range(n): s = f(s)
    return s

def two_strikers(cfg):
    s = mk([10.5, 64, 10.5], [12.5, 64, 10.5], cfg)
    E = s.echoes; al = jnp.zeros_like(E.alive).at[:2].set(True)
    s = s._replace(echoes=E._replace(alive=al, pos=E.pos.at[1].set(f32(10.5, 64, 10.5)), next_decide=E.next_decide))
    if cfg.player_iframes: s = s._replace(players=s.players._replace(imm=f32(-1, 0)))
    for e in (0, 1): s = X.start(s, cfg, e, 0, dec("attack", [12.5, 64, 10.5]))
    return s

def test_iframes_unit():
    P = mk([10.5, 64, 10.5], [30.5, 64, 10.5]).players._replace(imm=f32(-1, 0))
    cfg = Cfg(W=40, D=40, x0=0, z0=0, player_iframes=True)
    P, a = PL.iframes(P, cfg, f32(3, 3), 0)
    assert list(map(float, a)) == [3., 0.]                          # simultaneous equal blows: one lands
    P, a = PL.iframes(P, cfg, f32(2, 5), 5)
    assert list(map(float, a)) == [0., 2.]                          # a smaller blow in the window is nothing, a bigger one tops up the difference
    P, a = PL.iframes(P, cfg, f32(3), 10)
    assert float(a[0]) == 3.                                        # window (opened at tick 0) is over at tick 10

def test_iframes_stacked_strikes():
    off = runc(two_strikers(CFG), 16, CFG)
    cfg = CFG._replace(player_iframes=True)
    on = runc(two_strikers(cfg), 16, cfg)
    assert abs(float(off.players.hp[0]) - (20. - 2 * CFG.e_damage)) < 1e-5     # old: both land
    assert abs(float(on.players.hp[0]) - (20. - CFG.e_damage)) < 1e-5          # Java: the second is absorbed by the 10-tick immunity
    assert abs(float(on.metrics.dealt) - CFG.e_damage) < 1e-5

def test_iframes_rock_inside_window():
    cfg = CFG._replace(player_iframes=True)
    s = mk([10.5, 64, 10.5], [30.5, 64, 10.5], cfg)
    s = s._replace(players=s.players._replace(imm=f32(5, 100.)))    # a bigger blow landed earlier: window open until tick 5
    R = s.rocks; p = s.players.pos[0] + f32(0, 1, 0)
    s = s._replace(rocks=R._replace(pos=R.pos.at[0].set(p), vel=R.vel.at[0].set(f32(0, 0, 0)), owner=R.owner.at[0].set(0)))
    assert float(X._rocks(s, cfg).players.hp[0]) == 20.             # rock_damage < 100: absorbed
    s2 = s._replace(players=s.players._replace(imm=f32(-1, 0)))
    assert abs(float(X._rocks(s2, cfg).players.hp[0]) - (20. - cfg.rock_damage)) < 1e-5

def _chase(cfg, **ec):
    s = mk([10.5, 64, 10.5], [30.5, 64, 10.5], cfg)                 # the true player is at +x; the Echo last saw it at +z
    E = s.echoes
    E = E._replace(seen_pos=E.seen_pos.at[0].set(f32(10.5, 64, 25.5)), seen_vel=E.seen_vel.at[0].set(f32(0, 0, 0)), seen_tick=E.seen_tick.at[0].set(ec.get("tick", 50)),
                   seen_direct=E.seen_direct.at[0].set(True))
    return X.start(s._replace(echoes=E, clock=jnp.int32(100)), cfg, 0, 0, dec("chase", [30.5, 64, 10.5]))

def test_seen_goal_steers_to_belief():
    old = runc(_chase(CFG), 10, CFG).echoes.pos[0]
    cfg = CFG._replace(seen_goal=True)
    new = runc(_chase(cfg), 10, cfg).echoes.pos[0]
    assert float(old[0]) > 10.5 + 1 and abs(float(old[2]) - 10.5) < 1e-3     # old: flow / true position (+x)
    assert float(new[2]) > 10.5 + 1 and abs(float(new[0]) - 10.5) < 1e-3     # fix: toward where it was last seen (+z)

def test_seen_goal_current_sighting_and_lost():
    cfg = CFG._replace(seen_goal=True)
    cur = runc(_chase(cfg, tick=100), 10, cfg).echoes.pos[0]                  # sighting from this tick: the goal is the seen position
    assert float(cur[2]) > 10.5 + 1
    lost = runc(_chase(cfg, tick=-1), 1, cfg).echoes                          # no sighting at all: the step fails at once
    assert int(lost.act_kind[0]) == -1
    old = runc(_chase(cfg, tick=-1 + 0), 1, cfg.__class__(**{**cfg._asdict(), "seen_goal": False})).echoes
    assert int(old.act_kind[0]) == K["chase"]
