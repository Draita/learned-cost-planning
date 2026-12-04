"""Cfg.player_body2: Java v2 player body (shield, golden apples, strafe, knockback, stamina). Default (False) must stay bit-identical."""
import os
import numpy as np, jax, jax.numpy as jnp
from jax_arena import player as P, consts as C, world as Wd, echo_exec
from jax_arena.state import Cfg
from tests.test_player import CFG as C0, mk, tick
from tests._snap_body2 import roll

CFG = C0._replace(player_body2=True)
SNAP = os.path.join(os.path.dirname(__file__), "data", "player_body2_default.npy")

def mk2(cfg=CFG, **kw):
    s = mk(cfg, **kw); return s._replace(players=s.players._replace(b2=P.body_init(cfg)))

def b2(s, i): return float(s.players.b2[0, i])
def act(*a): return jnp.array(a, jnp.int32)
def step(s, a, n=1, cfg=CFG):
    for _ in range(n): s = tick(s, cfg, a, None)._replace(clock=s.clock + 1)
    return s
def hit(s, dmg, epos, cfg=CFG):
    """Apply strikes of strengths dmg at Echo positions epos through player.hurt -> (state, landed damage)."""
    d = np.zeros(C.E, np.float32); ep = np.zeros((C.E, 3), np.float32) + 100.
    for j, (x, q) in enumerate(zip(dmg, epos)): d[j] = x; ep[j] = q
    p, eff = P.hurt(s.players, cfg, jnp.asarray(d), jnp.asarray(ep)); return s._replace(players=p), np.asarray(eff)

def test_flag_off_unchanged():
    assert Cfg().player_body2 is False
    np.testing.assert_array_equal(roll(C0), np.load(SNAP))

def test_block_soaks_only_frontal_hits():
    s = mk2(echoes=[(5.5, 64., 8.5)]); front, back = (5.5, 64., 8.5), (5.5, 64., 2.5)      # yaw 0: look = +z
    s = step(s, act(8, 0, 0, 0, P.BODY_BLOCK), 5)
    assert b2(s, P.B_BLK) == 5
    _, e = hit(s, [4.], [front]); assert e[0] == 0                                         # frontal: soaked
    _, e = hit(s, [4.], [back]); assert e[0] == 4                                          # from behind: lands
    s4 = step(mk2(echoes=[front]), act(8, 0, 0, 0, P.BODY_BLOCK), 4)
    _, e = hit(s4, [4.], [front]); assert e[0] == 4                                        # raise delay: 4 ticks is not enough
    s0 = mk2(echoes=[front]); _, e = hit(s0, [4.], [front]); assert e[0] == 4              # no shield
    s2, _ = hit(s, [4.], [front]); assert float(s2.players.hp[0]) == 20.                   # no damage ...
    assert abs(b2(s2, P.B_KX)) + abs(b2(s2, P.B_KZ)) == 0                                   # ... and no knockback

def test_block_slows_turns_and_cannot_swing():
    s = mk2(echoes=[(5.5, 64., 6.5)]); n = jnp.int32(0)
    s = step(s, act(0, 0, 1, 0, P.BODY_BLOCK), 20)
    assert float(s.players.pos[0, 0]) - 5.5 < 4.3 * .3 + .05 and abs(float(s.players.yaw[0]) - np.arctan2(-(5.5 - float(s.players.pos[0, 0])), 1.)) < .06       # sneak speed, facing the Echo
    assert float(s.echoes.hp[0]) == 20.                                                                    # attack verb suppressed while blocking
    s = step(mk2(echoes=[(5.5, 64., 6.5)]), act(8, 0, 1, 0), 1); assert float(s.echoes.hp[0]) < 20.      # without the shield it swings

def test_apples_heal_and_are_counted():
    s = mk2(); s = s._replace(players=s.players._replace(hp=jnp.array([10.])))
    assert b2(s, P.B_APL) == CFG.player_apples == 1
    s = step(s, act(0, 0, 0, 0, P.BODY_EAT), 31); assert b2(s, P.B_APL) == 1 and b2(s, P.B_ABS) == 0       # 32 ticks to eat
    assert abs(float(s.players.pos[0, 0]) - 5.5) < 1e-6                                                    # stands still
    s = step(s, act(0, 0, 0, 0, P.BODY_EAT), 1); assert b2(s, P.B_APL) == 0 and b2(s, P.B_ABS) == 8 and b2(s, P.B_REG) == 99
    s = step(s, act(8, 0, 0, 0), 100); assert abs(float(s.players.hp[0]) - 14.) < 1e-6                    # +1 hp x 4 (regeneration II)
    s = step(s, act(0, 0, 0, 0, P.BODY_EAT), 40); assert b2(s, P.B_APL) == 0 and b2(s, P.B_EAT) == 0       # none left: nothing eaten
    s2 = step(mk2(), act(0, 0, 0, 0, P.BODY_EAT), 20); s2 = step(s2, act(8, 0, 0, 0), 1); assert b2(s2, P.B_EAT) == 0   # interrupted: restarts
    s3, e = hit(step(mk2(), act(8, 0, 0, 0), 1)._replace(), [4.], [(5.5, 64., 2.5)])
    s3 = s3._replace(players=s3.players._replace(b2=s3.players.b2.at[0, P.B_ABS].set(8.)))
    s4, e = hit(s3, [4.], [(5.5, 64., 2.5)]); assert float(s4.players.hp[0]) == float(s3.players.hp[0]) and abs(b2(s4, P.B_ABS) - 4.) < 1e-6   # absorption soaks first

def _walled(s, x0):
    b = np.array(Wd.dense(s.world, CFG)); b[x0:, :, 16:20] = C.STONE
    return s._replace(world=s.world._replace(base=jnp.asarray(b)[None], solid=Wd.pack(b, C.SOLID), opq=Wd.pack(b, C.OPAQUE)))

def test_knockback_moves_away_and_walls_stop_it():
    s = mk2(ppos=(10.5, 64., 5.5)); s, e = hit(s, [4.], [(8.5, 64., 5.5)]); assert e[0] == 4          # Echo at -x: push toward +x
    assert abs(b2(s, P.B_KX) + .4) < 1e-6 or b2(s, P.B_KX) > 0
    x0 = float(s.players.pos[0, 0]); s = step(s, act(8, 0, 0, 0), 30)
    dx = float(s.players.pos[0, 0]) - x0; assert .8 < dx < 3. and abs(float(s.players.pos[0, 2]) - 5.5) < 1e-6   # ~ .4 / .454-.09 relax, along +x only
    sw = _walled(mk2(ppos=(10.5, 64., 5.5)), 12); sw, _ = hit(sw, [4.], [(8.5, 64., 5.5)]); sw = step(sw, act(8, 0, 0, 0), 30)
    assert float(sw.players.pos[0, 0]) < 12 - P.PW + 1e-3 and b2(sw, P.B_KX) == 0                           # wall: stops flush, push zeroed
    cfg = CFG._replace(player_kb_res=.5); sr = mk2(cfg, ppos=(10.5, 64., 5.5)); sr, _ = hit(sr, [4.], [(8.5, 64., 5.5)], cfg)
    s0, _ = hit(mk2(ppos=(10.5, 64., 5.5)), [4.], [(8.5, 64., 5.5)]); assert abs(b2(sr, P.B_KX) - .5 * b2(s0, P.B_KX)) < 1e-6      # Gear.kb scales it

def test_strafe_is_perpendicular():
    s = mk2(ppos=(5.5, 64., 5.5), echoes=[(5.5, 64., 9.5)])                                                # Echo along +z
    for code, sx in ((P.BODY_STRAFE_L, -1), (P.BODY_STRAFE_R, 1)):
        t = step(s, act(8, 0, 0, 0, code), 1); dx, dz = np.asarray(t.players.pos[0] - s.players.pos[0])[[0, 2]]
        assert abs(dz) < 1e-5 and dx * sx > 0 and abs(abs(dx) - .9 * 4.3 / 20) < .01                  # sideways at walk * .9, no approach
        assert abs(float(t.players.yaw[0])) < .05                                                          # facing the Echo

def test_stamina_limited_sprint():
    s = step(mk2(), act(0, 2, 0, 0), 100); assert b2(s, P.B_EXH) == 1 and b2(s, P.B_STA) == 0
    x = float(s.players.pos[0, 0]); s = step(s, act(0, 2, 0, 0), 20); assert abs(float(s.players.pos[0, 0]) - x - 4.3) < .1   # exhausted: walks
    s = step(s, act(8, 0, 0, 0), 45); assert b2(s, P.B_EXH) == 0

def test_strike_path_through_echo_exec():
    """An Echo strike through echo_exec.tick: blocked when shielded and facing it, lands otherwise (and pushes the player)."""
    def go(blk):
        s = mk2(echoes=[(5.5, 64., 8.0)]); ec = s.echoes
        s = s._replace(echoes=ec._replace(act_kind=jnp.where(ec.alive, C.K["attack"], -1), act_tgt=jnp.where(ec.alive[:, None], s.players.pos[0], ec.act_tgt), next_decide=ec.next_decide + 10 ** 6))
        for _ in range(40):
            s = tick(s, CFG, act(8, 0, 0, 0, P.BODY_BLOCK if blk else 0), None); s = echo_exec.tick(s, CFG); s = s._replace(clock=s.clock + 1)
        return s
    assert float(go(True).players.hp[0]) == 20. and float(go(False).players.hp[0]) < 20.

def test_policy_head_emits_body_actions():
    pr = P.init_policy(jax.random.PRNGKey(0), body2=True); o = jnp.zeros(P.PO); h = jnp.zeros(P.PH)
    ls, _ = P.logits(pr, o, h); assert len(ls) == 5 and ls[4].shape == (P.NBODY,)
    n = np.array([int(P.act(pr, o, h, jax.random.PRNGKey(i))[0][4]) for i in range(200)]); assert (n == 0).mean() > .95      # starts near-never
    a, _ = P.act(P.init_policy(jax.random.PRNGKey(0)), o, h, jax.random.PRNGKey(1)); assert a.shape == (4,)                    # 4-head policy unchanged
    pr2 = dict(pr, bo=pr["bo"].at[-P.NBODY + P.BODY_BLOCK].set(30.)); a, _ = P.act(pr2, o, h, jax.random.PRNGKey(1)); assert int(a[4]) == P.BODY_BLOCK
    obs = jnp.zeros((3, P.PO)); acts = jnp.zeros((3, 5), jnp.int32); assert np.isfinite(float(P.bc_loss(pr, obs, acts)))
