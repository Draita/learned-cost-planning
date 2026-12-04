import types
import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C, perception as P
from jax_arena.state import Cfg, World, Echoes, Players

E = C.E
CFG = Cfg(W=100, D=40, x0=0, z0=0)
NAN = np.nan
K = C.K

def make_world(wall_x=None, dark=False):
    b = np.zeros((CFG.W, CFG.D, C.H), np.uint8); b[:, :, :C.FLOOR - C.Y0] = C.STONE
    if wall_x is not None: b[wall_x, :, C.FLOOR - C.Y0:C.FLOOR - C.Y0 + 8] = C.STONE
    z3 = jnp.zeros(3, jnp.float32)
    return World.build(blocks=jnp.asarray(b), roof=jnp.zeros((CFG.W, CFG.D), jnp.int32), gh=jnp.zeros((CFG.W, CFG.D), jnp.int32),
                 dark=jnp.full((CFG.W, CFG.D), dark), torch=jnp.zeros((C.NTORCH, 3), jnp.int32), torch_n=jnp.int32(0), nest=z3, exit=z3,
                 brk_cell=jnp.zeros((C.NBRK, 3), jnp.int32), brk_prog=jnp.zeros(C.NBRK), brk_on=jnp.zeros(C.NBRK, bool),
                 chg_cell=jnp.zeros((C.NCHG, 3), jnp.int32), chg_old=jnp.zeros(C.NCHG, jnp.uint8), chg_n=jnp.int32(0))

def make_echoes(pos0, yaw0=-np.pi / 2, alive=(1,)):
    f = lambda *s, v=NAN: jnp.full(s, v, jnp.float32); i = lambda *s, v=0: jnp.full(s, v, jnp.int32)
    pos = np.zeros((E, 3), np.float32); pos[:, 0] = 90.5; pos[:, 1] = 64; pos[:, 2] = 5.5 + 5 * np.arange(E)
    pos[0] = pos0
    al = np.zeros(E, bool); al[:len(alive)] = [bool(a) for a in alive]
    yaw = np.zeros(E, np.float32); yaw[0] = yaw0
    return Echoes(pos=jnp.asarray(pos), vel=f(E, 3, v=0.), yaw=jnp.asarray(yaw), hp=f(E, v=20.), alive=jnp.asarray(al), act_kind=i(E, v=-1),
                  act_tgt=f(E, 3), act_idx=i(E), act_t=i(E), windup=i(E), recover=i(E), rock_cd=f(E, v=0.), charges=i(E), carried=i(E),
                  brk_slot=i(E, v=-1), next_decide=i(E), seen_pos=f(E, 3), seen_look=f(E, 3), seen_vel=f(E, 3), seen_tick=i(E, v=-1),
                  seen_direct=jnp.zeros(E, bool), heard_pos=f(E, 3), heard_tick=i(E, v=-10 ** 6), mate_known=jnp.zeros((E, E), bool),
                  strike_at=i(E, v=-1), heard_sig=f(E, 12), reply=f(E, 4), reply_ready=jnp.zeros(E, bool), caller_dist=f(E),
                  visited=f(E, 8, 3), c_kind=i(E, v=-1), c_name=i(E, v=-1), c_switched=i(E), c_last=i(E, v=-2 ** 30), gru_h=f(E, 0))

def make_player(pos, yaw=0., **kw):
    z = lambda v, d=jnp.float32: jnp.asarray([v], d)
    p = dict(pos=jnp.asarray([pos], jnp.float32), vel=jnp.zeros((1, 3), jnp.float32), yaw=z(yaw), hp=z(20.), dead=z(False, bool),
             escaped=z(False, bool), loot_t=z(0, jnp.int32), sneak=z(False, bool), sprint=z(False, bool), moving=z(False, bool),
             swung=z(False, bool), noise_t=z(-10 ** 6, jnp.int32), blocks=z(0, jnp.int32), swing_cd=z(0, jnp.int32), brk_slot=z(-1, jnp.int32),
             h=jnp.zeros((1, 0), jnp.float32))
    for k, v in kw.items(): p[k] = jnp.asarray([v], p[k].dtype)
    return Players(**p)

def st(world, ec, pl, clock=0): return types.SimpleNamespace(world=world, echoes=ec, players=pl, clock=jnp.int32(clock))

@jax.jit
def _sense(w, ec, pl, clock, key, hurt):
    return P.sense(types.SimpleNamespace(world=w, echoes=ec, players=pl, clock=clock), CFG, key, hurt)

def sense(s, key, hurt=None):
    return _sense(s.world, s.echoes, s.players, s.clock, key, jnp.zeros(E, bool) if hurt is None else hurt)

def seen_count(s, n=24, hurt=None):
    r = [sense(s, jax.random.PRNGKey(i), hurt) for i in range(n)]
    return sum(int(x.seen_tick[0] == int(s.clock)) for x in r), r

E0 = [10.5, 64, 20.5]
def scene(px=30.5, yaw=-np.pi / 2, wall=None, dark=False, clock=0, **pk):
    return st(make_world(wall, dark), make_echoes(E0, yaw), make_player([px, 64, 20.5], **pk), clock)

def test_open_sight_and_fields():
    n, r = seen_count(scene())
    assert n >= 17
    x = next(x for x in r if x.seen_tick[0] == 0)
    assert abs(float(x.seen_pos[0, 0]) - 30.5) < 1.5 and bool(x.seen_direct[0]) and np.isnan(x.heard_pos[0, 0])
    assert np.allclose(x.seen_look[0], [0, 0, 1], atol=1e-5)          # player yaw 0 -> look +z
    assert not np.asarray(x.mate_known).any()                           # the other Echoes are dead

def test_stagger():
    assert seen_count(scene(clock=1))[0] == 0                          # echo 0 refreshes when (clock + 0) % 5 == 0

def test_wall_blocks():
    assert seen_count(scene(wall=20))[0] == 0
    assert seen_count(scene(wall=40))[0] > 0                           # a wall behind the player hides nothing

def test_cone_and_hurt():
    assert seen_count(scene(yaw=-np.pi / 2 + np.radians(80)))[0] > 0
    assert seen_count(scene(yaw=-np.pi / 2 + np.radians(120)))[0] == 0
    h = jnp.zeros(E, bool).at[0].set(True)
    assert seen_count(scene(yaw=np.pi / 2), hurt=h)[0] > 0             # hurt = alert: the cone no longer applies (range and LOS still do)
    assert seen_count(scene(yaw=np.pi / 2, wall=20), hurt=h)[0] == 0

def test_range_sneak_dark():
    assert seen_count(scene(px=75.5), n=30)[0] == 0                    # 65 > 64
    assert seen_count(scene(px=60.5), n=30)[0] > 0
    assert seen_count(scene(px=60.5, sneak=True), n=30)[0] == 0        # 50 > 64 * .7
    assert seen_count(scene(px=45.5, sneak=True), n=30)[0] > 0         # 35 < 44.8
    assert seen_count(scene(px=50.5, dark=True), n=30)[0] == 0         # light 4 -> range 33.3
    assert seen_count(scene(px=30.5, dark=True), n=30)[0] > 0

def test_hearing_through_wall():
    n, r = seen_count(scene(px=20.5, wall=15, moving=True))            # d = 10, wall between: not seen, heard through walls
    assert n >= 22                                                      # hearLast: the heard place becomes the last-known place
    x = r[0]; assert not bool(x.seen_direct[0]) and x.heard_tick[0] == 0
    assert np.linalg.norm(np.asarray(x.heard_pos[0]) - [20.5, 64, 20.5]) < 12
    assert np.allclose(np.linalg.norm(np.asarray(x.seen_look[0])), 1, atol=1e-5)
    assert seen_count(scene(px=20.5, wall=15))[0] <= 5                  # a silent player is only heard by the rare fidget
    assert seen_count(scene(px=36.5, wall=15, moving=True, sprint=True))[0] <= 1   # d = 26 > 16: a sprint through stone is below the threshold

def test_footsteps_open_air():
    _, ev = seen_count(scene(px=36.5, moving=True, sprint=True))        # d = 26: .55 / (1 + .08 * 26^1.5) = .048 > .03
    assert sum(int(x.heard_tick[0] == 0) for x in ev) >= 20

def test_visited_ring():
    s = st(make_world(), make_echoes(E0), make_player([30.5, 64, 20.5]), clock=100)
    out = sense(s, jax.random.PRNGKey(0))
    assert np.allclose(out.visited[0, -1], E0) and np.isnan(out.visited[0, 0, 0]) and np.isnan(out.visited[1, -1, 0])

def _pack(world=None):
    ec = make_echoes(E0, alive=(1, 1, 1, 1, 0, 0))
    pos = np.asarray(ec.pos).copy(); pos[1] = [20.5, 64, 20.5]; pos[2] = [14.5, 64, 24.5]; pos[3] = [60.5, 64, 20.5]   # 3 is 50 away
    s = st(world or make_world(), ec._replace(pos=jnp.asarray(pos)), make_player([30.5, 64, 20.5]))
    return sense(s, jax.random.PRNGKey(0)), s

def test_mates():
    ec, s = _pack(); mk = np.asarray(ec.mate_known)
    assert mk[0, 1] and mk[0, 2] and mk[1, 0] and mk[0, 3] and mk[3, 0]  # 3: beyond signal_range 48 but mutually in sight (<= 64)
    assert not mk[0, 4] and not mk[4, 0] and not mk.diagonal().any()
    ec2, _ = _pack(make_world(35))
    assert not ec2.mate_known[0, 3] and ec2.mate_known[0, 1]

def test_signal_routing():
    ec, _ = _pack(); clk = jnp.int32(0)
    a = P.signal(ec, CFG, 0, K["signalA"], 0, clk)                       # A: every alive Echo within 48 (1 and 2; 3 is 50 away)
    hs = np.asarray(a.heard_sig)
    assert hs[1, 0] == 10. and hs[1, 1] == 0 and np.isnan(hs[0]).all() and np.isnan(hs[3]).all() and not np.isnan(hs[2, 0])
    assert np.isnan(hs[1, 3]) and a.reply_ready[1] and a.reply_ready[2] and not a.reply_ready[3] and abs(a.caller_dist[1] - 10) < 1e-5
    assert np.isnan(hs[1, 2])                                             # no last-known prey place yet -> caller->prey NaN
    c = P.signal(ec, CFG, 0, K["signalC"], 0, clk)                        # C/m0: nearest known mate within range = 2
    assert not np.isnan(c.heard_sig[2, 6]) and np.isnan(c.heard_sig[1]).all()
    d1 = P.signal(ec, CFG, 0, K["signalD"], 1, clk)                       # D/m1: second nearest = 1
    assert not np.isnan(d1.heard_sig[1, 9]) and np.isnan(d1.heard_sig[2]).all()
    cn = P.signal(ec, CFG, 0, K["signalC"], 3, clk)                       # /near: all within 16
    assert not np.isnan(cn.heard_sig[1, 6]) and not np.isnan(cn.heard_sig[2, 6]) and np.isnan(cn.heard_sig[3]).all()
    r = P.signal(a, CFG, 1, K["signalE"], 0, clk)                         # echo 1 answers E: the caller (echo 0) hears reply[0:2] = (age 0, dist 10)
    assert r.reply[0, 0] == 0 and abs(r.reply[0, 1] - 10) < 1e-5 and np.isnan(r.reply[2]).all()
    assert not r.reply_ready[1] and np.isnan(r.caller_dist[1])
    f = P.signal(a, CFG, 2, K["signalF"], 0, clk)
    assert np.isnan(f.reply[0, 0]) and f.reply[0, 2] == 0 and not np.isnan(f.reply[0, 3])
    assert np.isnan(np.asarray(P.signal(ec, CFG, 1, K["signalE"], 0, clk).reply)).all()      # nobody to answer
    assert np.isnan(np.asarray(P.signal(ec, CFG, 0, K["attack"], 0, clk).heard_sig)).all()   # not a signal

def test_aging():
    ec, s = _pack(); a = P.signal(ec, CFG, 0, K["signalA"], 0, jnp.int32(0))
    out = sense(st(s.world, a, s.players, clock=1), jax.random.PRNGKey(1))
    assert abs(out.heard_sig[1, 1] - .05) < 1e-6 and out.reply_ready[1]
    for t in range(2, 45): out = sense(st(s.world, out, s.players, clock=t), jax.random.PRNGKey(t))
    assert not out.reply_ready[1] and np.isnan(out.caller_dist[1]) and not np.isnan(out.heard_sig[1, 1])   # reply window 40 ticks; the call is remembered

def test_player_view():
    ec = make_echoes([30.5, 64, 20.5], alive=(1, 1, 0, 0, 0, 0))
    pos = np.asarray(ec.pos).copy(); pos[1] = [30.5, 64, 30.5]; ec = ec._replace(pos=jnp.asarray(pos))
    pl = make_player([10.5, 64, 20.5], yaw=-np.pi / 2)                    # looks +x: echo 0 straight ahead, echo 1 at 27 deg
    v = np.asarray(P.player_view(st(make_world(), ec, pl), CFG))
    assert v[0, 0] == 1 and abs(v[0, 1] - 20) < 1e-4 and abs(v[0, 2]) < 1e-4 and abs(v[0, 3] - np.hypot(20, .9 - 1.62)) < 1e-3
    assert v[1, 0] == 1 and abs(v[1, 2] - 10) < 1e-4
    assert (v[2:] == 0).all()                                             # dead
    assert (np.asarray(P.player_view(st(make_world(20), ec, pl), CFG)) == 0).all()
    assert (np.asarray(P.player_view(st(make_world(), ec, make_player([10.5, 64, 20.5], yaw=np.pi / 2)), CFG)) == 0).all()   # looking away

def test_jit_vmap():
    n = 4; s = scene(px=30.5)
    stack = lambda t: jax.tree_util.tree_map(lambda x: jnp.stack([x] * n), t)
    ecs, ws, pls = stack(s.echoes), stack(s.world), stack(s.players)
    keys = jax.random.split(jax.random.PRNGKey(0), n)
    fn = lambda w, e, p, k: P.sense(types.SimpleNamespace(world=w, echoes=e, players=p, clock=jnp.int32(0)), CFG, k)
    out = jax.jit(jax.vmap(fn))(ws, ecs, pls, keys)
    assert out.seen_pos.shape == (n, E, 3) and out.mate_known.shape == (n, E, E)
    single = jax.jit(fn)(s.world, s.echoes, s.players, keys[2])
    assert np.allclose(np.asarray(out.seen_pos[2]), np.asarray(single.seen_pos), equal_nan=True)
    g = jax.jit(jax.vmap(lambda e: P.signal(e, CFG, 0, K["signalA"], 0, jnp.int32(0))))
    assert g(ecs).heard_sig.shape == (n, E, 12)
    v = jax.jit(jax.vmap(lambda w, e, p: P.player_view(types.SimpleNamespace(world=w, echoes=e, players=p), CFG)))(ws, ecs, pls)
    assert v.shape == (n, E, 4)
