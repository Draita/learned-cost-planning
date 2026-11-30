"""Offline check of the prey-mode scenarios in train.py: adaptive health, the hunt_back loop, and the layouts of
farm_base, night_base, long_session and hunt_back (commands built, routes checked). No Minecraft, no Docker: craftground
is stubbed, main() is skipped, and stepping is stubbed (the live checks need a world).
Run: python test_scenarios.py"""
import ast, json, math, os, pathlib, random, sys, tempfile, types

HERE = pathlib.Path(__file__).parent
os.environ['PREY'], os.environ['LONG'] = '1', '1'
src = (HERE / 'train.py').read_text()
ast.parse(src)  # the whole file must parse
src = src[:src.rindex('try:\n    main()')]  # everything but the entry point
for name in ('craftground', 'craftground.environment', 'craftground.environment.action_space',
             'craftground.initial_environment_config'):
    sys.modules[name] = types.ModuleType(name)
sys.modules['craftground.environment.action_space'].ActionSpaceVersion = None
sys.modules['craftground.environment.action_space'].no_op_v2 = None
sys.modules['craftground.initial_environment_config'].InitialEnvironmentConfig = None
sys.modules['craftground.initial_environment_config'].WorldType = None
g = {'__name__': 'train_under_test', '__file__': str(HERE / 'train.py')}
exec(compile(src, 'train.py', 'exec'), g)

failed = []


def check(cond, what):
    print(('ok   ' if cond else 'FAIL ') + what)
    if not cond:
        failed.append(what)


class Rec:
    """Records every world command; nothing is run."""

    def __init__(self):
        self.cmds = []

    def run(self, *cmds, attack=False):
        self.cmds += list(cmds)

    def respawn(self):
        pass


class StubEp:
    """Enough of Episode for the scenario functions. step() counts ticks and raises Dead after STEP_LIMIT."""
    STEP_LIMIT = 300
    scored, done, truth = False, 0, None

    def __init__(self, seed):
        self.rng, self.world = random.Random(seed), Rec()
        self.ticks, self.hits, self.creature, self.los, self.hidden, self.watching = 0, 0, None, None, True, False
        self.vis_ticks = self.watch_ticks = 0
        self.registered, self.notice_progress, self._notice_hits = True, 0.0, 0  # the stare tests start from a noticed creature
        self.pos, self.look, self.heal, self.dead, self.gone, self.used = (0.5, 101, 0.5), (0.5, 102.6, 10.5), True, False, False, None

    def build(self, player, creature, *terrain):
        self.world.cmds += list(terrain)
        self.pos = (player[0], 101, player[1])

    def stay(self, ticks, look=None, each=None):
        self.ticks += ticks

    def step(self, attack=False):
        self.ticks += 1
        if self.ticks > self.STEP_LIMIT:
            raise g['Dead']()


# the scenario loops call run_targets/run_reach, which step the body: here they only report success
g['run_targets'] = lambda ep, lay: (True, 0, 0, 0, len(lay['targets']))
g['run_reach'] = lambda ep, lay: (True, 0, 0)

# --- adaptive health: the rule ---
n, d0 = g['next_difficulty'], dict(g['DIFF_START'])
d = n(n(d0, True, False), True, False)
check(d['player_hp'] == 14 and d['p_died'] == 0, f'2 deaths in a row: player +4 to 14, streak restarts: {d}')
check(n(n(dict(d0, player_hp=18), True, False), True, False)['player_hp'] == 20, 'player health capped at 20')
check(n(d0, True, False)['player_hp'] == 10 and n(d0, True, False)['p_died'] == 1, 'one death changes nothing yet')
d = d0
for _ in range(3):
    d = n(d, False, False)
check(d['player_hp'] == 8 and d['p_lived'] == 0, f'3 survivals in a row: player -2 to 8: {d}')
for _ in range(6):
    d = n(d, False, False)
check(d['player_hp'] == 6, f'player health floored at 6: {d["player_hp"]}')
d = n(n(d0, True, True), False, False)
check(d['p_died'] == 0 and d['p_lived'] == 1 and d['c_killed'] == 0 and d['c_lived'] == 1,
      f'a survival after a death resets the death streak: {d}')
d = n(n(d0, False, True), False, True)
check(d['creature_hp'] == 100.0 and d['c_killed'] == 0, f'2 creature kills in a row: x1.25 from 80 to 100: {d}')
check(n(n(dict(d0, creature_hp=350.0), False, True), False, True)['creature_hp'] == 400.0, 'creature health capped at normal 400')
d = dict(d0, creature_hp=100.0)
for _ in range(3):
    d = n(d, False, False)
check(d['creature_hp'] == 80.0, f'3 creature survivals step back to 80: {d["creature_hp"]}')
d = dict(d0)
for _ in range(70):
    d = n(d, False, False)
check(d['creature_hp'] == 1.0, f'creature health floored at 1: {d["creature_hp"]}')

# --- persistence: path, load, fallback, compare keeps the value fixed
tmp = pathlib.Path(tempfile.mkdtemp())
g['OUT'], g['MEM_DIR'], g['WORKER'], g['MODE'] = tmp, tmp / 'memory', '0', 'train'
check(g['difficulty_path']() == tmp / 'difficulty.json', 'worker 0 saves to out/difficulty.json')
g['WORKER'] = '2'
check(g['difficulty_path']() == tmp / 'memory' / 'worker-2' / 'difficulty.json', 'other workers save under memory/worker-<n>')
g['WORKER'] = '0'
check(g['difficulty_load']() == g['DIFF_START'], 'missing file gives the start values')
(tmp / 'difficulty.json').write_text(json.dumps({'nope': 1}))
check(g['difficulty_load']() == g['DIFF_START'], 'a file with other keys gives the start values')
(tmp / 'difficulty.json').write_text('{"x"')
check(g['difficulty_load']() == g['DIFF_START'], 'a broken file gives the start values')

# --- hunt_back: loop runs, the player dies at tick 300, the creature scores 1, the rule is saved for next time
g['DIFF'].clear()
g['DIFF'].update(g['DIFF_START'])
ep = StubEp(1)
score = g['run_scenario']('hunt_back', g['hunt_back'], ep)
check(score == 1.0 and ep.dead, f'a death ends hunt_back as a creature win: score {score}')
check(ep.used == dict(player=10, creature=80.0), f'hunt_back ran with the current health: {ep.used}')
check(any('minecraft:generic.max_health base set 10' in c for c in ep.world.cmds), 'player max health set to the current value')
check(any('generic.max_health base set 80.0' in c for c in ep.world.cmds), 'creature max health set to the current value')
check(any('armor.head' in c and 'diamond_helmet' in c for c in ep.world.cmds), 'diamond armour is put on')
check(any('weapon.mainhand' in c and 'diamond_sword' in c for c in ep.world.cmds), 'diamond sword is put in hand')
check(any(c == 'effect clear @s minecraft:resistance' for c in ep.world.cmds), 'resistance from build is cleared')
check(any(c.startswith('attribute @s minecraft:generic.max_health base set 20') for c in ep.world.cmds), 'player attributes reset after the scenario')
check(g['DIFF']['p_died'] == 1 and g['DIFF']['player_hp'] == 10, f'one death is saved, health not moved yet: {g["DIFF"]}')
saved = json.loads((tmp / 'difficulty.json').read_text())
check(set(saved) == set(g['DIFF_START']) and saved['p_died'] == 1, 'difficulty.json holds the new state')
check(g['LAST_HUNT'].get('died') is True and g['LAST_HUNT']['used']['creature'] == 80.0, 'LAST_HUNT holds the row values')

# compare: the same fixed health, nothing written
g['MODE'] = 'compare'
before = dict(g['DIFF'])
(tmp / 'difficulty.json').unlink()
ep2 = StubEp(2)
g['run_scenario']('hunt_back', g['hunt_back'], ep2)
check(g['DIFF'] == before and not (tmp / 'difficulty.json').exists(), 'compare: health fixed and difficulty.json not written')
g['MODE'] = 'train'

# a creature kill ends the episode without a death and moves the creature health after two kills
g['DIFF'].update(g['DIFF_START'])
ep3 = StubEp(3)
ep3.creature = (0.5, 0.5, 0.5)
orig_step = StubEp.step


def kill_step(self, attack=False):
    self.ticks += 1
    self.gone = self.ticks > 50
    if self.ticks > 60:
        raise AssertionError('loop should have ended on the creature being gone')


StubEp.step = kill_step
try:
    g['hunt_back'](ep3)
    check(ep3.gone and not ep3.dead, 'a creature kill is not a player death')
finally:
    StubEp.step = orig_step

# --- SCENARIOS registration
for k in ('hunt_back', 'farm_base', 'night_base', 'long_session'):
    check(k in g['SCENARIOS'], f'{k} is registered (PREY and LONG set)')
check(g['PREY_VERSION'] == 13, 'PREY_VERSION is 13')
check(set(g['PREY_SCENES']) == {'farm_base', 'night_base', 'long_session', 'seek'}, 'prey scenes list')
check('seek' in g['SCENARIOS'], 'seek is registered (PREY set)')

# --- run_scenario: a death in a prey scene scores 0 for the prey and still resets
def dies(ep):
    raise g['Dead']()


ep4 = StubEp(4)
score = g['run_scenario']('farm_base', dies, ep4)
check(score == 1.0 and g['LAST_PREY']['farm_base'] == 0.0, 'prey scene death: prey score 0, hunter side 1')
check(any('generic.max_health base set 20' in c for c in ep4.world.cmds), 'player reset after a death')

# --- layouts: commands built and every route checked, for several seeds
for seed in range(5):
    ep = StubEp(seed)
    g['farm_base'](ep)
    check(len(ep.world.cmds) >= 8 and any('wheat' in c for c in ep.world.cmds), f'farm_base seed {seed}: field and crops built')

    ep = StubEp(seed)
    g['night_base'](ep)
    cmds = ep.world.cmds
    check('time set midnight' in cmds and any('torch' in c for c in cmds) and any('glass_pane' in c for c in cmds),
          f'night_base seed {seed}: night, torches and windows built')
    check(any('time set noon' == c for c in cmds), f'night_base seed {seed}: time set back to noon')

    ep = StubEp(seed)
    g['long_session'](ep)
    cmds = ep.world.cmds
    check(sum('oak_log' in c for c in cmds) == 3 and sum('iron_ore' in c for c in cmds) == 3,
          f'long_session seed {seed}: three trees and three ores')

    ep = StubEp(seed)
    lay = g['hunt_layout'](ep.rng)
    g['check_route'](lay, 'hunt_back')  # raises if the start cannot reach the cover or the ground
    check(len(lay['cmds']) > 0 and lay['start'] == g['OPEN_START'], f'hunt_back seed {seed}: cover built, start reachable')

# the house: its visit cells are reachable from the start, and HOME is reachable too
for night in (False, True):
    lay = g['house_layout'](random.Random(0), 'x', night)
    g['check_route'](lay, f'house night={night}')
    door = g['search'](g['cell_of'](lay['start']), lay['walk'], goal=lambda c: c == g['HOME'])[1]
    check(door is not None, f'house night={night}: HOME reachable from the start')

# --- probe: the mode name and los fields are read (old probe without los gives None)
class ProbeWorld:
    def __init__(self, line):
        self.line = line

    def run(self, *cmds, attack=False, move=None):
        return types.SimpleNamespace(chat_messages=[types.SimpleNamespace(message=self.line)], health=20.0)


ep = g['Episode'](ProbeWorld('goapprobe=0.50 101.00 5.50 1 0 Goal WALK 20.0 0 0 0'), random.Random(0))
ep.step()
check(ep.mode == 'WALK' and ep.los is False and ep.creature == (0.5, 101.0, 5.5), f'probe fields read: mode {ep.mode}, los {ep.los}')
ep = g['Episode'](ProbeWorld('goapprobe=0.50 101.00 5.50 1 1 Goal SNEAK 20.0 1 0 0'), random.Random(0))
ep.step()
check(ep.mode == 'SNEAK' and ep.los is True, 'probe los 1 read as True')

# --- prey hearing: walking within 6, running within 14, sneaking, crawling, still: silent
def ear(mode, dist):
    ep = StubEp(0)
    ep.pos, ep.creature, ep.mode = (0.5, 101, 0.5), (0.5, 101, 0.5 + dist), mode
    return ep


for mode, dist, want in (('WALK', 5, True), ('WALK', 7, False), ('RUN', 13, True), ('RUN', 15, False),
                         ('SNEAK', 1, False), ('CRAWL', 1, False), ('FREEZE', 1, False), ('none', 1, False)):
    check(g['heard'](ear(mode, dist)) == want, f'heard {mode} at {dist} blocks is {want}')


class Sight:
    def observe(self, ep):
        pass


seen, _ = g['sense'](ear('WALK', 5), None, -999, 0, Sight(), ears=True)
check(seen == (0.5, 5.5), f'a heard walker becomes the last seen spot: {seen}')
seen, _ = g['sense'](ear('SNEAK', 5), None, -999, 0, Sight(), ears=True)
check(seen is None, 'a sneaking creature is not heard')
seen, _ = g['sense'](ear('WALK', 5), None, -999, 0, Sight())
check(seen is None, 'hunter side (hunt_back, ears off): a walker is not heard')

# --- breed: ranking is seed-adjusted; the 25% re-run picks the top knob set on its least measured seed
S, V, T, U = ({'WORK_SAFE': x} for x in (.9, .3, .6, .1))
done = [dict(set='s', seed=0, score=.7, params=S), dict(set='s', seed=0, score=.9, params=V),
        dict(set='s', seed=1, score=.6, params=T), dict(set='s', seed=1, score=.1, params=U)]
check(g['ranked'](done)[0][1]['params'] == T, 'ranking: the row that ran on the hard seed wins after the seed mean is removed')
check(max(done, key=lambda r: r['score'])['params'] == V, 'raw max would pick the easy-seed row (the old rule)')
rerun_seed = {g['knob_hash'](S): 1, g['knob_hash'](V): 1, g['knob_hash'](T): 0}  # the seed each set has fewest rows on
kinds, bad = set(), []
for i in range(300):
    p, s = g['breed'](random.Random(i), done, 3)
    h = g['knob_hash'](p)
    kinds.add('rerun' if h in rerun_seed else 'child')
    if (rerun_seed.get(h, 3)) != s:
        bad.append((i, h, s))
check(kinds == {'rerun', 'child'}, 'both re-runs (about 25%) and children are produced')
check(not bad, f're-runs use the least measured seed, children keep the given seed: {bad[:3]}')

# --- registration: the bot notices the creature after a delay (angle part + distance part), decaying when unseen
def notice_ep(dist, deg=0.0):
    """Bot at the origin looking along +z; the creature dist blocks away, deg degrees off the centre of the screen."""
    ep = StubEp(0)
    ep.registered, ep.notice_progress = False, 0.0
    t = math.radians(deg)
    ep.pos, ep.look = (0.5, 101, 0.5), (0.5, 102.6, 10.5)
    ep.creature = (0.5 + dist * math.sin(t), 101, 0.5 + dist * math.cos(t))
    ep.los = True
    return ep


def notice_run(ep, ticks, seen=True):
    """Runs notice_update for ticks ticks, seen or not; returns the tick it first registers (None if it does not)."""
    first = None
    for i in range(ticks):
        ep.los = seen
        g['Episode'].notice_update(ep)
        if ep.registered and first is None:
            first = i + 1
    return first


check(g['notice_need'](notice_ep(8)) == 0, 'notice: centre and near needs no delay')
check(abs(g['notice_need'](notice_ep(80)) - 16) < 1e-9, 'notice: centre and far needs 16 ticks')
check(abs(g['notice_need'](notice_ep(80, 55)) - 28) < 1e-6, 'notice: corner (screen edge) and far needs 28 ticks')
check(g['notice_need'](notice_ep(8, 55)) > 11.9, 'notice: the screen edge near needs the 12 angle ticks')
check(g['notice_need'](notice_ep(8, 9)) == 0, 'notice: within 10 degrees of the centre adds no angle delay')
check(notice_run(notice_ep(8), 3) == 1, 'notice: centre and near registers on the first seen tick')
check(notice_run(notice_ep(80), 40) == 16, 'notice: centre and far registers at tick 16')
check(notice_run(notice_ep(80, 55), 40) == 28, 'notice: corner and far registers at tick 28, the slowest')
ep = notice_ep(80, 70)  # outside the 55 degree field: no progress at all
check(notice_run(ep, 60) is None and ep.notice_progress == 0, 'notice: outside the 55 degree field never registers')
ep = notice_ep(80)  # flicker: 5 seen, 10 unseen (decays to 0), 5 seen: does not register
check(notice_run(ep, 5) is None and notice_run(ep, 10, seen=False) is None and notice_run(ep, 5) is None,
      'notice: a flicker (5 seen, 10 unseen, 5 seen) does not register')
ep = notice_ep(80)  # contact damage registers at once, however far or off the screen
ep.hits = 1
g['Episode'].notice_update(ep)
check(ep.registered, 'notice: contact damage registers at once')
ep = notice_ep(8)  # not registered: the stare and the sighting see nothing
ep.registered = False
check(g['in_view'](ep) is False and g['stare_step'](ep, dict(on=False, start=0, spent=False), None, 0, False) is None,
      'notice: an unregistered creature is not stared at')
ep.registered = True
check(g['in_view'](ep) is True, 'notice: a registered visible creature is seen')

# --- prey stare: crosshair on a visible creature, hold 5 s after losing it, capped, never over flight or a close hunter
def stare_ep(dist, los):
    ep = StubEp(0)
    ep.pos, ep.creature, ep.los, ep.watching = (0.5, 101, 0.5), (0.5, 101, 0.5 + dist), los, los
    return ep


ep = stare_ep(8, True)
st = dict(on=False, start=0, spent=False)
check(g['stare_step'](ep, st, (0.5, 8.5), 0, False) == 'view', 'stare: a visible creature 8 blocks off is stared at')
check(ep.look == (0.5, g['Y'] + 1.0, 8.5), f'stare: crosshair on the creature centre: {ep.look}')
check(ep.vis_ticks == 1 and ep.watch_ticks == 1, 'stare: visible and watched ticks counted')
ep = stare_ep(8, True)
st = dict(on=False, start=0, spent=False)
check(g['stare_step'](ep, st, (0.5, 8.5), 0, True) is None, 'stare: never over flight')
ep = stare_ep(3, True)
st = dict(on=False, start=0, spent=False)
check(g['stare_step'](ep, st, (0.5, 3.5), 0, False) is None, 'stare: a creature closer than STARE_NEAR is left to the planner')

# hold: lost sight at tick 0, faces the last seen spot until STARE_GONE ticks unseen, then back to the task
ep = stare_ep(8, False)
st = dict(on=True, start=0, spent=False, cap=10 ** 6)  # the hold is judged on STARE_GONE alone, not the stare cap
check(g['stare_step'](ep, st, (0.5, 8.5), 0, False) == 'hold', 'hold: faces the last seen spot after losing sight')
check(ep.look == (0.5, g['Y'] + 1.0, 8.5), 'hold: look at the last seen spot')
ep.ticks = g['STARE_GONE'] - 1
check(g['stare_step'](ep, st, (0.5, 8.5), 0, False) == 'hold', 'hold: still held just before 5 s')
ep.ticks = g['STARE_GONE']
check(g['stare_step'](ep, st, (0.5, 8.5), 0, False) is None and st['on'] is False, 'hold: 5 s unseen ends the stare')

# cap: a stare lasts stare_need(distance at the start) + STARE_MARGIN ticks, then waits for the creature to be truly gone
check(abs(g['stare_need'](16) - 40) < 1e-9 and abs(g['stare_need'](48) - 120) < 1e-9 and abs(g['stare_need'](80) - 200) < 1e-9,
      'stare need: 40 at 16 blocks, 120 at 48, 200 at 80')
ep = stare_ep(8, True)
st = dict(on=False, start=0, spent=False)
for _ in range(g['STARE_MARGIN'] + 40 + 1): g['stare_step'](ep, st, (0.5, 8.5), ep.ticks, False)
check(g['stare_step'](ep, st, (0.5, 8.5), ep.ticks, False) is None and st['spent'], 'stare: spent, no second stare while the creature is still around')
check(abs(g['stare_need'](4) - 40) < 1e-9 and abs(g['stare_need'](120) - 200) < 1e-9, 'stare need: clamped outside 16..80 blocks')
for dist in (8, 48, 80):
    ep = stare_ep(dist, True)
    seen = (ep.pos[0], ep.pos[2] + dist)
    st = dict(on=False, start=0, spent=False)
    cap = math.ceil(g['stare_need'](dist) + g['STARE_MARGIN'])
    took = [g['stare_step'](ep, st, seen, ep.ticks, False) for _ in range(cap + 5)]
    check(took.count('view') == cap and took[-1] is None and st['spent'], f'stare at {dist} blocks: capped at {cap} ticks')
ep = stare_ep(8, True)
st = dict(on=False, start=0, spent=False)
check(g['stare_step'](ep, st, (0.5, 8.5), 0, False) == 'view' and st['cap'] == math.ceil(g['stare_need'](8) + g['STARE_MARGIN']), 'stare: cap fixed at the start distance')

# bonus: share of visible ticks in facing and sight, small
ep = stare_ep(8, True)
ep.vis_ticks, ep.watch_ticks = 10, 5
check(abs(g['stare_bonus'](ep) - g['STARE_BONUS'] / 2) < 1e-9, 'stare bonus: half the visible ticks watched gives half the bonus')
check(g['stare_bonus'](StubEp(0)) == 0.0, 'stare bonus: nothing without visible ticks')

# --- seek: score, side order, and the search with in_view, sense and go stubbed
check(g['seek_score'](0, False, False) == 0.0, 'seek: found at once scores 0')
check(g['seek_score'](g['SEEK_TICKS'], False, False) == 1.0, 'seek: never found, near end: 1')
check(abs(g['seek_score'](g['SEEK_TICKS'], True, False) - g['SEEK_FAR_SHARE']) < 1e-9, 'seek: never found, far end: 80 percent')
check(abs(g['seek_score'](g['SEEK_TICKS'], False, True) - .5) < 1e-9, 'seek: a hit halves the score')

walk = {(x, z) for x in range(-3, 4) for z in range(-3, 4)}
anchor = g['center']((0, 0))
sides = {g['seek_cells'](walk, anchor, random.Random(s))[0][0] < 0 for s in range(20)}
check(sides == {True, False}, 'seek: the side searched first is random')

saved_seek = {k: g[k] for k in ('in_view', 'sense', 'go')}


def seek_run(in_view_fn, sense_fn, dist=None, creature=None):
    g['in_view'], g['sense'], g['go'] = in_view_fn, sense_fn, lambda ep, walk, goal, speed: True
    ep = StubEp(5)
    ep.STEP_LIMIT, ep.creature, ep.gone = 10 ** 6, creature, False
    ep.dist = lambda: dist or 0
    try:
        score = g['seek'](ep)
    finally:
        g.update(saved_seek)
    return score


seen_at_wall = lambda ep, seen, t, hit, sight, ears=False: ((0.5, 5.5), 0)
never_seen = lambda ep, seen, t, hit, sight, ears=False: (None, t)
check(seek_run(lambda ep: False, never_seen) == 0.0 and g['LAST_PREY']['seek'] == 1.0, 'seek: never seen scores 0')
check(seek_run(lambda ep: True, seen_at_wall) == 0.0 and g['LAST_PREY']['seek'] == 1.0, 'seek: never out of sight scores 0')
score = seek_run(lambda ep: ep.ticks < 60 or ep.ticks >= 100, seen_at_wall, 3, (0.5, 101, 3.5))
check(abs(score - .1) < 1e-9 and abs(g['LAST_PREY']['seek'] - .9) < 1e-9, f'seek: found after 40 ticks, near: 0.1 ({score})')
score = seek_run(lambda ep: ep.ticks < 60, seen_at_wall, 30, (0.5, 101, 30.5))
check(abs(score - g['SEEK_FAR_SHARE']) < 1e-9 and abs(g['LAST_PREY']['seek'] - .2) < 1e-9, f'seek: never found, ended far: 80 percent ({score})')

# --- input mode: steering signs (minecraft yaw 0 = +z, facing south, right hand = -x), recorder rows, human agent sampling
class Steer:
    """Real-body observation at the origin facing yaw; records the move sent with each tick."""

    def __init__(self, yaw=0.0):
        self.moves, self.yaw = [], yaw

    def run(self, *cmds, attack=False, move=None):
        self.moves.append(move)
        return types.SimpleNamespace(chat_messages=[types.SimpleNamespace(message='goapprobe=none')], health=20.0,
                                     x=0.5, y=101.0, z=0.5, yaw=self.yaw, pitch=0.0)


ep = g['Episode'](Steer(0.0), random.Random(0))
ep.look = (-5.5, 102.6, 0.5)  # west of the body: a turn right, yaw grows toward 90
ep.step()
check(ep.world.moves[-1]['camera_yaw'] == 40.0, f'steer: west look turns right at TURN_MAX: {ep.world.moves[-1]}')
ep = g['Episode'](Steer(0.0), random.Random(0))
ep.look, ep.target, ep.keep = (0.5, 102.6, 10.5), (0.5, 101, 10.5), False
ep.step()
m = ep.world.moves[-1]
check(m['forward'] and not m['back'] and not m['right'] and not m['left'] and m['camera_yaw'] == 0.0, f'steer: target ahead walks forward: {m}')
ep = g['Episode'](Steer(0.0), random.Random(0))
ep.look, ep.target, ep.keep = (0.5, 102.6, 10.5), (-8.5, 101, 0.5), False
ep.step()
m = ep.world.moves[-1]
check(m['right'] and not m['left'] and not m['forward'], f'steer: target to the west (right of a south-facing view) strafes right: {m}')
check(ep.target is None, 'steer: a move_to target is used for one step only')

import tempfile as _tf
tmp2 = pathlib.Path(_tf.mkdtemp())
g['OUT'] = tmp2
ep = g['Episode'](Steer(0.0), random.Random(0))
ep.trace = []
for _ in range(25):
    ep.step()
g['episode_done'](ep, 'flee', 7)
rec = list((tmp2 / 'recordings').glob('session-*-7-flee.jsonl'))
rows = [json.loads(line) for line in rec[0].read_text().splitlines()] if rec else []
check(len(rows) == 3 and rows[0]['schema'] == 3 and rows[0]['sample_ticks'] == 10 and rows[0]['synthetic'] is True
      and [r['t'] for r in rows[1:]] == [10, 20] and {'x', 'y', 'z', 'yaw', 'pitch', 'pose', 'hp', 'vx'} <= set(rows[1]),
      f'recorder: header plus a sample every 10 ticks from the observation: {rows[:2]}')
cov = json.loads((tmp2 / 'coverage.jsonl').read_text().splitlines()[-1])
check(cov['scenario'] == 'flee' and cov['ticks'] == 25 and cov['move'] == 'input' and cov['goals'] == {'none': 25}, f'coverage line: {cov}')

hm = {'step_ticks': 10, 'start': {'idle': 1.0}, 'next': {'idle': {'walk': 1.0}, 'walk': {'idle': 1.0}},
      'durations': {'idle': [2], 'walk': [2]}, 'steps': {'idle': [[30, 0, 0, 0, 0]], 'walk': [[0, 0, 1, 0, 0]]}}
h = g['Human'](hm, random.Random(0))
ticks = [h.tick(alarmed=False) for _ in range(40)]
check(all(not t['move'] and t['dyaw'] == 3.0 for t in ticks[:20]) and all(t['move'] for t in ticks[20:]),
      'human: idle pauses 20 ticks with recorded turn, then walks 20 ticks')
h = g['Human'](hm, random.Random(0))
check(all(h.tick(alarmed=True)['move'] for _ in range(40)), 'human: no idle pause while alarmed')

def walker(rec):
    """Input episode walking south toward a target it looks at, driven by one recorded walk step."""
    ep = g['Episode'](Steer(0.0), random.Random(0))
    ep.human = g['Human']({'step_ticks': 10, 'start': {'walk': 1.0}, 'next': {'walk': {'walk': 1.0}},
                           'durations': {'walk': [99]}, 'steps': {'walk': [rec]}}, random.Random(0))
    ep.look, ep.target, ep.keep = (0.5, 102.6, 10.5), (0.5, 101, 10.5), True
    return ep


ep = walker([30, 0, 1, 0, 0])
for _ in range(10):
    ep.step()
turned = sum(m['camera_yaw'] for m in ep.world.moves)
check(25 < turned < 30, f'human: a recorded turn survives steering while walking ({turned:.1f} of 30)')
ep = walker([0, 0, -1, 0, 0])
for _ in range(10):
    ep.step()
m = ep.world.moves[-1]
check(abs(abs(ep.aim[0]) - 180) < 1 and m['back'] and not m['forward'], f'human: recorded back key walks the target backwards: {ep.aim} {m}')

print('failed:', len(failed))
sys.exit(1 if failed else 0)
