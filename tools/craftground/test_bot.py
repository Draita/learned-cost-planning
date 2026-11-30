"""Offline checks for bot.py: see parsing, walk map rules through train.search, pass rules. No Minecraft, no Docker.
Run: python test_bot.py   (prints ok/FAIL lines, then 'failed: N')"""
import os, sys, types, pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault('BOT_OUT', str(HERE / '__test_out__'))
for name in ('craftground', 'craftground.environment', 'craftground.environment.action_space',
             'craftground.initial_environment_config'):
    sys.modules[name] = types.ModuleType(name)
sys.modules['craftground.environment.action_space'].ActionSpaceVersion = None
sys.modules['craftground.environment.action_space'].no_op_v2 = None
sys.modules['craftground.initial_environment_config'].InitialEnvironmentConfig = None
sys.modules['craftground.initial_environment_config'].WorldType = None

import bot  # noqa: E402

failed = []


def check(cond, what):
    print(('ok   ' if cond else 'FAIL ') + what)
    if not cond:
        failed.append(what)


def see_reply(heights=None, blocks=(), x0=100, z0=-50, cut=False):
    hs = heights if heights is not None else ['64'] * 1089
    if cut:
        hs = hs[:500]
    b = '|'.join(f'{x},{y},{z},{k}' for x, y, z, k in blocks)
    return f'goapsee={x0},{z0};{",".join(hs)};{b}'


def flat_map(height=64, overrides=None, logs=()):
    m = bot.Map()
    for i in range(1089):
        m.h[(100 + i % 33, -50 + i // 33)] = (height, '')
    for c, v in (overrides or {}).items():
        m.h[c] = v
    m.logs = set(logs)
    return m


class Ctx:
    """Minimal stand-in for the train module's search with the Map rule installed."""

    def __init__(self, m):
        self.m = m
        self.t = bot.load_train()
        self.t.neighbours = lambda c: m.neighbours(c)

    def search(self, start, goal=lambda c: False):
        return self.t.search(start, bot.ANY, goal=goal)


# --- see parsing -----------------------------------------------------------------------------
x0, z0, hs, logs = bot.parse_see(see_reply(blocks=[(5, 70, 7, 'L'), (6, 70, 7, 'O'), (8, 71, 9, 'L')]))
check((x0, z0) == (100, -50), 'see origin parsed')
check(len(hs) == 1089 and hs[0] == (64, ''), 'see 1089 heights parsed')
check(logs == [(5, 70, 7), (8, 71, 9)], 'see logs only (ores dropped)')
hw = bot.parse_see(see_reply(heights=['63w'] + ['-3l'] + ['64'] * 1087))[2]
check(hw[0] == (63, 'w') and hw[1] == (-3, 'l'), 'see water and lava suffix parsed, negative y ok')
check(bot.parse_see(see_reply(blocks=[]))[3] == [], 'see with no blocks: empty B')
try:
    bot.parse_see(see_reply(cut=True))
    check(False, 'cut see reply rejected')
except ValueError:
    check(True, 'cut see reply rejected (ValueError)')
full = see_reply(blocks=[(5, 70, 7, 'L'), (8, 71, 9, 'L')])
pieces = [full[i:i + 64] for i in range(0, len(full), 64)]
arrival = [' ' + p for p in reversed(pieces[1:])] + [pieces[0]]  # body reversed with leading spaces, header last
check(bot.join_see(arrival) == full, 'chunked see reply rejoined (header last, body reversed)')
check(bot.join_see(['older chat'] + arrival) == full, 'chunked see reply rejoined after older chat')
check(bot.join_see(arrival[:-3] + [arrival[-1]]) is None, 'chunked see reply with lost chunks rejected')
check(bot.parse_plan('goapnpc=look,approach,chop') == ['look', 'approach', 'chop'], 'planner reply parsed')
check(bot.parse_plan('goapnpc=') == [], 'empty plan parsed')
try:
    bot.parse_plan('goapnpc=error')
    check(False, 'planner error reply raises')
except RuntimeError:
    check(True, 'planner error reply raises')

# --- walk map and search ----------------------------------------------------------------------
c = Ctx(flat_map())
prev, found = c.search((100, -40), goal=lambda q: q == (100, -30))
check(found == (100, -30), 'flat ground: search reaches goal')
check(len(c.m.neighbours((100, -40))) == 3, 'flat ground: 3 steps from the map edge cell')

up2 = flat_map(overrides={(101, -40): (66, '')})
check((101, -40) not in up2.neighbours((100, -40)), 'step up 2 blocked (jump is 1)')
up1 = flat_map(overrides={(101, -40): (65, '')})
check((101, -40) in up1.neighbours((100, -40)), 'step up 1 allowed')
down3 = flat_map(overrides={(101, -40): (61, '')})
check((101, -40) in down3.neighbours((100, -40)), 'step down 3 allowed')
down4 = flat_map(overrides={(101, -40): (60, '')})
check((101, -40) not in down4.neighbours((100, -40)), 'step down 4 blocked')

water = flat_map(overrides={(101, -40): (64, 'w')})
check((101, -40) not in water.neighbours((100, -40)), 'water cell not walkable')
lava = flat_map(overrides={(101, -40): (64, 'l')})
check((101, -40) not in lava.neighbours((100, -40)), 'lava cell not walkable')

# trunk: column whose top log sits at feet-1 is blocked; the wall of trunks forces a detour
trunk = flat_map(logs=[(101, 63, -40)])
check((101, -40) not in trunk.neighbours((100, -40)), 'trunk column (log at feet-1) blocked')
wall = flat_map(logs=[(101, 63, z) for z in range(-50, -17)])  # full height across the map
c2 = Ctx(wall)
prev, found = c2.search((100, -40), goal=lambda q: q == (102, -40))
check(found is None, 'wall of trunks: no path through (search ends with None)')
gap = flat_map(logs=[(101, 63, z) for z in range(-50, -17) if z != -36])
c3 = Ctx(gap)
prev, found = c3.search((100, -40), goal=lambda q: q == (102, -40))
check(found == (102, -40), 'gap in wall: search finds the way through the gap')
pth = c3.t.path_to(prev, found)
check((101, -36) in pth, 'gap path goes through (101,-36)')

# --- logs leave memory only when they are in view and not listed --------------------------------
m = bot.Map()
for i in range(1089):
    m.h[(100 + i % 33, -50 + i // 33)] = (64, '')
eye = (100.5, 65.62, -33.5)
near = (100, 64, -36)
m.logs = {near}
m.merge(100, -50, [(64, '')] * 1089, [], eye, 0.0, 0.0)  # looks toward -z? yaw 0 = +z; near is toward -z, so yaw 180
m.logs = {near}
m.merge(100, -50, [(64, '')] * 1089, [], eye, 180.0, 0.0)
check(near not in m.logs, 'remembered log in view and not listed is forgotten')
m.logs = {near}
m.merge(100, -50, [(64, '')] * 1089, [], eye, 0.0, 0.0)
check(near in m.logs, 'remembered log out of view is kept')

# --- scores and ranking --------------------------------------------------------------------------
sc = dict(wood=7, wander=12, goto=3)
check(bot.score_of('wood', sc) == 7 and bot.score_of('goto', sc) == 3 and bot.score_of('mixed', sc) == 19, 'score per goal')
rows = [dict(goal='wood', score=10, game_s=600, caught=2), dict(goal='wood', score=8, game_s=300, caught=0),
        dict(goal='wood', score=10, game_s=600, caught=0), dict(goal='goto', passed=True)]
ranked = bot.rank(rows)
check([(r['per10'], r['caught']) for r in ranked['wood']] == [(16.0, 0), (10.0, 0), (10.0, 2)], 'rank: rate, then fewer catches')
check('goto' not in ranked, 'rank: old pass/fail rows are skipped')

# --- standing under a log --------------------------------------------------------------------------
under = flat_map(overrides={(100, -40): (68, '')})  # a branch above the player's square, feet at 64
check(under.neighbours((100, -40)) == [], 'under a log without the fix: no way out')
under.stand((100, -40), 64.0)
check(len(under.neighbours((100, -40))) == 3, 'under a log: feet height gives the steps back')
under.merge(100, -50, [(68, '')] * 1089, [], eye, 0.0, 0.0)
check(under.h[(100, -40)] == (64, ''), 'under a log: a new look does not undo it')
under.stand((101, -40), 80.0)
check(under.h[(101, -40)] == (68, ''), 'feet above the ground (jumping) never raise it')

# --- ravine edges ----------------------------------------------------------------------------
pit = flat_map(overrides={(101, -39): (53, '')})  # an 11 deep hole, feet at 64
check(pit.drop_between((100.5, -39.5), (102.5, -37.5), 64.0), 'corner cut over a hole is seen')
check(not pit.drop_between((100.5, -39.5), (100.5, -37.5), 64.0), 'line beside the hole is safe')
check(not flat_map(overrides={(101, -39): (61, '')}).drop_between((100.5, -39.5), (102.5, -37.5), 64.0), '3 down is fine')

# --- leaves over a step ----------------------------------------------------------------------
class Leafy:  # records what clear_step aims at and presses; the walk fails once, then works
    follow_clearing, clear_step, eye = bot.Bot.follow_clearing, bot.Bot.clear_step, bot.Bot.eye

    def __init__(self, first):
        self.obs = type('O', (), dict(x=100.5, y=64.0, z=-39.5, yaw=0.0))()
        self.map = flat_map(overrides={(101, -40): (65, '')})
        self.t = type('T', (), dict(search=lambda s, c, a, goal: ({}, (101, -40)),
                                    path_to=lambda s, p, f: [(100, -40), f]))()
        self.results, self.aims, self.keys = [first, 'ok'], [], []

    def follow(self, goal_fn, limit):
        return self.results.pop(0)

    def aim(self, yaw, pitch):
        self.aims.append(round(pitch))

    def tick(self, **kw):
        self.keys.append(kw)


for first in ('stuck', 'timeout'):
    lf = Leafy(first)
    check(lf.follow_clearing(None, 10) == 'ok', f'{first}: clears and retries')
    check(lf.aims[0] == -90 and lf.aims[1] < 0 < lf.aims[2], f'{first}: aims overhead, then over the step: {lf.aims}')
    check(all(k == dict(attack=True) for k in lf.keys), f'{first}: stands still while hitting')
lf = Leafy('none')
check(lf.follow_clearing(None, 10) == 'none' and not lf.keys, 'no path: nothing to clear')

# --- stuck detection ------------------------------------------------------------------------------
s = bot.Bot.__new__(bot.Bot)
s.obs, s.ticks, s.points_done, s.anchor, s.logs = types.SimpleNamespace(x=0.0, z=0.0), 0, 0, None, 0
s.inv_logs = lambda: s.logs
s.stalled()
s.ticks = bot.STALL_TICKS + 1
check(s.stalled(), 'stalled: same spot, nothing gained')
s.logs = 1
check(not s.stalled(), 'stalled: a new log is progress')
s.ticks += bot.STALL_TICKS + 1
s.obs.x = bot.STALL_BLOCKS + 1
check(not s.stalled(), 'stalled: walking away is progress')

# --- other pure helpers --------------------------------------------------------------------------
check(bot.Bot.seg_dist((0.5, 0.0), (0, 0), (1, 0)) < 0.51, 'segment distance: point beside segment')
check(bot.is_log('block.minecraft.oak_log') and not bot.is_log('block.minecraft.oak_planks'), 'is_log: logs yes, planks no')
check(bot.load_costs(None) == bot.DEFAULT_COSTS, 'costs default dict')

# --- HTN: commit to a tree, retry in place, then switch tree -------------------------------------
h = bot.Bot.__new__(bot.Bot)
h.map, h.bad, h.drop, h.focus, h.tree_fails, h.trees_dropped = bot.Map(), set(), None, None, 0, 0
h.obs, h.log = types.SimpleNamespace(x=0.5, y=64.0, z=0.5), lambda s: None
h.map.logs = {(2, 65, 0), (2, 66, 0), (12, 65, 0)}
check(h.htn_subtask() == 'break' and h.focus == (2, 0), 'htn: nearest tree chosen, in reach -> break')
h.htn_after('break', 'chop', False, None)
check(h.focus == (2, 0), 'htn: one failure keeps the tree')
h.htn_after('break', 'chop', False, None)
check(h.focus is None and h.htn_subtask() == 'navigate' and h.focus == (12, 0), 'htn: second failure moves to the next tree')
h.drop = (12, 65, 0)
check(h.htn_subtask() == 'collect', 'htn: a pending drop comes first')

print(f'failed: {len(failed)}')
sys.exit(1 if failed else 0)
