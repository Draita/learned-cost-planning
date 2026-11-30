"""Offline check of the memory helpers in train.py. No Minecraft, no Docker: craftground is stubbed and main() is skipped.
Run: python test_memory.py"""
import json, os, pathlib, sys, tempfile, types

HERE = pathlib.Path(__file__).parent
os.environ['PREY'] = '1'
src = (HERE / 'train.py').read_text()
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


class Ep:
    """Only the fields the sightings and the bot read."""

    def __init__(self):
        self.pos, self.look, self.creature, self.hits, self.ticks, self.los, self.hidden = (0.5, 101, 0.5), (0.5, 102.6, 10.5), None, 0, 0, None, True
        self.registered = True  # noticed: these tests are about the sightings, not the registration delay


lay = dict(kind='dense_forest', start=(0.5, -6.5))

# empty memory: the bot behaves as before
check(g['pmem_look'](lay, Ep()) is None, 'empty memory gives no look target')
check(g['pmem_weight'](lay, (4.0, 6.0)) == 0.0, 'empty memory gives no ambush weight')
check(g['pmem_due'](lay, 50) is False, 'empty memory is never due')
for args in ((True, 0.1, True), (False, 0.1, False), (True, None, False), (False, None, True)):
    check(g['prey_plan'](*args) == g['prey_plan'](*args, due=False), f'prey_plan{args} unchanged without due')

# sightings: seen (cell 3,12 from the start), lost at tick 5, seen again at tick 9 (delay 4), hit from behind at tick 10
s = g['Sightings']('dense_forest', lay['start'])
ep = Ep()
ep.los, ep.creature = True, (3.5, 101, 5.5)
s.observe(ep)
ep.ticks, ep.los = 5, False
s.observe(ep)
check(s.lost == 5, 'sight lost at tick 5')
ep.ticks, ep.los = 9, True
s.observe(ep)
d = g['PMEM']['dense_forest']
check(d['delays'] == [4], f'delay between losing and regaining sight is 4 ticks: {d["delays"]}')
check(d['cells'].get('3,12') == 2.0, f'two sightings add weight 2 to cell 3,12 relative to start: {d["cells"]}')
ep.ticks, ep.creature, ep.hits, ep.los = 10, (0.5, 101, -10.5), 1, False
s.observe(ep)
check(d['sides'].get('back') == 1.0, f'hit from behind counts as back: {d["sides"]}')
check(d['cells'].get('0,3') == 1.0, f'hit spot is 4 blocks toward the attack: {d["cells"]}')

# side_of and weights
check(g['side_of']((0.5, 101, 0.5), (0.5, 102.6, 10.5), (3.5, 101, 0.5)) == 'right', 'point at 90 degrees is right')
check(g['side_of']((0.5, 101, 0.5), (0.5, 102.6, 10.5), (0.5, 101, 10.5)) == 'front', 'point ahead is front')
check(g['side_of']((0.5, 101, 0.5), (0.5, 102.6, 10.5), (0.5, 101, -10.5)) == 'back', 'point behind is back')
check(abs(g['pmem_weight'](lay, (4.0, 6.0)) - 2.0) < 1e-9, 'ambush weight is found at the remembered cell')
check(g['pmem_weight'](lay, (40.0, 60.0)) == 0.0, 'no weight far from remembered cells')

# due: needs three delays; window 0.8 to 1.5 times the median
d['delays'] = [4, 4, 4]
check(g['pmem_due'](lay, 4) is True, 'due at the median delay')
check(g['pmem_due'](lay, 1) is False, 'not due shortly after losing sight')
check(g['pmem_due'](lay, 7) is False, 'not due long after the usual delay')
look = g['pmem_look'](lay, Ep())
check(look is not None and abs(look[0] - 0.5) < 1e-6 and abs(look[1] + 5.5) < 1e-6, f'look goes to the back side: {look}')

# fade
before = d['cells']['3,12']
g['pmem_fade']('dense_forest')
check(abs(d['cells']['3,12'] - before * .9) < 1e-3, 'fade multiplies the weights by 0.9')

# save and reload round trip, broken file starts empty, other workers save under memory/worker-<n>
tmp = pathlib.Path(tempfile.mkdtemp())
g['OUT'], g['MEM_DIR'], g['WORKER'] = tmp, tmp / 'memory', '0'
g['prey_memory_save']()
expected = json.loads(json.dumps(g['PMEM']))
g['PMEM'].clear()
g['prey_memory_reload']()
check(g['PMEM'] == expected, 'prey memory round trips through prey-memory.json')
(tmp / 'prey-memory.json').write_text('[1, 2')
g['prey_memory_reload']()
check(g['PMEM'] == {}, 'broken prey-memory.json starts empty')
g['WORKER'] = '3'
check(g['prey_memory_path']() == tmp / 'memory' / 'worker-3' / 'prey-memory.json', 'other workers save under memory/worker-<n>')

# row set carries the memory marker
g['PREY'], g['MEMORY_ON'], g['BOT_MOVE'] = False, False, 'tp'  # tp script keeps the old labels
check(g['row_set']() is None, 'row set without memory and without prey is None, as before')
g['MEMORY_ON'] = True
check(g['row_set']().endswith(':mem-v1'), f'row set carries the memory marker: {g["row_set"]()}')
g['BOT_MOVE'], g['MEMORY_ON'] = 'input', False
check(g['row_set']() == 'default:input-script', 'input rows never mix with old teleport rows')

print('failed:', len(failed))
sys.exit(1 if failed else 0)
