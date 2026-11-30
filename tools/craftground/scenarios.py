"""Echoes behaviour scenarios in real Minecraft (CraftGround). One World per process, variants run in sequence.

Env: SCENARIO (productive|combat|population|territory|learning|empty|all, default all), VARIANT (only that variant),
TICKS (per variant, default 1200 = 60 s game time), SAMPLE (ticks between `echo stats`, default 200), RESULTS (/results).
Every variant appends one JSON row to $RESULTS/<scenario>.jsonl, built from `echostats=` replies.
`python scenarios.py --dry-run` prints the plan and self-checks the parser without Minecraft.
"""
import json
import math
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path

from bot import aim_angles, clamp, wrap

ROOT = '/opt/craftground'
RESULTS = Path(os.environ.get('RESULTS', '/results'))
CONFIG = Path(ROOT, 'run/config/echo_entity.json')
SEED = '731'  # fixed world seed; movement rng is seeded per scenario+variant
TICKS = int(os.environ.get('TICKS', '1200'))
SAMPLE = int(os.environ.get('SAMPLE', '200'))
# Zombie distraction is off by default so combat calibration matches the Arena (Echoes only, no other mobs). COMBAT_ZOMBIES=1 turns it on.
COMBAT_ZOMBIES = os.environ.get('COMBAT_ZOMBIES') == '1'
STATS = re.compile(r'echostats=live:(\d+),hunting:(\d+),deaths:(\d+),detections:(\d+),dealt:([\d.]+),taken:([\d.]+),vetoes:(\d+),'
                   r'msgs:(\d+)/(\d+)/(\d+)/(\d+),learning:([^,]*),outcomes:(\d+)/(\d+)/(\d+),mspt:([\d.]+)(?:,(.*))?')
KEYS = ('live', 'hunting', 'deaths', 'detections', 'dealt', 'taken', 'vetoes', 'msgs', 'learning', 'outcomes', 'mspt')


def parse(line):
    """echostats reply -> dict, None when it is not one. Anything after mspt (ecology:...) is kept raw."""
    m = STATS.search(line)
    if not m:
        return None
    g = m.groups()
    return dict(live=int(g[0]), hunting=int(g[1]), deaths=int(g[2]), detections=int(g[3]), dealt=float(g[4]), taken=float(g[5]),
                vetoes=int(g[6]), msgs=dict(zip('sdcx', map(int, g[7:11]))), learning=g[11],
                outcomes=dict(zip('hdb', map(int, g[12:15]))), mspt=float(g[15]), extra=g[16] or '')


# Player behaviours: f(world, rng, tick) steps the world one tick. 'none' = player idle (only stats are sampled).
def productive(w, rng, t):
    if t % 40 == 0:  # gather then build: the commands stand in for mining and placing
        w.run('give @s minecraft:oak_log 1', 'execute at @s run setblock ^ ^ ^2 minecraft:oak_planks')
        return
    w.run(move=dict(forward=t % 120 < 90, sprint=False, camera_yaw=rng.uniform(-6, 6) if t % 30 == 0 else 0))


def combat(w, rng, t):
    """Fights what it perceives: faces the nearest visible Echo (obs.visible_entities), closes in, swings the sword when in reach."""
    if COMBAT_ZOMBIES and t % 150 == 0:
        w.run('execute at @s run summon minecraft:zombie ^ ^ ^5')
        return
    o, near = w.obs, None
    for e in (getattr(o, 'visible_entities', None) or []):
        if 'last_native' in e.translation_key:
            d = math.dist((o.x, o.y, o.z), (e.x, e.y, e.z))
            if near is None or d < near[0]:
                near = (d, e)
    if near is None:  # nothing in view: sweep to look for one
        w.run(move=dict(camera_yaw=15 if t % 90 < 60 else -15, forward=t % 60 < 30))
        return
    d, e = near
    yaw, pitch = aim_angles((o.x, o.y + 1.62, o.z), (e.x, e.y + .9, e.z))
    w.run(attack=d <= 3.0 and t % 12 == 0, move=dict(forward=d > 2.2, sprint=d > 6, camera_yaw=clamp(wrap(yaw - o.yaw) * .6, 40), camera_pitch=clamp((pitch - o.pitch) * .6, 40)))


def idle(w, rng, t):
    w.run()


def prep_combat(w):
    w.run('clear @s', 'item replace entity @s weapon.mainhand with minecraft:iron_sword', 'item replace entity @s armor.chest with minecraft:iron_chestplate',
          'item replace entity @s armor.head with minecraft:iron_helmet', 'gamerule doMobSpawning false')


def prep_empty(w):  # player leaves; Echoes stay in forceloaded chunks around the origin
    w.run('gamemode spectator', 'tp @s 3000 120 3000')


def sites(k):
    return [(i * 160, 0) for i in range(k)]  # territories 160 blocks apart; spawn happens in front of the player


def spawn_sites(w, k, per):
    for x, z in sites(k):
        w.run(f'forceload add {x - 32} {z - 32} {x + 31} {z + 31}', f'tp @s {x} -59 {z}')
        w.settle(10)
        w.ask(f'echo spawn {per}', 'echospawn=')
    w.run('tp @s 0 -59 0')


# scenario -> list of variants: (name, behaviour, prep(world), config overrides, post-prep commands)
def plan():
    p = {}
    p['productive'] = [('base', productive, None, {}, ['echo spawn 4'])]
    p['combat'] = [('base', combat, prep_combat, {}, ['echo spawn 4'])]
    p['population'] = [(f'n{n}', productive, None, dict(averageColonySize=n, maxColonySize=max(n, 12)), [f'echo spawn {n}']) for n in (1, 4, 12)]
    p['territory'] = [(f'k{k}', productive, None, {}, [('sites', k, 2)]) for k in (2, 3, 4)]
    p['learning'] = [(m, productive, None, {}, [f'echo mode {m}', 'echo spawn 4']) for m in ('learn', 'off')]
    p['empty'] = [('base', idle, None, {}, ['echo spawn 4', ('empty',)])]
    return p


class World:
    def __init__(self):
        import craftground
        from craftground.environment.action_space import ActionSpaceVersion, no_op_v2
        from craftground.initial_environment_config import InitialEnvironmentConfig, WorldType
        self.no_op = no_op_v2
        config = InitialEnvironmentConfig(image_width=64, image_height=64, seed=SEED, world_type=WorldType.SUPERFLAT,
                                          generate_structures=False, initial_extra_commands=['gamerule doMobSpawning false'])
        self.env = craftground.make(config, env_path=ROOT, mc_version='1.21', port=8123, action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN)
        self.env.reset()
        self.run('gamemode survival', 'difficulty normal', 'time set noon', 'gamerule doDaylightCycle false', 'gamerule doWeatherCycle false',
                 'gamerule sendCommandFeedback true', 'gamerule doImmediateRespawn true', 'gamerule keepInventory true', 'forceload add -32 -32 31 31', 'tp @s 0 -59 0')

    def run(self, *commands, attack=False, move=None):
        self.env.add_commands(list(commands))
        a = self.no_op()
        if move:
            a.update(move)
        if attack:
            a['attack'] = 1
        obs = self.env.step(a)[0]['full']
        self.obs = obs
        self.replies = [m.message for m in obs.chat_messages]
        if obs.health <= 0:
            self.settle(20)
        return obs

    def settle(self, n):
        for _ in range(n):
            self.run()

    def ask(self, command, marker, ticks=200):
        """Send command, step until a reply contains marker (replies lag a few ticks); returns all replies seen."""
        self.run(command)
        seen = list(self.replies)
        while ticks and not any(marker in m for m in seen):
            self.run()
            seen += self.replies
            ticks -= 1
        return seen

    def stats(self):
        seen = self.ask('echo stats', 'echostats=')
        for line in seen:
            if (s := parse(line)):
                return s
        # The chat observation wraps long lines into ~40-char rows, newest row first, continuations led by a space: rejoin them.
        for i in range(len(seen) - 1, -1, -1):
            if 'echostats=' in seen[i]:
                text, j = seen[i], i - 1
                while j >= 0 and seen[j].startswith(' '):
                    text += seen[j][1:]
                    j -= 1
                if (s := parse(text)):
                    return s
        print('STATS-MISS', repr(seen[-6:])[:600], flush=True)
        return None


def configure(w, overrides):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(overrides))  # EchoConfig fills the rest with defaults
    w.ask('echo reload', 'echoreload=')


def run_variant(w, scenario, name, behave, prep, overrides, cmds):
    rng = random.Random(f'{scenario}-{name}')
    w.run('gamemode survival', 'tp @s 0 -59 0')
    w.run('echo stop')
    w.settle(5)
    w.ask('echo reset learning', 'learning')
    configure(w, overrides)
    if prep:
        prep(w)
    trace_id = None
    for c in cmds:
        if isinstance(c, tuple) and c[0] == 'sites':
            spawn_sites(w, c[1], c[2])
        elif isinstance(c, tuple):
            prep_empty(w)
        else:
            for line in w.ask(c, 'learning' if c.startswith('echo mode') else 'echospawn='):
                if (m := re.search(r'ids=([0-9a-f]{8})', line)):
                    trace_id = m.group(1)
    started, series = time.time(), []
    for t in range(1, TICKS + 1):
        behave(w, rng, t)
        if t % SAMPLE == 0 and (s := w.stats()):
            series.append(s)
            if os.environ.get('TRACE') and trace_id:  # TRACE=1: log what the first Echo is doing and why at each sample
                w.ask(f'echo trace {trace_id}', 'echotrace=')  # the mod also writes the full trace to latest.log
    last = (series or [None])[-1]
    row = dict(scenario=scenario, variant=name, seed=SEED, ticks=TICKS, samples=len(series), seconds=round(time.time() - started),
               overrides=overrides, final=last, mspt_max=max((s['mspt'] for s in series), default=None),
               live_series=[s['live'] for s in series], hunting_max=max((s['hunting'] for s in series), default=0),
               records=int(m.group(1)) if last and (m := re.search(r'ecology:(\d+)/', last['extra'])) else None, ok=last is not None)  # records = all Echoes incl. virtual; live = materialised near the player only
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f'{scenario}.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    print('ROW ' + json.dumps(row), flush=True)
    return row['ok']


def selected():
    sc, var = os.environ.get('SCENARIO', 'all'), os.environ.get('VARIANT')
    for s, vs in plan().items():
        if sc in ('all', s):
            for v in vs:
                if var in (None, '', v[0]):
                    yield (s,) + v


def main():
    if '--dry-run' in sys.argv:
        line = 'echostats=live:3,hunting:1,deaths:0,detections:2,dealt:4.5,taken:1.0,vetoes:0,msgs:1/2/3/4,learning:learn,outcomes:5/6/7,mspt:2.5,ecology:12/40'
        assert parse(line)['msgs'] == dict(s=1, d=2, c=3, x=4) and parse(line)['extra'] == 'ecology:12/40', parse(line)
        assert parse('echostats=live:0,hunting:0,deaths:0,detections:0,dealt:0.0,taken:0.0,vetoes:0,msgs:0/0/0/0,learning:off,outcomes:0/0/0,mspt:1.0')
        for s, name, *_ in selected():
            print(f'{s}/{name} ticks={TICKS} sample={SAMPLE}')
        return 0
    w, ok = World(), True
    for s, name, behave, prep, ov, cmds in selected():
        ok &= run_variant(w, s, name, behave, prep, ov, cmds)
    return 0 if ok else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
