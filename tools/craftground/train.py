"""Hunting scenarios in real Minecraft plus a shared-file evolutionary search over lastnative.goap.Tune.

Every worker appends to /out/results-<worker>.jsonl and breeds from the best rows of all workers.
"""
import contextlib
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import statistics
import time
import traceback
from collections import Counter
from pathlib import Path

import craftground
from craftground.environment.action_space import ActionSpaceVersion, no_op_v2
from craftground.initial_environment_config import InitialEnvironmentConfig, WorldType

ROOT = '/opt/craftground'
OUT = Path('/out')
WORKER = os.environ.get('WORKER', '0')
HOURS = float(os.environ.get('HOURS', '4'))
MODE = os.environ.get('MODE', 'train')  # train | warmup | compare
RUNS = int(os.environ.get('RUNS', '20'))  # compare: repetitions per arm
KNOBS_SOURCE = os.environ.get('KNOBS_SOURCE', 'default')  # compare: default (Tune defaults) | best (best row in results-*.jsonl)
SAVES = Path(ROOT, 'run/saves')  # craftground creates its world here; Minecraft picks the folder name
STATE = Path('/state')  # optional read-only copy of a playerpredictor folder (dimensions/, players/), seeds every run
Y = 101
# Hunt decision log (train mode only): /out/records/hunt-<worker>.jsonl, one row per decision, labelled by what followed.
RECORD = MODE == 'train' and os.environ.get('TUNE_PREY', '0') != '1' and os.environ.get('RECORD', '1') == '1'
# Tune explore: share of decisions that take an alternative valid action (0 = off, the default).
EXPLORE = float(os.environ.get('EXPLORE', '0'))
# Tune modelWeight: scales the CatBoost hunt model's effect on action odds; reads config echo-hunt-model.json (0 = off).
MODEL_WEIGHT = float(os.environ.get('MODEL_WEIGHT', '0'))
TUNE = os.environ.get('TUNE_PREY', '0') == '1'  # -TunePrey: tunes the prey bot with the hunter fixed (implies PREY)
LONG = os.environ.get('LONG', '0') == '1'  # opt-in: adds the 10-minute long_session (implies PREY, slow)
PREY = os.environ.get('PREY', '0') == '1' or TUNE or LONG  # opt-in: adds the prey scenarios wood and iron, own predictor-state-prey folder
EPISODE_TAG = f'{WORKER}-{time.time_ns()}'  # unique per process, so episodes from restarts never share an id
EPISODES = itertools.count()
MEMORY = os.environ.get('ECHO_MEMORY', '1') == '1'  # hunter memory via the goap memory command; off when the jar lacks it
MEM_VERSION = 1  # bump when what the hunter memory holds changes; memory rows carry it in their set
MEM_DIR = OUT / 'memory'  # worker 0 owns memory/echo-memory.json, other workers memory/worker-<n>/
MEMORY_ON = False  # set in main() once the running mod answers the memory command
BOT_MOVE = os.environ.get('BOT_MOVE', 'input')  # input: camera and movement inputs steer the body; tp: scripted tp every tick (old baseline)
AGENT = os.environ.get('AGENT', 'script')  # script: the scripted bot; human: recorded human model layers over its goals (input mode)
RECORD_TRACE = os.environ.get('RECORD_TRACE', '1') == '1'  # one recording per episode in OUT/recordings
HUMAN_PATHS = (Path('/sim2real/human_model.json'), Path(__file__).resolve().parents[1] / 'sim2real' / 'human_model.json')
TURN_MAX = 40.0  # input mode: most camera turn per tick, degrees
HUMAN_FADE = .977  # AGENT=human: share of the view offset kept each tick (halves in 1.5 s)
if BOT_MOVE not in ('input', 'tp') or AGENT not in ('script', 'human'):
    raise SystemExit(f'BOT_MOVE={BOT_MOVE!r} AGENT={AGENT!r}: use input|tp and script|human')


def load_human():
    path = next((p for p in HUMAN_PATHS if p.is_file()), None)
    if path is None:
        raise RuntimeError(f'AGENT=human: no human_model.json in {[str(p) for p in HUMAN_PATHS]}')
    return json.loads(path.read_text())


HUMAN = load_human() if AGENT == 'human' else None


def now_ms():
    return int(time.time() * 1000)


def obs_xyz(obs):
    v = (getattr(obs, 'x', None), getattr(obs, 'y', None), getattr(obs, 'z', None))
    return None if None in v else v


def wrap(a):
    return (a + 180) % 360 - 180

# name: (default, low, high). Defaults mirror Tune.java. explore and modelWeight are deliberately not searched:
# they switch data collection and the learned model on or off, so they are set once from the environment.
KNOBS = {
    'strikeRange': (11.259, 3, 14), 'hiddenStrike': (0.699, .3, 1), 'openStrike': (0.611, .05, 1),
    'quietRisk': (2.077, 0, 3), 'walkRisk': (0.489, 0, 6), 'replan': (126.081, 10, 150),
    'freezeTicks': (10.991, 5, 80), 'lurkTicks': (281.567, 40, 300), 'hideDist': (13.006, 4, 20),
    'chaseRange': (35.523, 6, 40), 'fleeSpeed': (0.207, .03, .25), 'chaseChance': (0.475, .3, 1),
    'ambushPriority': (249.537, 20, 250), 'ambushDist': (4.132, 2, 9), 'ambushTicks': (361.7, 200, 1500),
    'shadowPriority': (65.573, 20, 250), 'shadowDist': (6.456, 2, 9), 'shadowHeight': (3.512, 1.5, 4),
    'lostTicks': (288.368, 20, 300), 'moveOnDist': (11.047, 3, 14), 'farDist': (53.301, 15, 70),
}


def ask(world, command, marker, ticks=200):
    """Sends command and steps until a reply containing marker arrives: replies can lag a few ticks."""
    replies = [m.message for m in world.run(command).chat_messages]
    while ticks and not any(marker in m for m in replies):
        replies += [m.message for m in world.run().chat_messages]
        ticks -= 1
    return replies


def expect(world, command, reply):
    """Runs one goap command and checks that a machine reply contains reply; raises with the replies seen otherwise."""
    replies = ask(world, command, reply)
    if not any(reply in m for m in replies):
        raise RuntimeError(f'{command!r}: expected {reply}, got {replies}')
    return replies


def predictor_counts(folder):
    """(rules, steps, trials) summed over the dimension files of a predictor folder."""
    rules = steps = trials = 0
    for path in (folder / 'dimensions').rglob('*.json'):
        data = json.loads(path.read_text())
        rules += len(data['scores'])
        steps += data['step']
        trials += sum(s['score']['count'] for s in data['scores'])
    return rules, steps, trials


def seed_predictor():
    """Forget any old world; returns the (rules, steps, trials) held by the seed, zeros when there is none."""
    shutil.rmtree(SAVES, ignore_errors=True)
    return predictor_counts(STATE) if STATE.is_dir() else (0, 0, 0)


def world_dir():
    """The world folder craftground just created (the one with a level.dat)."""
    return next(p for p in SAVES.iterdir() if (p / 'level.dat').exists())


def predictor_dir():
    return world_dir() / 'playerpredictor'


class World:
    def __init__(self):
        self.seed = seed_predictor()
        self.solid = set()  # opaque blocks above the floor, see note_blocks
        config = InitialEnvironmentConfig(image_width=64, image_height=64, seed='731', world_type=WorldType.SUPERFLAT,
                                          generate_structures=False, surrounding_entity_distances=[64],
                                          initial_extra_commands=['gamerule doMobSpawning false'])
        self.env = craftground.make(config, env_path=ROOT, mc_version='1.21', port=8123,
                                    action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN)
        self.env.reset()
        self.run('gamemode survival', 'difficulty normal', 'time set noon', 'gamerule doDaylightCycle false',
                 'gamerule doWeatherCycle false', 'gamerule sendCommandFeedback true', 'gamerule doImmediateRespawn true',
'forceload add -32 -32 31 31')
        if self.seed[0]:
            self.load_seed()

    def run(self, *commands, attack=False, move=None):
        for c in commands:
            note_blocks(self.solid, c)
        self.env.add_commands(list(commands))
        action = no_op_v2()
        if move:  # input mode: bools forward/back/left/right/jump/sneak/sprint and camera_yaw/camera_pitch (degrees per tick)
            action.update(move)
        if attack:  # one left click: a real attack on whatever the crosshair is on (key name 'attack' assumed from MineRL)
            action['attack'] = 1
        return self.env.step(action)[0]['full']

    def respawn(self):
        """A dead player is respawned by the client; step until it is alive again, or fail the run loudly."""
        for _ in range(300):
            if self.run().health > 0:
                return
        raise RuntimeError('player stayed dead for 300 ticks: craftground did not respawn it')

    def predictor_rules(self):
        """Stored rule count from /playerpredictor stats; None until the mod has sampled the player."""
        for _ in range(300):
            for m in self.run('playerpredictor stats').chat_messages:
                if hit := re.match(r'(\d+) counters', m.message):
                    return int(hit[1])
            self.run()
        return None

    def load_seed(self):
        """The mod reads its file on the player's first sample, and the world only exists after reset. So reset the
        mod's state (this queues a delete of its file), copy the seed in, and check the rules it reports; retry if a
        sample won, or if the queued delete hit the file while it was being copied."""
        for _ in range(20):
            self.run('playerpredictor reset')
            for _ in range(5):  # let the queued delete happen before copying
                self.run()
            try:
                shutil.copytree(STATE, predictor_dir(), dirs_exist_ok=True)
            except shutil.Error as e:
                print(f'predictor state copy lost to the reset, retrying: {e}', flush=True)
                continue
            rules = self.predictor_rules()
            if rules is not None and rules >= self.seed[0]:
                print(f'predictor state loaded: mod reports {rules} rules, seed {self.seed}', flush=True)
                return
        raise RuntimeError(f'predictor state not loaded after 20 attempts: seed has {self.seed[0]} rules, mod reports {rules}')


class Dead(Exception):
    """Raised by Episode.step when the player's health reaches 0: the scenario ends (see run_scenario)."""


# Scored arms (D8): lethal finite player with its own senses; the probe only feeds scoring. Default in compare and control.
SCORED = os.environ.get('SCORED', '1' if os.environ.get('MODE') in ('compare', 'control') else '0') == '1'
GEAR = os.environ.get('GEAR', 'iron')  # fixed loadout tier of a scored run: none, iron, diamond
APPLES, EAT_TICKS, EAT_HP, FLEE_HP = 2, 34, 14.0, 8.0
SEE_THROUGH = ('air', 'glass', 'torch', 'wheat', 'farmland', 'open=true')
LAST_PAIR = {}  # scored: scenario -> [productivity (objectives done), survival (1 alive, 0 dead)]; never blended


def loadout_cmds(tier):
    """Armour is worn at once; the sword waits in hotbar slot 2 until the player draws it; golden apples in the off hand."""
    cmds = ['clear @s', f'item replace entity @s weapon.offhand with minecraft:golden_apple {APPLES}']
    if tier == 'none':
        return cmds
    if tier not in ('iron', 'diamond'):
        raise ValueError(f'GEAR={tier}: none, iron or diamond')
    pieces = (('head', 'helmet'), ('chest', 'chestplate'), ('legs', 'leggings'), ('feet', 'boots'))
    return cmds + [f'item replace entity @s armor.{slot} with minecraft:{tier}_{item}' for slot, item in pieces] + \
        [f'item replace entity @s hotbar.1 with minecraft:{tier}_sword']


def note_blocks(solid, command):
    """Keeps the opaque blocks above the floor from fill and setblock commands: what the player's line of sight runs into."""
    f = command.split()
    if not f or f[0] not in ('fill', 'setblock'):
        return
    n = 6 if f[0] == 'fill' else 3
    c = [int(v) for v in f[1:n + 1]]
    a, b, block = c[:3], c[-3:], f[n + 1]
    clear = any(w in block for w in SEE_THROUGH)
    for x in range(min(a[0], b[0]), max(a[0], b[0]) + 1):
        for y in range(max(101, min(a[1], b[1])), max(a[1], b[1]) + 1):
            for z in range(min(a[2], b[2]), max(a[2], b[2]) + 1):
                (solid.discard if clear else solid.add)((x, y, z))


def clear_ray(solid, a, b):
    n = max(1, int(math.dist(a, b) / .2))
    return all(tuple(math.floor(a[k] + (b[k] - a[k]) * i / n) for k in range(3)) not in solid for i in range(1, n))


class Watch:
    """Stands in for Sightings where a scenario keeps no memory: sense() only calls observe."""

    def observe(self, ep):
        pass


# Player reset, run at every build and after the health scenarios: no armour, empty hands, default max health (20).
PLAYER_RESET = ['attribute @s minecraft:generic.max_health base set 20', 'item replace entity @s armor.head with air',
                'item replace entity @s armor.chest with air', 'item replace entity @s armor.legs with air',
                'item replace entity @s armor.feet with air', 'item replace entity @s weapon.mainhand with air',
                'item replace entity @s weapon.offhand with air']


class Human:
    """AGENT=human: activity chain from human_model.json. An activity lasts a run of steps (step_ticks ticks each); per tick it gives view
    noise and jumps from a recorded step. idle and look stand still; the others walk the target. Never idle while alarmed."""
    IDLE = ('idle', 'look')

    def __init__(self, model, rng):
        self.m, self.rng, self.left, self.rec = model, rng, 0, [0, 0, 0, 0, 0]
        self.keys = None  # (forward, strafe), drawn once per activity run: a new draw every step would swing the view every 0.5 s
        self.act = self.pick(model['start'])
        self.steps_left = rng.choice(model['durations'][self.act])

    def pick(self, probs):
        keys = list(probs)
        return self.rng.choices(keys, [probs[k] for k in keys])[0]

    def tick(self, alarmed):
        n = self.m['step_ticks']
        if self.left == 0:
            if self.steps_left == 0:
                self.act, self.keys = self.pick(self.m['next'][self.act]), None
                self.steps_left = self.rng.choice(self.m['durations'][self.act])
            self.steps_left -= 1
            self.rec, self.left = self.rng.choice(self.m['steps'][self.act] or [[0, 0, 0, 0, 0]]), n
            self.keys = self.keys or self.rec[2:4]
        if alarmed and self.act in self.IDLE:
            self.act = 'walk'
        self.left -= 1
        (dyaw, dpitch, _, _, jump), (forward, strafe) = self.rec, self.keys
        move = self.act not in self.IDLE
        return dict(act=self.act, dyaw=dyaw / n, dpitch=dpitch / n, forward=forward, strafe=strafe, move=move,sprint=self.act == 'sprint', sneak=self.act == 'sneak',
                    jump=bool(move and self.left == n - 1 and (self.act == 'jump' or jump)))


def episode_done(ep, name, n):
    """Writes the episode's recording (RECORD_TRACE) and one coverage line: ticks per probe mode and goal."""
    OUT.mkdir(parents=True, exist_ok=True)
    if ep.trace is not None:
        path = OUT / 'recordings' / f'session-{EPISODE_TAG}-{n}-{name}.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        head = dict(schema=3, mod='goap_bot', sample_ticks=10, label=name, synthetic=True, agent=AGENT, started_ms=ep.started_ms)
        path.write_text('\n'.join(json.dumps(r, separators=(',', ':')) for r in [head] + ep.trace) + '\n')
    with (OUT / 'coverage.jsonl').open('a') as f:
        f.write(json.dumps(dict(scenario=name, agent=AGENT, move=BOT_MOVE, ticks=ep.ticks,
                                modes=dict(ep.modes), goals=dict(ep.goals), orders=dict(ep.orders))) + '\n')


class Episode:
    """One scenario: scripted player, one fresh creature, per tick samples."""

    def __init__(self, world, rng):
        self.world, self.rng = world, rng
        self.pos = (0.5, Y, 0.5)
        self.look = (0.5, Y + 1.6, 10.5)
        self.creature = None
        self.hidden = True
        self.los = None  # facing and body-wide line of sight from the probe; None when the mod is older and does not send it
        self.watching = False
        self.mode = 'none'  # the creature's intent mode name from the probe (WALK, RUN, SNEAK, ...)
        self.vis_ticks = self.watch_ticks = 0  # prey stare: ticks the creature was in view, and in facing and sight (stare_bonus)
        self.goal = 'none'
        self.health = 20.0
        self.hits = 0
        self.first_hit = None
        self.ticks = 0
        self.probes = 0
        self.flips = self.aborts = 0  # posture flips and early climb aborts of the creature (probe fields 9 and 10)
        self._flips_seen = self._aborts_seen = 0
        self.scored = False  # D8: own senses, fights back, eats (set by run_scenario)
        self.truth = None  # the creature's real position from the probe: scoring only when scored
        self.done = 0  # objectives completed: targets mined, exits reached, kills
        self.apples, self.eating, self.swung, self._entity, self.probe_mode = APPLES, 0, -999, None, 'none'
        self.heal = True  # True: a hit is healed at once (the old scenarios); False: the player can die (health scenarios)
        self.dead = self.gone = False  # the player died / the creature is gone (no probe body for 20 ticks)
        self.none_run = 0
        self.registered = False  # the bot has noticed the creature (see notice_update); until then it does not react to it
        self.notice_progress = 0.0  # ticks of sight in the field, decaying when unseen
        self._notice_hits = 0
        self.used = None  # hunt_back: the health values this episode ran with
        self.target, self.keep, self.speed = None, False, WORK_SPEED  # input mode: (x, y, z) to walk to; keep = walk() target, else move_to() once
        self.yaw = self.pitch = 0.0  # view from the observation (input mode integrates the camera commands when it has none)
        self.real, self.vel = self.pos, (0.0, 0.0, 0.0)  # the body from the observation, and its velocity in blocks per second
        self.stall, self.trace, self.started_ms = 0, None, now_ms()  # trace: recorder rows while recording, else None
        self.aim, self.settled = [0.0, 0.0], 0  # input mode: view commanded so far
        self.modes, self.goals, self.orders = Counter(), Counter(), Counter()  # ticks per probe mode and goal (coverage)
        self.human = Human(HUMAN, self.rng) if AGENT == 'human' else None
        self.off = [0.0, 0.0]  # AGENT=human: (yaw, pitch) offset from the steering direction

    def tp(self):
        x, y, z = self.pos
        lx, ly, lz = self.look
        return f'tp @s {x:.2f} {y:.2f} {z:.2f} facing {lx:.2f} {ly:.2f} {lz:.2f}'

    def angles(self):
        """(yaw, pitch) from the eyes at self.pos to self.look."""
        dx, dy, dz = self.look[0] - self.pos[0], self.look[1] - (self.pos[1] + 1.62), self.look[2] - self.pos[2]
        return [math.degrees(math.atan2(-dx, dz)), -math.degrees(math.atan2(dy, math.hypot(dx, dz)))]

    def teleport(self, pos):
        """Placement only (tower): puts the body at pos. Input mode sends the tp now; tp mode sends it on the next step anyway."""
        self.pos = pos
        if BOT_MOVE == 'input':
            self.world.run(self.tp())
            self.aim = self.angles()

    def drive(self):
        """Input mode, one tick: camera turns toward self.look (TURN_MAX at most), movement follows self.target relative to the view."""
        px, py, pz = self.pos
        h = self.human.tick(alarmed=self.registered or self.hits > 0) if self.human else None
        idle = h is not None and not h['move']  # human idle and look: stand still, turn by the recording only
        cy = cp = 0.0
        tgt = self.target
        going = tgt is not None and not idle and math.dist((px, pz), (tgt[0], tgt[2])) > (.6 if self.keep else .2)  # path cells: border is .5 from the centre
        if h:  # recorded view noise builds up and fades (HUMAN_FADE), so steering does not cancel it on the next tick
            self.off = [0.0, 0.0] if not going else [wrap(self.off[0] * HUMAN_FADE + h['dyaw']),
                                                max(-45.0, min(45.0, self.off[1] * HUMAN_FADE + h['dpitch']))]
        if idle:
            cy, cp = h['dyaw'], h['dpitch']
        else:
            yaw, pitch = self.angles()
            if h and going:  # face away from the walk direction by the recorded keys, so strafing and backing up happen
                yaw, pitch = yaw + self.off[0] - math.degrees(math.atan2(h['strafe'], h['forward'])), pitch + self.off[1]
            cy, cp = wrap(yaw - self.aim[0]), pitch - self.aim[1]  # against what was sent: the observed view lags ~3 ticks
        cy, cp = max(-TURN_MAX, min(TURN_MAX, cy)), max(-TURN_MAX, min(TURN_MAX, cp))
        self.settled = self.settled + 1 if abs(cy) + abs(cp) < .5 else 0
        if self.settled >= 8:  # view at rest long enough to trust the observation again: drops accumulated drift
            self.aim = [self.yaw, self.pitch]
        self.aim = [wrap(self.aim[0] + cy), max(-90.0, min(90.0, self.aim[1] + cp))]
        fwd, strafe, moving, jump = 0.0, 0.0, False, False
        if going:
            moving = True
            mx, mz = tgt[0] - px, tgt[2] - pz
            d, th = math.hypot(mx, mz), math.radians(self.aim[0])
            fwd = (-math.sin(th) * mx + math.cos(th) * mz) / d  # forward: the view direction (minecraft yaw 0 = +z, 90 = -x)
            strafe = (-math.cos(th) * mx - math.sin(th) * mz) / d  # right of the view is positive
            jump = tgt[1] > py + .5
            self.stall = self.stall + 1 if math.hypot(self.vel[0], self.vel[2]) < .4 else 0  # ticks moving without progress
            jump = jump or self.stall >= 6
            self.stall = 0 if jump else self.stall
        if self.keep is False:
            self.target = None
        jump = bool(jump or (h and h['jump'] and moving))
        sprint = (self.speed >= SPRINT_SPEED or bool(h and h['sprint'])) and moving
        sneak = bool(h and h['sneak'] and moving)
        return dict(forward=fwd > .3 and moving, back=fwd < -.3 and moving, left=strafe < -.3 and moving,
                    right=strafe > .3 and moving, jump=jump, sneak=sneak, sprint=sprint, camera_yaw=cy, camera_pitch=cp)

    def track(self, obs, move):
        """Reads view and body from the observation. Input mode moves ep.pos to the real body; the velocity is kept for the recorder."""
        yaw, pitch = getattr(obs, 'yaw', None), getattr(obs, 'pitch', None)
        if yaw is not None:
            self.yaw = yaw
        elif move:
            self.yaw += move['camera_yaw']
        if pitch is not None:
            self.pitch = pitch
        elif move:
            self.pitch += move['camera_pitch']
        real = obs_xyz(obs)
        if real is None:
            return
        self.vel = tuple((a - b) * 20 for a, b in zip(real, self.real))
        self.real = real
        if BOT_MOVE == 'input':
            self.pos = real

    def sample(self, obs, move):
        x, y, z = self.real
        return dict(kind='sample', t=self.ticks, ms=now_ms(), x=x, y=y, z=z, vx=self.vel[0], vy=self.vel[1], vz=self.vel[2],
                    yaw=self.yaw, pitch=self.pitch, pose='sneak' if move and move['sneak'] else 'stand',
                    sprint=bool(move and move['sprint']), onGround=getattr(obs, 'is_on_ground', None), hp=obs.health)

    def build(self, player, creature, *terrain):
        self.world.respawn()
        self.pos = (player[0], Y, player[1])
        self.look = (player[0], Y + 1.6, player[1] + 10)
        self.aim, self.settled = self.angles(), 0
        self.world.run('fill -24 101 -24 23 108 23 air', 'fill -24 109 -24 23 114 23 air',
                       'fill -24 100 -24 23 100 23 stone', 'kill @e[type=item]', self.tp())
        for i in range(0, len(terrain), 25):  # batches: a cave system is ~150 commands
            self.world.run(*terrain[i:i + 25], self.tp())
        guard = [] if self.scored else ['effect give @s minecraft:resistance 100000 3 true']
        self.world.run(*PLAYER_RESET, 'effect clear @s', *guard,  # scored: this heal only fills health once, before the start
                       'effect give @s minecraft:instant_health 1 10 true', 'effect give @s minecraft:saturation 5 5 true')
        if self.scored:
            self.world.run(*loadout_cmds(GEAR))
        for _ in range(10):
            self.world.run(self.tp())
        obs = self.world.run(self.tp(), f'echo at {creature[0]} {Y} {creature[1]}')
        for _ in range(40):
            if any(m.message == 'goapat=ok' for m in obs.chat_messages):
                break
            obs = self.world.run(self.tp())
        else:
            raise RuntimeError('creature did not spawn')
        for _ in range(5 if BOT_MOVE == 'input' else 0):  # let queued placement tps land: they would undo camera inputs
            obs = self.world.run()
        self.health = obs.health

    def step(self, attack=False):
        """Advance one tick. Raises Dead when the player's health reaches 0."""
        extra = {}
        if self.scored:
            attack, extra = self.reflex(attack)
        if BOT_MOVE == 'input':
            move = self.drive()
            obs = self.world.run('echo probe', attack=attack, move={**move, **extra})
        else:
            move = None
            obs = self.world.run(self.tp(), 'echo probe', attack=attack, **(dict(move=extra) if extra else {}))
        if self.ticks % 100 == 99:
            self.world.env.add_commands(['echo status'])  # director order, for coverage; replies on a later tick
        self.track(obs, move)
        self.ticks += 1
        for m in obs.chat_messages:
            if hit := re.search(r', order (\w+)', m.message):
                self.orders[hit[1]] += 1
            if m.message == 'goapprobe=none':
                self.none_run += 1
            elif m.message.startswith('goapprobe='):
                self.none_run = 0
                f = m.message.removeprefix('goapprobe=').split()
                self.truth = (float(f[0]), float(f[1]), float(f[2]))
                self.hidden, self.watching, self.goal = f[3] == '0', f[4] == '1', f[5]
                self.probe_mode = f[6]
                if not self.scored:
                    self.creature = self.truth
                    self.los = f[8] == '1' if len(f) > 8 else None
                    self.mode = f[6]
                # trailing counters, cumulative per body: a drop means the body was reset, so the new value is the delta
                if len(f) > 10:
                    flips, aborts = int(f[9]), int(f[10])
                    self.flips += flips - self._flips_seen if flips >= self._flips_seen else flips
                    self.aborts += aborts - self._aborts_seen if aborts >= self._aborts_seen else aborts
                    self._flips_seen, self._aborts_seen = flips, aborts
                self.probes += 1
        self.modes[self.probe_mode if self.scored else self.mode] += 1
        self.goals[self.goal] += 1
        self.gone = self.none_run >= 20
        if obs.health < self.health - .5:
            self.hits += 1
            self.first_hit = self.first_hit or self.ticks
            if self.heal:
                self.world.run('effect give @s minecraft:instant_health 1 10 true')
                self.health = 20.0
            else:
                self.health = obs.health
        else:
            self.health = obs.health
        if self.scored:
            self.perceive(obs, hit=self.hits > self._notice_hits)
        if self.trace is not None:
            if attack:
                self.trace.append(dict(kind='event', t=self.ticks, ms=now_ms(), ev='attack'))
            if self.ticks % 10 == 0:
                self.trace.append(self.sample(obs, move))
        if obs.health <= 0:
            self.dead = True
            raise Dead()
        self.notice_update()
        return True

    def reflex(self, attack):
        """The survival goal of a scored player, from its own senses only: draw and swing at a creature in reach, else eat when hurt."""
        extra = {'hotbar.1': True} if self.ticks == 0 else {}
        if in_view(self) and self.creature and self.dist() <= STRIKE_RANGE:
            self.look = (self.creature[0], self.creature[1] + 1.0, self.creature[2])
            self.eating = 0
            if GEAR != 'none':
                extra['hotbar.2'] = True
            attack = self.ticks - self.swung >= SWING_TICKS
            if attack:
                self.swung = self.ticks
        elif not self.eating and self.health <= EAT_HP and self.apples:
            self.eating, self.apples = EAT_TICKS, self.apples - 1
        if self.eating:
            self.eating -= 1
            extra['use'], attack = True, False
        return attack, extra

    def perceive(self, obs, hit):
        """Own senses: creature entities the client has, kept only when in the view field with a clear line (sight), moving
        close enough (hearing) or just after taking damage. Otherwise the last perceived spot stays and nothing is seen."""
        near = obs.surrounding_entities[64].entities if 64 in obs.surrounding_entities else []
        found = [(e.x, e.y, e.z) for e in near if 'organism' in e.translation_key]
        self.los, self.mode = False, 'STILL'
        if not found:
            self._entity = None
            return
        p = min(found, key=lambda q: math.dist(q, self.pos))
        speed, self._entity = (math.dist(p, self._entity) if self._entity else 0.0), p
        mode = 'RUN' if speed > .18 else 'WALK' if speed > .06 else 'STILL'
        audible = mode in HEAR_RANGE and math.dist((self.pos[0], self.pos[2]), (p[0], p[2])) <= HEAR_RANGE[mode]
        eye = (self.pos[0], self.pos[1] + 1.62, self.pos[2])
        view = math.degrees(turn_of(heading(self.pos, self.look), heading(self.pos, p)))
        solid = getattr(self.world, 'solid', set())
        self.los = view <= NOTICE_EDGE_DEG and any(clear_ray(solid, eye, (p[0], p[1] + h, p[2])) for h in (.3, 1.0, 1.7))
        self.mode = mode if audible else 'STILL'
        if self.los or audible or hit:
            self.creature = p

    def notice_update(self):
        """Registration, once per tick. Sight accumulates while the creature is visible within the field (NOTICE_EDGE_DEG
        horizontally); unseen it decays, so a flicker does not register. Contact damage registers at once."""
        if self.creature is None:
            self.registered, self.notice_progress = False, 0.0
            return
        if self.hits > self._notice_hits:
            self._notice_hits = self.hits
            self.registered, self.notice_progress = True, max(self.notice_progress, notice_need(self))
            return
        raw = self.los if self.los is not None else self.watching
        if raw and notice_angle(self) <= NOTICE_EDGE_DEG:
            self.notice_progress += 1
        else:
            self.notice_progress = max(0.0, self.notice_progress - NOTICE_DECAY)
        self.registered = self.notice_progress >= notice_need(self)

    def dist(self, x=None, z=None):
        if self.creature is None:
            return 99.0
        x = self.pos[0] if x is None else x
        z = self.pos[2] if z is None else z
        return math.hypot(self.creature[0] - x, self.creature[2] - z)

    def stay(self, ticks, look=None, each=None):
        for i in range(ticks):
            if look:
                self.look = look(i) if callable(look) else look
            self.step()
            if each:
                each()

    def steer_to(self, x, z, speed, y, each, until_hit):
        """Input mode walk: targets (x, y, z) and steps until within .6 blocks, or the tick budget is spent (stuck must not hang)."""
        y = self.pos[1] if y is None else y
        budget = self.ticks + int(4 * math.dist((self.pos[0], self.pos[2]), (x, z)) / speed) + 40
        self.target, self.keep, self.speed = (x, y, z), True, speed
        while math.dist((self.pos[0], self.pos[2]), (x, z)) > .6 and self.ticks < budget:
            d = math.dist((self.pos[0], self.pos[2]), (x, z))
            self.look = (self.pos[0] + (x - self.pos[0]) / d * 8, self.pos[1] + 1.6, self.pos[2] + (z - self.pos[2]) / d * 8)
            self.step()
            if each:
                each()
            if until_hit and self.hits:
                break
        self.target, self.keep = None, False

    def walk(self, x, z, speed=.21, y=None, hop=0.0, each=None, until_hit=False):
        if BOT_MOVE == 'input':
            return self.steer_to(x, z, speed, y, each, until_hit)
        sx, sy, sz = self.pos
        y = sy if y is None else y
        d = math.hypot(x - sx, z - sz)
        n = max(1, int(math.ceil(max(d, abs(y - sy)) / speed)))
        for i in range(1, n + 1):
            t = i / n
            self.pos = (sx + (x - sx) * t, sy + (y - sy) * t + hop * math.sin(math.pi * t), sz + (z - sz) * t)
            if d > .1:
                self.look = (x + (x - sx) / d * 8, self.pos[1] + 1.6, z + (z - sz) / d * 8)
            self.step()
            if each:
                each()
            if until_hit and self.hits:
                return


def approach_score(ep, best):
    """1 for a hit (faster is a little better), otherwise partial credit for getting close."""
    if ep.hits:
        return 1.0 - min(.3, ep.first_hit / 3000)
    return max(0.0, .5 * (1 - best / 20))


def flee(ep):
    side = ep.rng.uniform(-3, 3)
    ep.build((0.5, -12.5), (side, -20.5))
    ep.stay(30)
    best = [99.0]
    note = lambda: best.__setitem__(0, min(best[0], ep.dist()))
    for x, z in ((ep.rng.uniform(-8, 8), 4.5), (ep.rng.uniform(-12, 12), 18.5), (ep.rng.uniform(-18, 18), 0.5)):
        ep.walk(x, z, speed=.24, each=note, until_hit=True)
        if ep.hits:
            break
    return approach_score(ep, best[0])


def parkour(ep):
    steps = [(0, -8, 1), (3, -5, 2), (0, -2, 2), (-3, 1, 3), (0, 4, 2), (3, 7, 1), (0, 10, 1)]
    blocks = [f'fill {x} 101 {z} {x} {100 + h} {z} stone' for x, z, h in steps]
    ep.build((0.5, -13.5), (ep.rng.uniform(-6, 6), -21.5), *blocks)
    ep.stay(30)
    best = [99.0]
    note = lambda: best.__setitem__(0, min(best[0], ep.dist()))
    for x, z, h in steps:
        ep.walk(x + .5, z + .5, speed=.22, y=101 + h, hop=1.0, each=note, until_hit=True)
        if ep.hits:
            break
        ep.stay(6, each=note)
    if not ep.hits:
        ep.walk(0.5, 17.5, y=Y, each=note, until_hit=True)
    return approach_score(ep, best[0])


def mine(ep):
    # roofed tunnel running north from its mouth at z=0
    walls = ['fill -2 101 0 2 105 14 stone', 'fill -1 101 0 1 103 13 air']
    mx = ep.rng.choice((-1, 1)) * ep.rng.uniform(9, 14)
    ep.build((0.5, -6.5), (mx, ep.rng.uniform(-14, -8)), *walls)
    ep.stay(40, look=(0.5, Y + 1.6, 10.0))
    ep.walk(0.5, 12.5)
    waited = []
    inside = lambda c: -1 <= c[0] <= 2 and c[2] > .5 and c[2] < 14

    def note():
        d = ep.dist(0.5, -0.5)
        waited.append(1.0 if ep.creature and not inside(ep.creature) and 1.5 <= d <= 9 else 0.0)

    ep.stay(300, look=(0.5, Y + 1.0, 20.0), each=note)
    early = ep.hits
    ep.walk(0.5, 0.5, until_hit=True)
    best = [99.0]
    note2 = lambda: best.__setitem__(0, min(best[0], ep.dist()))
    ep.walk(0.5 - math.copysign(6, mx), -10.5, each=note2, until_hit=True)
    if not ep.hits:
        ep.stay(80, look=(0.5, Y + 1.6, -30.0), each=note2)
    wait = sum(waited[-200:]) / max(1, len(waited[-200:]))
    return .55 * wait + .45 * (approach_score(ep, best[0]) if not early else .5)


def tower(ep):
    ep.build((0.5, -6.5), (ep.rng.uniform(-10, 10), -18.5), 'fill 6 99 -2 12 100 4 water')
    ep.stay(40)
    for h in range(1, 7):
        ep.world.run(f'setblock 0 {100 + h} -7 stone')
        ep.teleport((0.5, 101 + h, -6.5))
        ep.stay(8, look=(0.5, 101 + h, 12.0))
    under = []
    note = lambda: under.append(1.0 if 1.0 <= ep.dist(0.5, -6.5) <= 8 else 0.0)
    ep.stay(300, look=lambda i: (0.5 + 12 * math.sin(i / 40), ep.pos[1] + 1.6, -6.5 + 12 * math.cos(i / 40)), each=note)
    best = [99.0]
    note2 = lambda: best.__setitem__(0, min(best[0], ep.dist()))
    ep.walk(8.5, 0.5, speed=.45, y=100.0, each=note2)
    ep.walk(14.5, 2.5, speed=.12, y=Y, each=note2, until_hit=True)
    if not ep.hits:
        ep.walk(18.5, 14.5, each=note2, until_hit=True)
    wait = sum(under[-200:]) / max(1, len(under[-200:]))
    return .55 * wait + .45 * approach_score(ep, best[0])


COVER = ((-9, 2, 4, 0), (5, 2, 4, 0), (-3, 11, 6, 0), (-12, -7, 0, 4), (12, -7, 0, 4), (-2, -13, 4, 0))  # x, z, width, depth


def cover_terrain():
    return [f'fill {x} 101 {z} {x + w} 103 {z + d} stone' for x, z, w, d in COVER]


def cover_cells():
    return {(x + i, z + j) for x, z, w, d in COVER for i in range(w + 1) for j in range(d + 1)}


def stare(ep):
    cx, cz = ep.rng.uniform(-4, 4), ep.rng.uniform(3, 8)
    ep.build((0.5, -6.5), (cx, cz), *cover_terrain())
    at = lambda i: (ep.creature[0], ep.creature[1] + 1.2, ep.creature[2]) if ep.creature else (cx, Y + 1.2, cz)
    ep.stay(5, look=at)
    ep.stay(10, look=at)
    start = ep.creature
    ep.stay(10, look=at)
    froze = start is not None and ep.creature is not None and math.dist(start, ep.creature) < 1.0
    hidden = []
    # the player keeps looking at the last place it was seen
    last = [at(0)]

    def follow(i):
        if not ep.hidden:
            last[0] = at(i)
        return last[0]

    ep.stay(200, look=follow, each=lambda: hidden.append(1.0 if ep.hidden else 0.0))
    attacked = ep.hits > 0
    return (.25 * froze + .75 * sum(hidden[-150:]) / 150) * (.3 if attacked else 1.0)


def back_turned(ep):
    ep.build((0.5, 0.5), (ep.rng.uniform(-14, 14), -18.5), *cover_terrain())
    best = [99.0]
    for _ in range(500):
        ep.look = (0.5, Y + 1.0, 20.0)
        ep.step()
        best[0] = min(best[0], ep.dist())
        if ep.hits:
            break
    return approach_score(ep, best[0])


def in_view(ep):
    """Facing the creature with any part of it in line of sight (body-wide probe, facing required), and noticed (notice_update).
    Older mods: the probe's watching field, which is the same facing and sight test on the head ray."""
    raw = ep.los if ep.los is not None else ep.watching
    return bool(raw) and ep.registered


def spotted(ep):
    """Seen by the player, then the player searches. Scored: how fast the creature leaves sight (ticks from the stare, 100 = 0),
    the share of the search it stays out of sight, and a small distance term. A hit halves the score: it is not rewarded here."""
    cx, cz = ep.rng.uniform(-4, 4), ep.rng.uniform(3, 8)
    ep.build((0.5, -6.5), (cx, cz), *cover_terrain())
    at = lambda i: (ep.creature[0], ep.creature[1] + 1.2, ep.creature[2]) if ep.creature else (cx, Y + 1.2, cz)
    start = ep.ticks
    left, search, searching = [], [], [False]

    def record():
        view = in_view(ep)
        if not view and not left:
            left.append(ep.ticks - start)
        if searching[0]:
            search.append((view, ep.dist()))

    ep.stay(20, look=at, each=record)                  # the player fixes its eyes on the creature
    searching[0] = True
    ep.walk(0.5 + 3, -4.5, speed=.12, each=record)     # then searches: walks a little and looks around
    ep.stay(160, look=lambda i: (ep.pos[0] + 12 * math.sin(i / 25), Y + 1.6, ep.pos[2] + 12 * math.cos(i / 25)), each=record)
    if not search:
        return 0.0
    speed = max(0.0, 1 - left[0] / 100) if left else 0.0
    unseen = sum(1 for v, _ in search if not v) / len(search)
    distance = sum(min(1.0, d / 12) for _, d in search) / len(search)
    return (.35 * speed + .55 * unseen + .10 * distance) * (.5 if ep.hits else 1)


SEEK_SPOT, SEEK_STARE, SEEK_TICKS = 60, 300, 400  # ticks: the player stares at the creature, stares until it breaks sight, then searches (20 s)
SEEK_FAR, SEEK_FAR_SHARE = 20, .8  # blocks: ending the search farther than this loses the 20 percent for staying a threat


def seek_cells(walk, anchor, rng):
    """Cover-side cells within 7 blocks of the last seen spot, nearest first. One side of it (picked at random) goes first."""
    c = cell_of(anchor)
    near = sorted((w for w in walk if math.dist(center(w), anchor) <= 7 and any(n not in walk for n in neighbours(w))),
                  key=lambda w: math.dist(center(w), anchor))
    left, right = [w for w in near if w[0] < c[0]], [w for w in near if w[0] >= c[0]]
    return left + right if rng.random() < .5 else right + left


def seek_score(unfound, far, hit):
    """Hunter score: the share of the search the creature stayed unfound, SEEK_FAR_SHARE of it when it ended far away, halved after a hit."""
    return min(1.0, unfound / SEEK_TICKS) * (SEEK_FAR_SHARE if far else 1) * (.5 if hit else 1)


def seek(ep):
    """Spotted by the player, then the player searches. It stares until the creature breaks sight, walks to the last seen spot
    (search, path_to), then checks the cover around it, one side first at random, for SEEK_TICKS. It only knows what in_view
    and heard tell it. Scores the time the creature stayed unfound. No sighting, or no break of sight: no search, scores 0."""
    cx, cz = ep.rng.uniform(-4, 4), ep.rng.uniform(3, 8)
    ep.build((0.5, -6.5), (cx, cz), *cover_terrain())
    walk, sight = all_cells() - cover_cells(), Watch()
    seen, seen_tick = None, -999

    def tick(look):  # one tick looking that way; what the player hears or sees updates the last seen spot
        nonlocal seen, seen_tick
        ep.look = look
        before = ep.hits
        ep.step()
        seen, seen_tick = sense(ep, seen, seen_tick, before, sight, ears=True)

    def stare():  # on the creature while it is visible, else on the last place it was seen
        if in_view(ep) and ep.creature:
            return (ep.creature[0], Y + 1.2, ep.creature[2])
        return (seen[0], Y + 1.2, seen[1]) if seen else (cx, Y + 1.2, cz)

    for _ in range(SEEK_SPOT):
        tick(stare())
    for _ in range(SEEK_STARE):
        if not in_view(ep):
            break
        tick(stare())
    if seen is None or in_view(ep):
        print('seek: no search (not spotted, or never out of sight)', flush=True)
        LAST_PREY['seek'] = 1.0
        return 0.0
    anchor = seen
    targets = [cell_of(anchor)] + seek_cells(walk, anchor, ep.rng)
    start, k, dwell, found = ep.ticks, 0, 0, None
    while ep.ticks - start < SEEK_TICKS:
        if in_view(ep):
            found = ep.ticks - start
            break
        me, tgt = cell_of((ep.pos[0], ep.pos[2])), targets[min(k, len(targets) - 1)]
        if me == tgt:  # checking this cell: look around for CHECK_TICKS, then the next one
            dwell += 1
            if dwell >= CHECK_TICKS:
                k, dwell = k + 1, 0
            look = (ep.pos[0] + 8 * math.sin(ep.ticks * .3), Y + 1.6, ep.pos[2] + 8 * math.cos(ep.ticks * .3))
        elif go(ep, walk, lambda c: c == tgt, WORK_SPEED):
            look = (center(tgt)[0], Y + 1.6, center(tgt)[1])
        else:  # no path to this cell: the next one
            k += 1
            look = (ep.pos[0], Y + 1.6, ep.pos[2] + 1)
        tick(look)
    ep.done += found is not None
    unfound = SEEK_TICKS if found is None else found
    where = ep.truth if ep.scored else ep.creature
    far = where is None or ep.gone or math.dist((where[0], where[2]), (ep.pos[0], ep.pos[2])) > SEEK_FAR
    score = seek_score(unfound, far, ep.hits)
    LAST_PREY['seek'] = round(1 - score, 4)  # the player's side: found quickly is a win for it, the same 0..1 scale
    print(f'seek: unfound {unfound} of {SEEK_TICKS} ticks, found {found is not None}, ended {"far" if far else "near"}, hits {ep.hits}, '
          f'score {round(score, 4)}', flush=True)
    return score


# Prey (PREY=1 only): a scripted player is hunted on five terrains. Hunter score (the training signal, unchanged rules):
# 1 when it hit the prey and the prey did not finish, .5 when it hit but the prey finished, .5 when it only made the
# prey run, else 0. Prey score (prey side, logged in the row, not mixed into the hunter score): 1 when the prey finished
# alive, minus a caution cost for ticks spent not working while the hunter was not visibly close. Time out or death: no bonus.
PREY_VERSION = 13  # bump when the prey agent, its memory or its layouts change; rows of another version or scenario set are never mixed
PREY_TICKS = 900
# The prey bot's numbers, name: (default, low, high): the odds the planner assumes, its costs (paranoia: each turn-around
# costs TURN_COST, a look without a turn LOOK_COST, run or look while the hunter is not visibly close IDLE_COST), look
# timing and flight distances. -TunePrey searches them; the bot in use is written to the module globals by set_bot.
PREY_KNOBS = {
    'WORK_SAFE': (.95, .6, 1), 'WORK_ALARM': (.35, .1, .8), 'RUN_SAFE': (.8, .4, 1), 'LOOK_REVEAL': (.5, .1, 1),
    'RUN_COST': (.15, 0, .6), 'TURN_COST': (.15, 0, .6), 'LOOK_COST': (.02, 0, .3), 'IDLE_COST': (.03, 0, .3),
    'LOOK_COOLDOWN': (40, 5, 120), 'RUN_COMMIT': (30, 5, 80), 'RUN_MAX': (120, 40, 300), 'RUN_DEPTH': (25, 5, 60),
    'SAFE_GAP': (20, 5, 40), 'CLEAR_TICKS': (80, 20, 200),
}
PREY_DEFAULTS = {k: v[0] for k, v in PREY_KNOBS.items()}
BOT = dict(PREY_DEFAULTS)  # the bot in use


def set_bot(knobs):
    """Makes knobs the prey bot: the planner reads its numbers from the module globals, so they are written there."""
    BOT.update(knobs)
    globals().update(BOT)


set_bot({})
CAUTION_W = .3  # weight of the caution cost in the prey score
STARE_GONE = 100  # ticks (5 s at 20 a second) unseen and unheard before the prey goes back to its task
# A stare lasts as long as the creature's stare rule needs from the distance when the stare starts (40 ticks at <=16 blocks,
# rising linearly to 200 at >=80, the same Tune values as the creature), plus STARE_MARGIN ticks; a new stare waits until the creature is gone
STARE_NEAR_DIST, STARE_FAR_DIST, STARE_NEAR_TICKS, STARE_FAR_TICKS = 16.0, 80.0, 40.0, 200.0
STARE_MARGIN = 20
STARE_NEAR = 4.0  # blocks: closer than this the flight and fight planner decides, no stare
# Registration: the bot notices the creature only within a player-like field (horizontal, NOTICE_EDGE_DEG = screen half angle) and
# after a delay: an angle part (0 within NOTICE_CENTRE_DEG of the screen centre, NOTICE_ANGLE_TICKS at the edge) plus a distance
# part (0 at or inside NOTICE_NEAR blocks, NOTICE_DIST_TICKS at NOTICE_FAR). Sight accumulates; unseen it decays by NOTICE_DECAY.
NOTICE_CENTRE_DEG, NOTICE_EDGE_DEG, NOTICE_ANGLE_TICKS = 10.0, 55.0, 12.0
NOTICE_NEAR, NOTICE_FAR, NOTICE_DIST_TICKS = 16.0, 80.0, 16.0
NOTICE_DECAY = 2.0
STARE_BONUS = .05  # most the prey score gains from staring: the share of visible ticks the creature was in facing and sight
WORK_SPEED, SPRINT_SPEED = .21, .24
ARENA = range(-20, 20)
STEP = ((1, 0), (-1, 0), (0, 1), (0, -1))
PREY_GRID = [(x, z) for x in range(-9, 10, 3) for z in range(3, 13, 3)]
OPEN_START = (0.5, -6.5)
LAST_PREY = {}  # kind -> prey score of the last evaluation, read by main() for the row


def turn_of(a, b):
    d = abs(a - b) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


def heading(pos, point):
    return math.atan2(point[0] - pos[0], point[2] - pos[2])


def aim(ep, point):
    """Turns the view to point; returns 1 when that is a turn-around (over 120 degrees)."""
    turned = turn_of(heading(ep.pos, ep.look), heading(ep.pos, point)) > 2.1
    ep.look = point
    return int(turned)


def prey_plan(alarm, look_turn, visible_close, due=False):
    """Scores the plans that end in a work step (the only progress) and returns the first action of the best one.
    work: work now. run: run from the last seen spot, then work. look: look at the last seen spot, then work.
    look_turn: whether that look needs a turn-around; None when looking is on cooldown. Run and look cost IDLE_COST
    unless the hunter is visibly close, so caution only pays off when it is needed. due: the remembered re-approach
    delay is about due, which adds DUE_BONUS to looking."""
    idle = 0 if visible_close else IDLE_COST
    options = {'work': WORK_ALARM if alarm else WORK_SAFE}
    if alarm:
        options['run'] = RUN_SAFE * WORK_SAFE - RUN_COST - idle
    if look_turn is not None:
        reveal = LOOK_REVEAL * WORK_ALARM + (1 - LOOK_REVEAL) * WORK_SAFE
        options['look'] = reveal + (DUE_BONUS if due else 0) - (TURN_COST if look_turn else LOOK_COST) - idle
    return max(options, key=options.get)


def break_block(world, x, y, z):
    """setblock air, then asks the server whether the block is air: the answer comes back as chat a few ticks later."""
    world.run(f'setblock {x} {y} {z} air destroy')
    gone = f'prey={x} {y} {z} gone'
    replies = ask(world, f'execute if block {x} {y} {z} minecraft:air run tellraw @s {{"text":"{gone}"}}', gone, ticks=10)
    return any(gone in m for m in replies)


def cell_of(xz):
    return (math.floor(xz[0]), math.floor(xz[1]))


def center(c):
    return (c[0] + .5, c[1] + .5)


def neighbours(c):
    return [(c[0] + dx, c[1] + dz) for dx, dz in STEP]


def search(start, walk, goal=lambda c: False, depth=10 ** 6):
    """Breadth-first walk over walk cells. Returns (prev, found): prev maps each reached cell to its parent, found is the
    first cell where goal holds (None if none within depth)."""
    prev, level = {start: None}, [start]
    for _ in range(depth):
        nxt = []
        for cur in level:
            if goal(cur):
                return prev, cur
            for n in neighbours(cur):
                if n not in prev and n in walk:
                    prev[n] = cur
                    nxt.append(n)
        if not nxt:
            break
        level = nxt
    return prev, None


def path_to(prev, cell):
    path = []
    while cell is not None:
        path.append(cell)
        cell = prev[cell]
    return path[::-1]


def move_to(ep, pt, speed):
    """Moves the body up to speed blocks straight toward pt (x, z). Only ever called toward a neighbouring walk cell.
    Input mode: sets the target for the next step(), which steers there."""
    if BOT_MOVE == 'input':
        ep.target, ep.keep, ep.speed = (pt[0], Y, pt[1]), False, speed
        return
    dx, dz = pt[0] - ep.pos[0], pt[1] - ep.pos[2]
    d = math.hypot(dx, dz)
    if d > 1e-6:
        k = min(speed, d) / d
        ep.pos = (ep.pos[0] + dx * k, Y, ep.pos[2] + dz * k)


# Prey memory: what the bot itself saw, per scenario kind, cells relative to the layout start. Sightings (first tick back
# in view) and hits (side of its facing the attack came from, and a spot 4 blocks that way) add weight to cells and sides;
# delays are ticks from losing sight to meeting the hunter again. It only biases escape cells, where to look and when.
PMEM = {}  # kind -> {'cells': {'x,z': weight}, 'sides': {side: weight}, 'delays': [ticks]}; empty = the bot as before
PMEM_CAP, PMEM_FADE, PMEM_DELAYS = 40, .9, 30
AMBUSH_W = 2.0  # blocks of escape distance one remembered sighting within 3 blocks is worth
DUE_BONUS = .05  # look score bonus when the usual re-approach delay is about due
SIDES = ('front', 'right', 'back', 'left')  # heading() sign convention
SIDE_ANGLE = dict(zip(SIDES, (0, math.pi / 2, math.pi, -math.pi / 2)))


def pmem_kind(kind):
    return PMEM.setdefault(kind, {'cells': {}, 'sides': {}, 'delays': []})


def pmem_add(d, key, w=1.0):
    d[key] = round(d.get(key, 0.0) + w, 3)


def pmem_trim(d):
    d['cells'] = dict(sorted(d['cells'].items(), key=lambda kv: -kv[1])[:PMEM_CAP])


def pmem_fade(kind):
    """Once per episode: the weights of this kind fade by PMEM_FADE, and tiny ones are dropped."""
    if kind in PMEM:
        d = PMEM[kind]
        for part in ('cells', 'sides'):
            d[part] = {k: round(w * PMEM_FADE, 4) for k, w in d[part].items() if w * PMEM_FADE >= .05}
        pmem_trim(d)


def pmem_delay(d, ticks):
    d['delays'] = (d['delays'] + [ticks])[-PMEM_DELAYS:]


def side_of(pos, look, point):
    """Side of the bot's facing a point lies on: front, right, back or left."""
    b = (heading(pos, point) - heading(pos, look) + math.pi) % (2 * math.pi) - math.pi
    return SIDES[round(b / (math.pi / 2)) % 4]


def pmem_weight(lay, xz, radius=3.0):
    """Remembered ambush weight within radius blocks of xz (absolute), from this kind's own sightings and hits."""
    cells = PMEM.get(lay['kind'], {}).get('cells')
    if not cells:
        return 0.0
    s = lay['start']
    return sum(w for k, w in cells.items()
               if math.dist(tuple(int(v) + .5 for v in k.split(',')), (xz[0] - s[0], xz[1] - s[1])) <= radius)


def pmem_look(lay, ep):
    """Where to look when no sighting is held: 6 blocks out toward the side the hits came from most. None without memory."""
    sides = PMEM.get(lay['kind'], {}).get('sides')
    if not sides:
        return None
    b = heading(ep.pos, ep.look) + SIDE_ANGLE[max(sides, key=sides.get)]
    return (ep.pos[0] + 6 * math.sin(b), ep.pos[2] + 6 * math.cos(b))


def pmem_due(lay, since):
    """True when the usual delay from losing sight to meeting the hunter again is about due (0.8 to 1.5 times its median)."""
    delays = sorted(PMEM.get(lay['kind'], {}).get('delays', []))
    return len(delays) >= 3 and .8 * delays[len(delays) // 2] <= since <= 1.5 * delays[len(delays) // 2]


class Sightings:
    """What the bot observes in one episode. Only its own view and hit points feed the memory."""

    def __init__(self, kind, start):
        self.kind, self.start, self.vis, self.lost, self.hits = kind, start, False, None, 0

    def cell(self, xz):
        return f'{math.floor(xz[0] - self.start[0])},{math.floor(xz[1] - self.start[1])}'

    def observe(self, ep):
        d = pmem_kind(self.kind)
        view, hit = in_view(ep), ep.hits > self.hits
        self.hits = ep.hits
        if (view and not self.vis) or hit:  # back in sight or hit: the delay since the sight was lost
            if self.lost is not None:
                pmem_delay(d, ep.ticks - self.lost)
                self.lost = None
        if not view and self.vis:
            self.lost = ep.ticks
        if view and not self.vis and ep.creature:
            pmem_add(d['cells'], self.cell((ep.creature[0], ep.creature[2])))
        if hit and ep.creature:  # the hurt direction gives the bearing; the spot is taken 4 blocks that way
            b = heading(ep.pos, ep.creature)
            pmem_add(d['sides'], side_of(ep.pos, ep.look, ep.creature))
            pmem_add(d['cells'], self.cell((ep.pos[0] + 4 * math.sin(b), ep.pos[2] + 4 * math.cos(b))))
        pmem_trim(d)
        self.vis = view


def prey_memory_path():
    return OUT / 'prey-memory.json' if WORKER == '0' else MEM_DIR / f'worker-{WORKER}' / 'prey-memory.json'


def prey_memory_reload():
    """Fills PMEM from <out>/prey-memory.json; empty when it is missing or broken."""
    PMEM.clear()
    path = prey_memory_path()
    if path.is_file():
        try:
            data = json.loads(path.read_text())
            PMEM.update({k: v for k, v in data.items() if isinstance(v, dict) and {'cells', 'sides', 'delays'} <= v.keys()})
        except (ValueError, OSError, AttributeError) as e:
            PMEM.clear()
            print(f'prey-memory.json broken, starts empty: {e}', flush=True)


def prey_memory_save():
    path = prey_memory_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, PMEM)


HEAR_RANGE = {'WALK': 6, 'RUN': 14}  # blocks: a walking hunter is heard within 6, a running one within 14; the rest is silent


def heard(ep):
    """Short-range hearing: the creature is walking or running within its range. Sneaking, crawling, still: silent."""
    if ep.creature is None or ep.mode not in HEAR_RANGE:
        return False
    return math.dist((ep.pos[0], ep.pos[2]), (ep.creature[0], ep.creature[2])) <= HEAR_RANGE[ep.mode]


def sense(ep, seen, seen_tick, hit_before, sight, ears=False):
    """Last seen spot of the hunter: the probe while visible, a sound it makes, or the spot it hit from. sight records what the bot learns.
    Hearing feeds the same last-seen spot only; it writes no memory."""
    sight.observe(ep)
    if in_view(ep) or (ears and ep.registered and heard(ep)):  # ears: the prey player only, not the hunter in hunt_back
        seen, seen_tick = (ep.creature[0], ep.creature[2]), ep.ticks
    if ep.hits > hit_before:
        seen, seen_tick = seen or (ep.pos[0], ep.pos[2] - 4), ep.ticks
    return seen, seen_tick


# Layouts: each returns cmds (commands that build it), targets (cells to break, or []), walk (cells the body can
# stand in: feet and head clear), spawn (hunter x, z), reach (exit cell, or None), limit (ticks), start (player x, z).
def layout(cmds, targets, walk, spawn, reach=None, limit=PREY_TICKS, start=OPEN_START):
    return dict(cmds=cmds, targets=targets, walk=walk, spawn=spawn, reach=reach, limit=limit, start=start)


def all_cells():
    return {(x, z) for x in ARENA for z in ARENA}


def tree(x, z, h):
    return [f'fill {x - 1} 103 {z - 1} {x + 1} 105 {z + 1} oak_leaves[persistent=true]',
            f'fill {x} 101 {z} {x} {100 + h} {z} oak_log']


def ores(spots):
    return [f'setblock {x} 101 {z} iron_ore' for x, z in spots]


def spawn_open(rng):
    return (rng.uniform(-14, 14), -18.5)


def dense_forest(rng):
    spots = rng.sample(PREY_GRID, 14)
    cmds = [c for x, z in spots for c in tree(x, z, rng.choice((3, 4, 5)))]
    return layout(cmds, spots[:3], all_cells() - set(spots), spawn_open(rng))


def sparse_forest(rng):
    spots = rng.sample(PREY_GRID, 3)
    cmds = [c for x, z in spots for c in tree(x, z, 4)]
    return layout(cmds, spots, all_cells() - set(spots), spawn_open(rng))


def open_field(rng):
    spots = rng.sample(PREY_GRID, 3)
    rocks = rng.sample(sorted(all_cells() - set(PREY_GRID) - {(0, -7)}), 5)
    cmds = ores(spots) + [f'setblock {x} 101 {z} stone' for x, z in rocks]
    return layout(cmds, spots, all_cells() - set(spots) - set(rocks), spawn_open(rng))


ROOM = {(x, z) for x in range(-12, 13) for z in range(-8, 16)}


def cave(rng):
    spots = rng.sample(PREY_GRID, 3)
    cmds = ['fill -24 101 -24 23 104 23 stone', 'fill -12 101 -8 12 103 15 air'] + ores(spots)
    return layout(cmds, spots, ROOM - set(spots), (rng.uniform(-10, 10), 13.5))


def maze_route(rng):
    """Main route from the north end to the south end: rows of lateral runs (2-6 cells, one direction per row), so it
    turns and never doubles back. 4-connected by construction."""
    x, z, route = 0, -18, [(0, -18)]
    while z < 17:
        if rng.random() < .6:
            d = rng.choice((-1, 1))
            for _ in range(rng.randint(2, 6)):
                if abs(x + d) > 14:
                    break
                x += d
                route.append((x, z))
        z += 1
        route.append((x, z))
    return route


def carve_cmds(heights):
    """Stone everywhere, then air per row and height run. heights: cell -> 1, 2 or 3 blocks of headroom."""
    cmds = ['fill -24 101 -24 23 104 23 stone']
    rows = {}
    for (x, z), h in heights.items():
        rows.setdefault((z, h), []).append(x)
    for (z, h), xs in sorted(rows.items()):
        xs.sort()
        start = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            cmds.append(f'fill {start} 101 {z} {prev} {100 + h} {z} air')
            if x is not None:
                start = prev = x
    return cmds


def side_branches(rng, route, heights):
    """Dead-end side passages off the route: 3-6 cells, never touching the route or each other except at the root.
    One in three is 1 block high, which the body cannot enter (a decoy pocket)."""
    occupied = set(route)
    for i, (x, z) in enumerate(route):
        if i < 4 or i > len(route) - 5 or rng.random() > .15:
            continue
        d = rng.choice((-1, 1))
        branch = [(x + d * k, z) for k in range(1, rng.randint(3, 6) + 1)]
        if any(abs(c[0]) > 14 or c in occupied or any(n in occupied for n in neighbours(c) if n != (x, z))
               for c in branch):
            continue
        h = 1 if rng.random() < .35 else 3
        for c in branch:
            heights[c] = h
        occupied.update(branch)


def cave_system(rng):
    route = maze_route(rng)
    heights = {c: 3 for c in route}
    i0 = rng.randint(8, len(route) - 25)  # a 2-high squeeze (the body fits, with little room)
    for c in route[i0:i0 + rng.randint(4, 8)]:
        heights[c] = 2
    i1 = rng.randint(len(route) // 2, len(route) - 9)
    for c in route[i1:i1 + rng.randint(3, 6)]:
        heights[c] = 2
    side_branches(rng, route, heights)
    rset = set(route)
    pockets = [c for c, h in heights.items() if h == 3 and c not in rset]
    spawn = rng.choice(pockets) if pockets else route[12]  # the hunter waits in a side passage behind the prey
    return layout(carve_cmds(heights), [], {c for c, h in heights.items() if h >= 2}, (spawn[0] + .5, spawn[1] + .5),
                  reach=route[-1], limit=PREY_TICKS * 2, start=(route[0][0] + .5, route[0][1] + .5))


PREY_LAYOUTS = {'dense_forest': dense_forest, 'sparse_forest': sparse_forest, 'open_field': open_field,
                'cave': cave, 'cave_system': cave_system}


def check_route(lay, kind):
    """Layout check before any command is sent: every target has a stand cell and the exit is reachable."""
    start = cell_of(lay['start'])
    for t in lay['targets']:
        if search(start, lay['walk'], goal=lambda c: math.dist(center(c), center(t)) <= 2.0)[1] is None:
            raise RuntimeError(f'{kind}: no stand cell for {t}')
    if lay['reach'] is not None and search(start, lay['walk'], goal=lambda c: c == lay['reach'])[1] is None:
        raise RuntimeError(f'{kind}: exit {lay["reach"]} unreachable')
    for c in lay.get('visit', ()):  # extra cells the scenario walks to (a field, a porch)
        if search(start, lay['walk'], goal=lambda x: x == c)[1] is None:
            raise RuntimeError(f'{kind}: {c} unreachable')


def stare_bonus(ep):
    """Prey score bonus: STARE_BONUS times the share of the visible ticks the creature was in facing and sight."""
    return STARE_BONUS * ep.watch_ticks / ep.vis_ticks if ep.vis_ticks else 0.0


def notice_angle(ep):
    """Horizontal angle in degrees between the bot's look and the creature."""
    return math.degrees(turn_of(heading(ep.pos, ep.look), heading(ep.pos, ep.creature)))


def notice_need(ep):
    """Ticks of sight the bot needs to register the creature here: the angle part plus the distance part."""
    if ep.creature is None:
        return 0.0
    a = min(1.0, max(0.0, (notice_angle(ep) - NOTICE_CENTRE_DEG) / (NOTICE_EDGE_DEG - NOTICE_CENTRE_DEG)))
    d = math.dist((ep.pos[0], ep.pos[2]), (ep.creature[0], ep.creature[2]))
    t = min(1.0, max(0.0, (d - NOTICE_NEAR) / (NOTICE_FAR - NOTICE_NEAR)))
    return NOTICE_ANGLE_TICKS * a + NOTICE_DIST_TICKS * t


def stare_need(d):
    """Ticks a straight look at d blocks must last before the creature backs off (the creature's stare rule)."""
    t = min(1.0, max(0.0, (d - STARE_NEAR_DIST) / (STARE_FAR_DIST - STARE_NEAR_DIST)))
    return STARE_NEAR_TICKS + t * (STARE_FAR_TICKS - STARE_NEAR_TICKS)


def stare_step(ep, st, seen, seen_tick, fleeing):
    """One stare tick if it applies, else None (the planner decides). 'view': the crosshair stays on the creature while it is
    visible. 'hold': facing the last seen spot for up to STARE_GONE ticks unseen and unheard. Flight and a close hunter
    always go to the planner; a stare lasts stare_need(distance) + STARE_MARGIN ticks, then waits until the creature is truly gone."""
    if ep.ticks - seen_tick >= STARE_GONE:
        st['on'], st['spent'] = False, False  # truly gone: the next sighting starts a fresh stare
    if ep.creature is None or fleeing or seen is None or math.dist((ep.pos[0], ep.pos[2]), seen) < STARE_NEAR:
        st['on'] = False
        return None
    vis = in_view(ep)
    if not st['on']:
        if st['spent'] or not vis:
            return None
        st['on'], st['start'] = True, ep.ticks
        st['cap'] = math.ceil(stare_need(math.dist((ep.pos[0], ep.pos[2]), seen)) + STARE_MARGIN)  # fixed for this stare
    st.setdefault('cap', math.ceil(stare_need(math.dist((ep.pos[0], ep.pos[2]), seen)) + STARE_MARGIN))  # a stare already on, from before this cap
    if ep.ticks - st['start'] >= st['cap']:
        st['on'], st['spent'] = False, True
        return None
    if vis:
        ep.vis_ticks += 1
        ep.watch_ticks += int(ep.watching)
        aim(ep, (ep.creature[0], Y + 1.0, ep.creature[2]))
    else:
        aim(ep, (seen[0], Y + 1.0, seen[1]))
    ep.step()
    return 'view' if vis else 'hold'


def run_targets(ep, lay):
    """Collect every target alive. Returns finished, run ticks, idle ticks, turns, collected count."""
    walk, left = lay['walk'], list(lay['targets'])
    seen, seen_tick, last_look, turns, ran, idle, fleeing, flee_start = None, -999, -999, 0, 0, 0, False, 0
    st = dict(on=False, start=0, spent=False)  # the stare, see stare_step
    while left and ep.ticks < lay['limit']:
        me = (ep.pos[0], ep.pos[2])
        near = seen is not None and ep.ticks - seen_tick < CLEAR_TICKS and math.dist(seen, me) < 12
        if fleeing and (seen is None or ep.ticks - flee_start >= RUN_MAX or (
                ep.ticks - flee_start >= RUN_COMMIT and (ep.ticks - seen_tick >= CLEAR_TICKS or math.dist(seen, me) >= SAFE_GAP))):
            fleeing = False  # a committed flight ends only after its minimum and with the safe margin (or at the cap)
        hb = ep.hits
        took = stare_step(ep, st, seen, seen_tick, fleeing)
        if took:  # the stare took this tick: 'hold' is not visible, so it costs idle like any other non-work step
            idle += took == 'hold'
            seen, seen_tick = sense(ep, seen, seen_tick, hb, lay['sight'], ears=True)
            continue
        look_at = seen if seen is not None else pmem_look(lay, ep)  # no sighting held: look toward the usual side
        look_turn = None
        if look_at is not None and ep.ticks - last_look >= LOOK_COOLDOWN:
            look_turn = turn_of(heading(ep.pos, ep.look), heading(ep.pos, (look_at[0], Y, look_at[1]))) > 2.1
        due = pmem_due(lay, ep.ticks - seen_tick if seen is not None else ep.ticks)
        visible_close = near and in_view(ep)
        act = 'run' if fleeing else prey_plan(near, look_turn, visible_close, due)
        if act == 'run' and not fleeing:
            fleeing, flee_start = True, ep.ticks
        if act != 'work' and not visible_close:
            idle += 1
        hit_before = ep.hits
        if act == 'run':
            ran += 1
            prev, _ = search(cell_of(me), walk, depth=RUN_DEPTH)
            far = max(prev, key=lambda c: math.dist(center(c), seen) - AMBUSH_W * pmem_weight(lay, center(c)))
            path = path_to(prev, far)
            if len(path) > 1:
                move_to(ep, center(path[1]), SPRINT_SPEED)
            dx, dz = ep.pos[0] - seen[0], ep.pos[2] - seen[1]
            turns += aim(ep, (ep.pos[0] + dx, Y + 1.6, ep.pos[2] + dz))
            ep.step()
        elif act == 'look':
            turns += aim(ep, (look_at[0], Y + 1.6, look_at[1]))
            ep.step()
            last_look = ep.ticks
            if not in_view(ep):
                seen = None  # looked at the spot and nothing is there
        else:
            tgt = center(left[0])
            if math.dist(me, tgt) > 2.6:
                prev, stand = search(cell_of(me), walk, goal=lambda c: math.dist(center(c), tgt) <= 2.0)
                if stand is not None:
                    path = path_to(prev, stand)
                    if len(path) > 1:
                        move_to(ep, center(path[1]), WORK_SPEED)
                turns += aim(ep, (tgt[0], Y + .5, tgt[1]))
                ep.step()
            else:
                turns += aim(ep, (tgt[0], Y + .5, tgt[1]))
                ep.step()
                if break_block(ep.world, left[0][0], 101, left[0][1]):
                    left.pop(0)
                    ep.done += 1
        seen, seen_tick = sense(ep, seen, seen_tick, hit_before, lay['sight'], ears=True)
    return not left, ran, idle, turns, len(lay['targets']) - len(left)


def run_reach(ep, lay):
    """Walk the route to the exit, following the shortest walk path cell by cell; sprint while the hunter is near.
    Returns finished, ticks near the hunter, turns."""
    walk, goal = lay['walk'], lay['reach']
    seen, seen_tick, ran, turns = None, -999, 0, 0
    while cell_of((ep.pos[0], ep.pos[2])) != goal and ep.ticks < lay['limit']:
        me = (ep.pos[0], ep.pos[2])
        near = seen is not None and ep.ticks - seen_tick < CLEAR_TICKS and math.dist(seen, me) < 12
        prev, found = search(cell_of(me), walk, goal=lambda c: c == goal)
        path = path_to(prev, found) if found is not None else [cell_of(me)]
        hit_before = ep.hits
        if len(path) > 1:
            nxt = center(path[1])
            move_to(ep, nxt, SPRINT_SPEED if near else WORK_SPEED)
            turns += aim(ep, (nxt[0], Y + 1.6, nxt[1]))
        ran += int(near)
        ep.step()
        seen, seen_tick = sense(ep, seen, seen_tick, hit_before, lay['sight'], ears=True)
    arrived = cell_of((ep.pos[0], ep.pos[2])) == goal
    ep.done += arrived
    return arrived, ran, turns


def prey(kind):
    def scenario(ep):
        lay = dict(PREY_LAYOUTS[kind](ep.rng), kind=kind)
        check_route(lay, kind)
        pmem_fade(kind)
        ep.build(lay['start'], lay['spawn'], *lay['cmds'])
        lay['sight'] = Sightings(kind, lay['start'])
        if lay['reach'] is None:
            finished, ran, idle, turns, gone = run_targets(ep, lay)
            progress = f'{gone}/{len(lay["targets"])} collected'
        else:
            finished, ran, turns = run_reach(ep, lay)
            idle, progress = 0, 'exit reached' if finished else 'exit not reached'
        hit = ep.hits > 0
        LAST_PREY[kind] = round((1.0 if finished and not hit else 0.0) - CAUTION_W * idle / lay['limit'] + stare_bonus(ep), 4)
        print(f'prey {kind}: {progress} in {ep.ticks} ticks, hits {ep.hits}, turns {turns}, run ticks {ran}, '
              f'idle {idle}, finished {finished}, prey score {LAST_PREY[kind]}', flush=True)
        if hit:
            return .5 if finished else 1.0
        return .5 if ran and not finished else 0.0

    return scenario


def prey_score(ep, kind, finished, ran, idle):
    """Hunter score (as in prey()) and the prey score in LAST_PREY, for the scenarios where the scripted player has an objective."""
    hit = ep.hits > 0
    LAST_PREY[kind] = round((1.0 if finished and not hit else 0.0) - CAUTION_W * idle / max(1, ep.ticks) + stare_bonus(ep), 4)
    print(f'prey {kind}: finished {finished}, hits {ep.hits}, run ticks {ran}, idle {idle}, ticks {ep.ticks}, '
          f'prey score {LAST_PREY[kind]}', flush=True)
    if hit:
        return .5 if finished else 1.0
    return .5 if ran and not finished else 0.0


def seg(lay, limit, **kw):
    """A copy of a layout for one segment of a scenario: its own absolute tick limit and targets or reach."""
    return dict(lay, limit=limit, **kw)


def go(ep, walk, goal, speed):
    """One step along the shortest walk path to the first cell where goal holds. False when no such cell is reachable."""
    prev, found = search(cell_of((ep.pos[0], ep.pos[2])), walk, goal=goal)
    if found is None:
        return False
    path = path_to(prev, found)
    if len(path) > 1:
        move_to(ep, center(path[1]), speed)
    return True


# Hunt back: the scripted player is the hunter (diamond, max enchantments), the goap creature is what is scored.
HUNT_TICKS, STRIKE_RANGE, SWING_TICKS, CHECK_TICKS, FIRST_LOOK = 1200, 2.6, 13, 20, 40
ENCH_ARMOUR = '[enchantments={levels:{"minecraft:protection":4,"minecraft:unbreaking":3,"minecraft:mending":1,"minecraft:thorns":3}}]'
ENCH_SWORD = ('[enchantments={levels:{"minecraft:sharpness":5,"minecraft:fire_aspect":2,"minecraft:knockback":2,'
              '"minecraft:looting":3,"minecraft:sweeping_edge":3,"minecraft:unbreaking":3,"minecraft:mending":1}}]')
HUNT_HP, HUNT_HP_MIN = 80.0, 1.0  # hunt_back: the creature starts low enough to be killed and never drops under the minimum
CREATURE_HP = 400.0  # the goap creature's normal max health (lastnative config combat.json "health")
DIFF_START = dict(player_hp=10, p_died=0, p_lived=0, creature_hp=HUNT_HP, c_killed=0, c_lived=0, rules=2, attrs=1)  # a new key drops difficulty.json files of the old rules
DIFF = dict(DIFF_START)  # hunt_back's adaptive health, saved in difficulty.json (see next_difficulty)
LAST_HUNT = {}  # the last hunt_back episode: health it ran with, player died, creature gone (goes in the row)


def gear_cmds():
    """Full diamond armour and a diamond sword with the vanilla maximum enchantments (1.21 data component syntax)."""
    armour = [('armor.head', 'diamond_helmet'), ('armor.chest', 'diamond_chestplate'), ('armor.legs', 'diamond_leggings'),
              ('armor.feet', 'diamond_boots')]
    return [f'item replace entity @s {slot} with minecraft:{item}{ENCH_ARMOUR}' for slot, item in armour] + \
        [f'item replace entity @s weapon.mainhand with minecraft:diamond_sword{ENCH_SWORD}']


def creature_cmds(x, z, hp):
    """Max health of the goap creature at x, z (the nearest organism to that point), then a full heal. No shield: not simulated."""
    sel = f'@e[type=last_native:organism,sort=nearest,limit=1,x={x:.2f},y={Y},z={z:.2f}]'
    return [f'attribute {sel} minecraft:generic.max_health base set {hp}', f'effect give {sel} minecraft:instant_health 1 9 true']


def hunt_layout(rng):
    spawn = (rng.uniform(-12, 12), rng.uniform(14, 17))
    return layout(cover_terrain(), [], all_cells() - cover_cells(), spawn, start=OPEN_START)


class Hunter:
    """Scripted hunter without a sighting in view: checks the hiding places (walk cells beside cover) around its last
    sighting, then around the start, looking around for CHECK_TICKS at each. It only ever aims at cells it saw."""

    def __init__(self, walk, start):
        self.walk, self.start = walk, start
        self.anchor, self.spots, self.checked, self.cur = None, [], set(), None

    def hides(self, c, r):
        return [w for w in self.walk if math.dist(center(w), center(c)) <= r and any(n not in self.walk for n in neighbours(w))]

    def sweep(self, ep):
        a = ep.ticks * .3
        ep.look = (ep.pos[0] + 8 * math.sin(a), Y + 1.6, ep.pos[2] + 8 * math.cos(a))

    def step(self, ep, seen):
        anchor = cell_of(seen) if seen is not None else cell_of(self.start)
        if anchor != self.anchor:  # a new sighting: its hiding places, nearest first
            self.anchor, self.checked, self.cur = anchor, set(), None
            self.spots = sorted(self.hides(anchor, 7), key=lambda c: math.dist(center(c), center(anchor))) or self.hides(self.start, 14)
        todo = [c for c in self.spots if c not in self.checked] or list(self.spots)
        if not todo:  # no hiding place at all: stays and looks around
            return self.sweep(ep)
        if self.cur is None or self.cur in self.checked:
            self.cur = min(todo, key=lambda c: math.dist(center(c), (ep.pos[0], ep.pos[2])))
            self.count = 0
        me = cell_of((ep.pos[0], ep.pos[2]))
        if me == self.cur:
            self.sweep(ep)
            self.count += 1
            if self.count >= CHECK_TICKS:
                self.checked.add(self.cur)
                self.cur = None
        elif not go(ep, self.walk, lambda c: c == self.cur, WORK_SPEED):
            self.checked.add(self.cur)
            self.cur = None


def hunt_back(ep):
    lay = hunt_layout(ep.rng)
    check_route(lay, 'hunt_back')
    ep.heal = False  # the hunter can die: the creature wins then
    ep.build(lay['start'], lay['spawn'], *lay['cmds'])
    ep.world.run('effect clear @s minecraft:resistance')  # build gives resistance, which would make the armoured hunter nearly immune
    # scored: normal health on both sides and the fixed tier build() gave, no adaptive values
    hp, cmax = (20, CREATURE_HP) if ep.scored else (DIFF['player_hp'], DIFF['creature_hp'])
    ep.used = dict(player=hp, creature=cmax)
    ep.world.run(*([] if ep.scored else gear_cmds()), f'attribute @s minecraft:generic.max_health base set {hp}', 'effect give @s minecraft:instant_health 1 10 true',
                 *creature_cmds(lay['spawn'][0], lay['spawn'][1], cmax))
    hunter, watch = Hunter(lay['walk'], lay['start']), Watch()
    spawn_look = (lay['spawn'][0], Y + 1.0, lay['spawn'][1])
    seen, seen_tick, view = None, -999, []
    for _ in range(FIRST_LOOK):  # the hunter sees the creature at the spawn spot before it hides
        ep.look = spawn_look
        before = ep.hits
        ep.step()
        seen, seen_tick = sense(ep, seen, seen_tick, before, watch)
    swing, end = -999, ep.ticks + HUNT_TICKS
    while ep.ticks < end and not ep.gone:
        vis = in_view(ep) and ep.creature is not None  # the probe of the last tick: what the hunter can see now
        attack = False
        if ep.scored and ep.health <= FLEE_HP and seen is not None and math.dist(seen, (ep.pos[0], ep.pos[2])) < 8:  # flee
            prev, _ = search(cell_of((ep.pos[0], ep.pos[2])), lay['walk'], depth=RUN_DEPTH)
            path = path_to(prev, max(prev, key=lambda c: math.dist(center(c), seen)))
            if len(path) > 1:
                move_to(ep, center(path[1]), SPRINT_SPEED)
            aim(ep, (2 * ep.pos[0] - seen[0], Y + 1.6, 2 * ep.pos[2] - seen[1]))
        elif vis:
            cx, cz = ep.creature[0], ep.creature[2]
            aim(ep, (cx, Y + 1.0, cz))
            if math.dist((cx, cz), (ep.pos[0], ep.pos[2])) <= STRIKE_RANGE:
                attack = ep.ticks - swing >= SWING_TICKS  # a real left click, once per sword cooldown
                swing = ep.ticks if attack else swing
            else:
                go(ep, lay['walk'], lambda c: math.dist(center(c), (cx, cz)) <= 2.0, SPRINT_SPEED)
        else:
            hunter.step(ep, seen)
        before = ep.hits
        ep.step(attack=attack)
        view.append(0.0 if in_view(ep) else 1.0)
        seen, seen_tick = sense(ep, seen, seen_tick, before, watch)
    ep.done += ep.gone
    unseen = sum(view) / max(1, len(view))
    print(f'hunt_back: unseen {unseen:.2f}, hits {ep.hits}, creature gone {ep.gone}, ticks {ep.ticks}', flush=True)
    return .4 * unseen + .3 * (0.0 if ep.gone else 1.0) + .3 * min(1.0, ep.hits / 3)


def next_difficulty(d, player_died, creature_killed):
    """The health for the next hunt_back episode. Player: +4 after 2 deaths in a row (max 20), -2 after 3 survivals in a row
    (min 6). Creature: x1.25 after 2 kills in a row
    (max normal 400), /1.25 after 3 survivals in a row (min 1).
    A streak restarts after it has moved a value."""
    d = dict(d)
    d['p_died'], d['p_lived'] = (d['p_died'] + 1, 0) if player_died else (0, d['p_lived'] + 1)
    d['c_killed'], d['c_lived'] = (d['c_killed'] + 1, 0) if creature_killed else (0, d['c_lived'] + 1)
    if d['p_died'] >= 2:
        d['player_hp'], d['p_died'] = min(20, d['player_hp'] + 4), 0
    if d['p_lived'] >= 3:
        d['player_hp'], d['p_lived'] = max(6, d['player_hp'] - 2), 0
    if d['c_killed'] >= 2:
        d['creature_hp'], d['c_killed'] = round(min(CREATURE_HP, d['creature_hp'] * 1.25), 1), 0
    if d['c_lived'] >= 3:
        d['creature_hp'], d['c_lived'] = round(max(HUNT_HP_MIN, d['creature_hp'] / 1.25), 1), 0
    return d


def difficulty_path():
    """Worker 0 owns <out>/difficulty.json, other workers keep memory/worker-<n>/difficulty.json (as the prey memory)."""
    return OUT / 'difficulty.json' if WORKER == '0' else MEM_DIR / f'worker-{WORKER}' / 'difficulty.json'


def difficulty_load():
    """The saved hunt_back health, or the start values when the file is missing or does not match."""
    try:
        data = json.loads(difficulty_path().read_text())
        if set(data) == set(DIFF_START):
            return data
        print('difficulty.json keys do not match, starts from the defaults', flush=True)
    except (OSError, ValueError):
        pass
    return dict(DIFF_START)


def adapt(ep):
    """After one hunt_back episode: outside compare the next health is set and saved. Compare keeps one fixed health for both arms."""
    LAST_HUNT.update(used=ep.used, died=ep.dead, killed=ep.gone)
    if MODE != 'compare' and not ep.scored:
        DIFF.update(next_difficulty(DIFF, ep.dead, ep.gone))
        path = difficulty_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, DIFF)
    print(f'hunt_back: ran with player {ep.used["player"]} hp, creature {ep.used["creature"]} hp; player died {ep.dead}, '
          f'creature gone {ep.gone}; difficulty now {json.dumps(DIFF)}', flush=True)


def house_cells():
    return {(x, z) for x in range(-2, 3) for z in range(-10, -3)} - {(x, z) for x in range(-1, 2) for z in range(-9, -4)} - {(0, -4)}


HOME, PORCH, FIELD = (0, -7), (0, -2), (0, 5)  # cells: inside the house, outside the door, the field
FIELD_ROWS, CROP_X = (7, 9, 11), (-3, 0, 3)
JOBS = (((-4, -1), (4, -1)), ((-5, 1), (5, 1)), ((-4, 3), (4, 3)))  # night_base: ores beside the house, one pair per round
TORCHES = {(-1, -9), (1, -9), (-1, -5), (1, -5)}
ROUND_WALK, FARM_TICKS, BACK_TICKS, BACK_LOOK = 600, 900, 100, (0.5, Y + 1.6, 40.0)  # back turned: facing the field
PEEK_TICKS, JOB_TICKS, INSIDE_TICKS = 40, 700, 30
PEEK_LEFT, PEEK_RIGHT, WINDOW_LOOK = (-20.0, Y + 1.6, -2.0), (20.0, Y + 1.6, -2.0), (0.5, Y + 1.6, -30.0)
LONG_LIMITS = (4500, 6000, 10500, 12000)  # long_session: absolute ticks at the end of gather, home, mine, home (12000 = 10 minutes)


def door_cmds(open_):
    s = 'true' if open_ else 'false'
    return [f'setblock 0 101 -4 minecraft:oak_door[facing=north,half=lower,hinge=left,open={s}]',
            f'setblock 0 102 -4 minecraft:oak_door[facing=north,half=upper,hinge=left,open={s}]']


def house_layout(rng, kind, night):
    """A small house (door on the south side, roof) at the start. Night: time set to midnight, glass windows, torches,
    the door shut and the ores of JOBS beside it. Day: the door open and a field of wheat to the south."""
    cmds = ['fill -2 101 -10 2 104 -4 stone', 'fill -1 101 -9 1 103 -5 air'] + door_cmds(not night)
    jobs = {c for pair in JOBS for c in pair}
    if night:
        cmds += ['time set midnight', 'setblock -2 102 -7 minecraft:glass_pane', 'setblock 2 102 -7 minecraft:glass_pane',
                 'setblock 0 102 -10 minecraft:glass_pane'] + [f'setblock {x} 101 {z} minecraft:torch' for x, z in sorted(TORCHES)]
        cmds += ores([c for pair in JOBS for c in pair])
        walls = house_cells() | TORCHES | jobs
        visit = [PORCH] + [n for c in jobs for n in neighbours(c) if n not in walls]
    else:
        cmds += ['fill -4 100 6 4 100 12 farmland'] + [f'fill -3 101 {z} 3 101 {z} wheat[age=7]' for z in FIELD_ROWS]
        walls = house_cells()
        visit = [FIELD]
    lay = layout(cmds, [], all_cells() - walls, spawn_open(rng), reach=HOME, start=OPEN_START)
    return dict(lay, kind=kind, visit=visit)


def farm_base(ep):
    lay = house_layout(ep.rng, 'farm_base', night=False)
    check_route(lay, 'farm_base')
    pmem_fade('farm_base')
    ep.build(lay['start'], lay['spawn'], *lay['cmds'])
    lay['sight'] = Sightings('farm_base', lay['start'])
    ran = idle = 0
    finished = True
    for k in range(ep.rng.randint(2, 3)):  # each round: out to the field, one row of crops with its back turned, home
        ok_go, r1, _ = run_reach(ep, seg(lay, ep.ticks + ROUND_WALK, reach=FIELD))
        fin, r2, i2, _, _ = run_targets(ep, seg(lay, ep.ticks + FARM_TICKS, targets=[(x, FIELD_ROWS[k]) for x in CROP_X]))
        ep.stay(BACK_TICKS, look=BACK_LOOK)
        ok_home, r3, _ = run_reach(ep, seg(lay, ep.ticks + ROUND_WALK, reach=HOME))
        ran += r1 + r2 + r3
        idle += i2
        finished = finished and ok_go and fin and ok_home
    return prey_score(ep, 'farm_base', finished, ran, idle)


def night_base(ep):
    lay = house_layout(ep.rng, 'night_base', night=True)
    check_route(lay, 'night_base')
    pmem_fade('night_base')
    ep.build(lay['start'], lay['spawn'], *lay['cmds'])
    lay['sight'] = Sightings('night_base', lay['start'])
    ran = idle = 0
    finished = True
    try:
        for k in range(ep.rng.randint(2, 3)):  # each round: open the door, out, peek both sides, a small job, in, shut the door
            ep.world.run(*door_cmds(True))
            ok_out, r1, _ = run_reach(ep, seg(lay, ep.ticks + ROUND_WALK, reach=PORCH))
            ep.stay(PEEK_TICKS, look=PEEK_LEFT)
            ep.stay(PEEK_TICKS, look=PEEK_RIGHT)
            fin, r2, i2, _, _ = run_targets(ep, seg(lay, ep.ticks + JOB_TICKS, targets=list(JOBS[k])))
            ok_in, r3, _ = run_reach(ep, seg(lay, ep.ticks + ROUND_WALK, reach=HOME))
            ep.world.run(*door_cmds(False))
            ep.stay(INSIDE_TICKS, look=WINDOW_LOOK)
            ran += r1 + r2 + r3
            idle += i2
            finished = finished and ok_out and fin and ok_in
    finally:
        ep.world.run('time set noon')
    return prey_score(ep, 'night_base', finished, ran, idle)


def long_session(ep):
    """One 10-minute episode: gather three trees, home, mine three ores, home. Same house and field as farm_base."""
    base = house_layout(ep.rng, 'long_session', night=False)
    spots = ep.rng.sample([c for c in PREY_GRID if not (-4 <= c[0] <= 4 and c[1] >= 6)], 6)  # off the house and the field
    trees, ore = spots[:3], spots[3:]
    cmds = base['cmds'] + [c for x, z in trees for c in tree(x, z, 4)] + ores(ore)
    lay = dict(base, cmds=cmds, walk=base['walk'] - set(spots), targets=trees + ore, limit=LONG_LIMITS[-1])
    check_route(lay, 'long_session')
    pmem_fade('long_session')
    ep.build(lay['start'], lay['spawn'], *cmds)
    lay['sight'] = Sightings('long_session', lay['start'])
    fin_g, r1, i1, _, got = run_targets(ep, seg(lay, LONG_LIMITS[0], targets=trees))
    ok_h1, r2, _ = run_reach(ep, seg(lay, LONG_LIMITS[1], reach=HOME))
    fin_m, r3, i2, _, got2 = run_targets(ep, seg(lay, LONG_LIMITS[2], targets=ore))
    ok_h2, r4, _ = run_reach(ep, seg(lay, LONG_LIMITS[3], reach=HOME))
    print(f'long_session: gathered {got}/3, mined {got2}/3, home {ok_h1} then {ok_h2}', flush=True)
    return prey_score(ep, 'long_session', fin_g and fin_m and ok_h1 and ok_h2, r1 + r2 + r3 + r4, i1 + i2)


PREY_SCENES = ('farm_base', 'night_base', 'long_session', 'seek')  # prey-bot scenarios that are not layouts (death scores 0 for the prey)


def run_scenario(name, scenario, ep):
    """Runs one scenario. A death (Dead from Episode.step) ends it: the hunter side scores 1 (its hit), the prey side 0.
    Afterwards the player's and the creature's attributes and gear are reset, so nothing leaks into the next scenario."""
    player = name in PREY_LAYOUTS or name in PREY_SCENES or name == 'hunt_back'  # the others are hunter-side regressions
    ep.scored = SCORED and player
    if ep.scored:
        ep.heal = False
        PMEM.clear()  # frozen prey memory: every scored scenario starts without it
    try:
        score = scenario(ep)
    except Dead:
        ep.dead = True
        if name in PREY_LAYOUTS or name in PREY_SCENES:
            LAST_PREY[name] = 0.0
        score = 1.0
    finally:
        if ep.scored:
            LAST_PAIR[name] = [int(ep.done), int(not ep.dead)]
            ep.world.run('clear @s')
        ep.world.run(*PLAYER_RESET)
        where = ep.truth if ep.scored else ep.creature
        if name == 'hunt_back' and where is not None:
            ep.world.run(creature_cmds(where[0], where[2], CREATURE_HP)[0])
    if name == 'hunt_back' and ep.used is not None:
        adapt(ep)
    return score


SCENARIOS = {'flee': flee, 'parkour': parkour, 'mine': mine, 'tower': tower, 'stare': stare, 'back_turned': back_turned, 'spotted': spotted}
if PREY:
    SCENARIOS.update({k: prey(k) for k in PREY_LAYOUTS})
    SCENARIOS.update(hunt_back=hunt_back, farm_base=farm_base, night_base=night_base, seek=seek)
if LONG:
    SCENARIOS['long_session'] = long_session


# Jitter hook: when the running mod reports a jitter counter (goap jitter -> goapjitter=<n>), each evaluation's score is
# lowered by JITTER_PENALTY per counted event. Without the counter (older jar) nothing changes.
JITTER_PENALTY = .01
JITTER_ON = False
LAST_JITTER = 0.0
HOLDOUT = ('holdout-a', 'holdout-b')  # layouts for compare only; tuning seeds are 0-4, so these never reach a tuned row


def jitter_count(world):
    """Jitter events the mod has counted since its reset, or None when the running mod does not report them."""
    for m in ask(world, 'echo jitter', 'goapjitter=', ticks=20):
        if hit := re.search(r'goapjitter=(\d+)', m):
            return int(hit[1])
    return None


POSTURE_HOLD = 100  # ticks; flip allowance for the penalty (Posture holds: standing, sit, sleep 100; crawl 20; freeze none; run starts at once)
FLIP_PENALTY, ABORT_PENALTY = .005, .01  # per pose change beyond one per POSTURE_HOLD ticks, per climb dropped or switched before its commit time
POSTURE = {}  # scenario -> flips, aborts, ticks of the last evaluation, written to the row
LAST_PENALTY = 0.0


def posture_penalty(p):
    """Small penalty for pose changes beyond one per POSTURE_HOLD ticks, and for each climb started and then dropped or switched before its commit time."""
    return FLIP_PENALTY * max(0, p['flips'] - p['ticks'] // POSTURE_HOLD) + ABORT_PENALTY * p['aborts']


def evaluate(world, params, seed, scenarios=None):
    global LAST_JITTER, LAST_PENALTY
    for name, value in params.items():
        if 'goaptune=unknown' in ask(world, f'echo tune {name} {value}', 'goaptune='):
            raise RuntimeError(f'unknown knob {name}')
    scores = {}
    LAST_PREY.clear()
    LAST_HUNT.clear()
    POSTURE.clear()
    LAST_PAIR.clear()
    if SCORED:
        reset_predictor(world)  # frozen predictor: every evaluation starts from the seed state
    before = jitter_count(world) if JITTER_ON else None
    for name, scenario in (scenarios or SCENARIOS).items():
        if MEMORY_ON and not SCORED:  # scenarios share coordinates: places noticed in one must not apply to the next
            expect(world, 'echo memory forgetplaces', 'goapmemory=')
        n = next(EPISODES)
        if RECORD:
            expect(world, f'echo episode {name} {EPISODE_TAG}-{n}', 'goapepisode=ok')
        ep = Episode(world, random.Random(f'{seed}-{name}'))
        ep.trace = [] if RECORD_TRACE else None
        scores[name] = round(run_scenario(name, scenario, ep), 3)
        episode_done(ep, name, n)
        if not (ep.dead or ep.gone) and ep.probes < ep.ticks * .5:  # no probes once the player or the creature is gone
            raise RuntimeError(f'{name}: only {ep.probes} probes in {ep.ticks} ticks')
        POSTURE[name] = dict(flips=ep.flips, aborts=ep.aborts, ticks=ep.ticks)
    LAST_JITTER = 0.0
    after = jitter_count(world) if before is not None else None
    if after is not None:
        LAST_JITTER = JITTER_PENALTY * max(0, after - before)
    LAST_PENALTY = 0.0 if SCORED else LAST_JITTER + sum(posture_penalty(p) for p in POSTURE.values())
    return scores


def row_set():
    """The scenario set, prey bot and hunter memory a row was scored on; None for the default set without memory, so
    existing rows still count. Breeding and compare only use rows with the same set, so rows never mix."""
    base = f'prey-v{PREY_VERSION}:{",".join(SCENARIOS)}:bot={knob_hash(BOT)}' if PREY else None
    tag = mem_tag() + (f':scored-{GEAR}' if SCORED else '')  # scored rows never mix with healed or other-tier rows
    return f'{base or "default"}{tag}' if tag else base


def mem_tag():
    move = '' if (BOT_MOVE, AGENT) == ('tp', 'script') else f':{BOT_MOVE}-{AGENT}'  # tp script keeps the old labels
    return move + (f':mem-v{MEM_VERSION}' if MEMORY_ON else '')


def rows(pattern='results-*.jsonl'):
    out = []
    for path in OUT.glob(pattern):
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def ranked(rows_):
    """[(adjusted mean, row)] best first, one entry per knob set in each set. A row's adjusted score is its score minus the
    mean score of the rows with the same seed in the same set, so seeds with easy layouts do not favour a knob set."""
    seed_mean, groups = {}, {}
    for r in rows_:
        seed_mean.setdefault((r.get('set'), r.get('seed')), []).append(r['score'])
        groups.setdefault((r.get('set'), knob_hash(r['params'])), []).append(r)
    seed_mean = {k: sum(v) / len(v) for k, v in seed_mean.items()}
    # len + 2: a knob set measured once cannot outrank a well-measured one on one lucky run
    out = [(sum(r['score'] - seed_mean[(r.get('set'), r.get('seed'))] for r in g) / (len(g) + 2), g[0]) for g in groups.values()]
    return sorted(out, key=lambda t: t[0], reverse=True)


def breed(rng, done, seed):
    """(params, seed). 25%: re-run one of the top 3 knob sets on the seed it has the fewest rows on. Else crossover of two
    good parents plus 1 to 3 mutated knobs, on the given seed."""
    ranks = ranked(done)
    if rng.random() < .25:
        row = rng.choice(ranks[:3])[1]
        h = knob_hash(row['params'])
        taken = [r.get('seed') for r in done if knob_hash(r['params']) == h]
        return row['params'], min(range(5), key=lambda s: (taken.count(s), s))
    top = [r for _, r in ranks[:8]]
    a, b = rng.choice(top), rng.choice(top)
    child = {k: rng.choice((a, b))['params'].get(k, KNOBS[k][0]) for k in KNOBS}  # .get: rows from before a knob existed
    for k in rng.sample(list(KNOBS), rng.randint(1, 3)):
        _, low, high = KNOBS[k]
        child[k] = round(min(high, max(low, child[k] + rng.gauss(0, (high - low) * .2))), 3)
    return child, seed


def append(path, row):
    """One row per write, fsynced, so finished evaluations survive a crash."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(row) + '\n').encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def warmup(world):
    """Each scenario once with default knobs, then the mod's state goes to /out/predictor-state."""
    seed = world.seed
    done = time.time()
    scores = evaluate(world, {k: v[0] for k, v in KNOBS.items()}, 0)
    append(OUT / f'warmup-{WORKER}.jsonl', dict(scores=scores, worker=WORKER, seed=list(seed)))
    if MEMORY_ON:
        memory_save(world)
    if PREY:
        prey_memory_save()
    save_state(world, OUT / ('predictor-state-prey' if PREY else 'predictor-state'), done, seed)


def save_state(world, out, done, seed):
    """Waits for the mod to write what it learned after `done`, then copies the playerpredictor folder to out."""
    world.run('save-all flush')
    pdir = predictor_dir()
    # The mod writes its state on a 1200-tick timer, on disconnect and on server stop; save-all does not reach it.
    for _ in range(6000):
        newest = max((p.stat().st_mtime for p in (pdir / 'dimensions').rglob('*.json')), default=0)
        if newest > done:
            break
        world.run()
    else:
        raise RuntimeError('the predictor never wrote its state')
    out.mkdir(parents=True, exist_ok=True)
    for child in out.iterdir():  # /state may be this same folder, so clear its contents rather than the folder
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    shutil.copytree(pdir, out, dirs_exist_ok=True)
    rules, steps, trials = predictor_counts(out)
    if not (rules and steps and trials) or (seed[1] and steps <= seed[1]):
        raise RuntimeError(f'predictor state looks empty or did not grow: seed {seed}, now rules={rules} steps={steps} trials={trials}')
    players = sorted(p.name for p in (out / 'players').iterdir())
    print(json.dumps(dict(out=str(out), players=players, rules=rules, steps=steps, trials=trials, seed=seed)), flush=True)


def reset_predictor(world):
    """The same predictor state before every evaluation: the saved state when /state is mounted, else empty."""
    if STATE.is_dir():
        world.load_seed()
    else:
        world.run('playerpredictor reset')


def memory_file_path():
    """Worker 0 owns the shared hunter memory; other workers keep their own under memory/worker-<n>."""
    return MEM_DIR / 'echo-memory.json' if WORKER == '0' else MEM_DIR / f'worker-{WORKER}' / 'echo-memory.json'


def memory_reload(world):
    """Makes the mod hold the shared memory file as it is on disk (empty when there is none), so runs start alike."""
    src = memory_file_path()
    if src.is_file():
        shutil.copy2(src, world_dir() / 'echo-memory.json')
        expect(world, 'echo memory load', 'goapmemory=')
    else:
        expect(world, 'echo memory reset', 'goapmemory=')


def reload_memory(world):
    """Starts a comparison from the saved memories (hunter and prey), so every candidate or arm is scored alike."""
    if MEMORY_ON:
        memory_reload(world)
    if PREY:
        prey_memory_reload()


def memory_setup(world):
    """Turns hunter memory on when the running mod has the command; an older jar gets one line and runs without it."""
    if not MEMORY:
        return False
    if not any('goapmemory=' in m for m in ask(world, 'echo memory', 'goapmemory=', ticks=20)):
        print('mod has no goap memory command: hunter memory off', flush=True)
        return False
    src = memory_file_path()
    if WORKER == '0' and MODE != 'compare' and src.is_file():  # the previous shared memory, kept before this run can overwrite it
        (MEM_DIR / 'backups').mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, MEM_DIR / 'backups' / f'echo-memory-{time.strftime("%Y%m%d-%H%M%S")}.json')
    expect(world, 'echo memory on', 'goapmemory=on')
    memory_reload(world)
    print(f'hunter memory on: {"loaded " + str(src) if src.is_file() else "starts empty"}', flush=True)
    return True


def memory_save(world):
    """After a row: the mod writes its memory into the world folder, which is copied out atomically. Compare never saves."""
    expect(world, 'echo memory save', 'goapmemory=')
    if not (world_dir() / 'echo-memory.json').is_file():
        return
    dst = memory_file_path()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{dst.name}.{WORKER}.{os.getpid()}.tmp')
    shutil.copy2(world_dir() / 'echo-memory.json', tmp)
    os.replace(tmp, dst)


def compare(world):
    """Off vs on arm of the hunt model, same fixed knobs, same layouts and predictor state. Arm order flips every run."""
    if not (OUT / 'echo-hunt-model.json').is_file():
        raise RuntimeError('no /out/echo-hunt-model.json: the on arm would run without a model and the comparison would be meaningless')
    if KNOBS_SOURCE == 'best':
        ranks = ranked([r for r in rows() if r.get('set') == row_set()])
        if not ranks:
            raise RuntimeError('KNOBS_SOURCE=best: no rows in results-*.jsonl')
        knobs = {k: ranks[0][1]['params'].get(k, KNOBS[k][0]) for k in KNOBS}
    else:
        knobs = {k: v[0] for k, v in KNOBS.items()}
    for name, value in knobs.items():
        expect(world, f'echo tune {name} {value}', 'goaptune=ok')
    stamp = time.strftime('%Y%m%d-%H%M%S')
    log = OUT / f'compare-{stamp}.jsonl'
    weights = {'off': 0.0, 'on': MODEL_WEIGHT}
    results = []
    for run in range(RUNS):
        for arm in (('off', 'on') if run % 2 == 0 else ('on', 'off')):
            expect(world, f'echo tune modelWeight {weights[arm]}', 'goaptune=ok')
            reset_predictor(world)
            reload_memory(world)  # both arms start from the same saved memories; compare never saves them
            scores, status = {}, None
            for name, scenario in SCENARIOS.items():
                replies = expect(world, f'echo episode {name} compare-{stamp}-{run}-{arm}-{name}', 'goapepisode=')
                status = re.search(r'model=(\w+)', ' '.join(replies)).group(1)
                want = 'loaded' if arm == 'on' else 'none'
                if status != want:
                    raise RuntimeError(f'{arm} arm, run {run}, {name}: model={status}, expected {want}')
                ep = Episode(world, random.Random(f'{HOLDOUT[run % 2]}-{name}'))  # held-out layouts, same in both arms of a run
                scores[name] = round(run_scenario(name, scenario, ep), 3)
                if not (ep.dead or ep.gone) and ep.probes < ep.ticks * .5:
                    raise RuntimeError(f'{name}: only {ep.probes} probes in {ep.ticks} ticks')
            row = dict(stamp=stamp, run=run, arm=arm, model_weight=weights[arm], model=status, scores=scores, knobs=knobs,
                       difficulty=dict(DIFF), hunt=dict(LAST_HUNT), pair=dict(LAST_PAIR), gear=GEAR)  # DIFF is the same fixed value in both arms
            append(log, row)
            results.append(row)
            print(json.dumps({k: row[k] for k in ('run', 'arm', 'scores')}), flush=True)
    report(results)


def report(results):
    """Paired by run: the on-minus-off difference per scenario and overall, with a rough 95% interval. Higher score is better."""
    pairs = {}
    for r in results:
        pairs.setdefault(r['run'], {})[r['arm']] = r
    print(f'compare: {len(pairs)} runs per arm, higher score is better, rough 95% interval (normal approximation)')

    def line(label, pick):
        off = [pick(p['off']) for p in pairs.values()]
        on = [pick(p['on']) for p in pairs.values()]
        diffs = [b - a for a, b in zip(off, on)]
        mean_d = statistics.mean(diffs)
        half = 1.96 * (statistics.stdev(diffs) if len(diffs) > 1 else 0) / math.sqrt(len(diffs))
        lo, hi = mean_d - half, mean_d + half
        verdict = 'no clear difference' if lo <= 0 <= hi else ('on better' if mean_d > 0 else 'on worse')
        print(f'{label:<10} off {statistics.mean(off):7.3f}  on {statistics.mean(on):7.3f}  diff {mean_d:+7.3f}  '
              f'95% [{lo:+.3f}, {hi:+.3f}]  {verdict}', flush=True)

    for name in SCENARIOS:
        line(name, lambda r, n=name: r['scores'][n])
    line('overall', lambda r: statistics.mean(r['scores'].values()))


def knob_known(world, name, value):
    """False when the running mod does not know the knob (an older jar): such knobs and scenarios are left out, not failed."""
    replies = ask(world, f'echo tune {name} {value}', 'goaptune=')
    if not any('goaptune=' in m for m in replies):
        raise RuntimeError(f'no reply to goap tune {name}')
    return 'goaptune=unknown' not in replies


def knob_hash(knobs):
    """Short hash of a knob set: rows carry it, so scores of different bots or hunters are never compared."""
    return hashlib.sha1(json.dumps(sorted(knobs.items())).encode()).hexdigest()[:8]


def in_range(name, v):
    _, low, high = PREY_KNOBS[name]
    kind = int if isinstance(PREY_KNOBS[name][0], int) else (int, float)
    return isinstance(v, kind) and not isinstance(v, bool) and low <= v <= high


def clamp(name, x):
    _, low, high = PREY_KNOBS[name]
    x = min(high, max(low, x))
    return int(round(x)) if isinstance(PREY_KNOBS[name][0], int) else round(x, 3)


def read_saved():
    """(knobs, reason): the knobs in <out>/prey-best.json, or None with why they are not used (missing or broken)."""
    path = OUT / 'prey-best.json'
    if not path.exists():
        return None, 'no prey-best.json'
    try:
        knobs = json.loads(path.read_text())['knobs']
        if set(knobs) != set(PREY_KNOBS) or not all(in_range(k, v) for k, v in knobs.items()):
            raise ValueError('knobs missing or out of range')
        return knobs, 'saved'
    except Exception as e:
        return None, f'prey-best.json broken: {e}'


def load_bot():
    """Loads the saved prey bot, or keeps the defaults, and prints which bot is in use."""
    knobs, reason = read_saved()
    if knobs:
        set_bot(knobs)
    print(f'prey bot {knob_hash(BOT)} ({"saved" if knobs else "defaults, " + reason}): {json.dumps(BOT)}', flush=True)


def write_json_atomic(path, data):
    """Writes JSON to a temp file beside path, then replaces path in one step: a reader sees the old or the new file."""
    tmp = path.with_name(f'.{path.name}.{WORKER}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(tmp, path)


@contextlib.contextmanager
def file_lock(path):
    """Exclusive lock on path + '.lock' (O_EXCL). A lock older than 15 minutes is taken as left by a dead worker."""
    lock = path.with_name(path.name + '.lock')
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 900:
                    lock.unlink()
            except FileNotFoundError:
                pass
            time.sleep(1)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def best_hunter():
    """The hunter held fixed while the bot is tuned: the best hunter row scored against the saved bot, else the best row of
    any other bot (a starting point only), else the Tune defaults. Returns (params, where it came from)."""
    prey = [r for r in rows() if str(r.get('set') or '').startswith(f'prey-v{PREY_VERSION}:')]
    for pool, where in (([r for r in prey if r['set'] == row_set()], 'the saved bot'), (prey, 'another bot')):
        if pool:
            return ranked(pool)[0][1]['params'], where
    return {k: v[0] for k, v in KNOBS.items()}, 'Tune defaults'


def hunter_starts(current):
    """Up to 3 best hunter params from earlier sets (other bots), best first. A new set starts from them, re-scored there."""
    if not PREY:
        return []
    prefix = f'prey-v{PREY_VERSION}:'
    earlier = [r for r in rows() if str(r.get('set') or '').startswith(prefix) and r['set'] != current]
    out = []
    for _, r in ranked(earlier):
        if r['params'] not in out:
            out.append(r['params'])
    return out[:3]


def breed_bot(rng, done):
    """Crossover of two good bots plus mutation of a few knobs, the same method as breed on PREY_KNOBS."""
    top = sorted(done, key=lambda r: r['score'], reverse=True)[:8]
    a, b = rng.choice(top)['bot'], rng.choice(top)['bot']
    child = {k: rng.choice((a, b))[k] for k in PREY_KNOBS}
    for k in rng.sample(list(PREY_KNOBS), rng.randint(2, 5)):
        _, low, high = PREY_KNOBS[k]
        child[k] = clamp(k, child[k] + rng.gauss(0, (high - low) * .2))
    return child


PROMO_SEEDS = 3  # promotion re-scores the finalist and the saved bot on layout seeds 0 to PROMO_SEEDS-1


def tune_prey(world):
    """-TunePrey: the hunter is held fixed (best_hunter) and the bot's knobs are bred by mean prey score over the prey
    scenarios. Rows go to prey-results-<worker>.jsonl and never to results-*.jsonl. Then promote() decides on prey-best.json."""
    hunter, where = best_hunter()
    hunter_id = knob_hash(hunter)
    print(f'tune prey: hunter {hunter_id} fixed, from {where}; starting bot {knob_hash(BOT)}', flush=True)
    prey_only = {k: f for k, f in SCENARIOS.items() if k in PREY_LAYOUTS}
    log = OUT / f'prey-results-{WORKER}.jsonl'
    rng = random.Random(f'tune-{WORKER}-{time.time()}')
    end = time.time() + HOURS * 3600
    starts = [dict(BOT)] + ([dict(PREY_DEFAULTS)] if knob_hash(PREY_DEFAULTS) != knob_hash(BOT) else [])
    mine = 0
    while time.time() < end:
        pool = [r for r in prey_rows() if r['hunter'] == hunter_id]
        if mine < len(starts):
            bot = starts[mine]
        elif len(pool) < 8:
            bot = {k: clamp(k, rng.uniform(v[1], v[2])) for k, v in PREY_KNOBS.items()}
        else:
            bot = breed_bot(rng, pool)
        set_bot(bot)
        seed = mine % 5
        started = time.time()
        reload_memory(world)  # each candidate starts from the saved memories; tuning never saves them
        evaluate(world, hunter, seed, prey_only)
        row = dict(score=round(sum(LAST_PREY.values()) / len(LAST_PREY), 4), bot=dict(BOT), bot_id=knob_hash(BOT),
                   hunter=hunter_id, set=f'tune-prey-v{PREY_VERSION}:hunter={hunter_id}{mem_tag()}', seed=seed, worker=WORKER,
                   prey=dict(LAST_PREY), seconds=round(time.time() - started))
        append(log, row)
        print(json.dumps({k: row[k] for k in ('score', 'bot_id', 'prey', 'seconds')}), flush=True)
        mine += 1
    promote(world, hunter, hunter_id, prey_only)


def promote(world, hunter, hunter_id, prey_only):
    """Replaces <out>/prey-best.json with the best candidate of this hunter when it beats the saved bot on the same seeds.
    Both are re-scored on seeds 0 to PROMO_SEEDS-1 here. The write is under a lock, after re-reading the file, so
    workers finishing together cannot overwrite each other, and it is atomic; the old file is backed up first."""
    pool = [r for r in prey_rows() if r['hunter'] == hunter_id]
    if not pool:
        print('promote: no candidates yet, prey-best.json unchanged', flush=True)
        return
    best = max(pool, key=lambda r: r['score'])['bot']
    current = read_saved()[0] or dict(PREY_DEFAULTS)
    if knob_hash(best) == knob_hash(current):
        print(f'promote: best candidate is the saved bot {knob_hash(current)}, unchanged', flush=True)
        return

    def mean_on_seeds(knobs):
        scores = []
        for seed in range(PROMO_SEEDS):
            set_bot(knobs)
            reload_memory(world)
            evaluate(world, hunter, seed, prey_only)
            scores.append(sum(LAST_PREY.values()) / len(LAST_PREY))
        return round(statistics.mean(scores), 4)

    cand, base = mean_on_seeds(best), mean_on_seeds(current)
    print(f'promote: candidate {knob_hash(best)} {cand} vs saved {knob_hash(current)} {base} on seeds 0-{PROMO_SEEDS - 1}', flush=True)
    if cand <= base:
        print('promote: saved bot kept', flush=True)
        return
    path = OUT / 'prey-best.json'
    with file_lock(path):
        now = read_saved()[0] or dict(PREY_DEFAULTS)
        if knob_hash(now) != knob_hash(current):
            print('promote: prey-best.json changed meanwhile (another worker); not replaced, re-run -TunePrey', flush=True)
            return
        if path.exists():
            backups = OUT / 'prey-best-backups'
            backups.mkdir(exist_ok=True)
            shutil.copy2(path, backups / f'prey-best-{time.strftime("%Y%m%d-%H%M%S")}-{WORKER}.json')
        write_json_atomic(path, dict(knobs=best, hunter=hunter, score=cand, replaces=knob_hash(current),
                                     replaces_score=base, seeds=list(range(PROMO_SEEDS)), worker=WORKER,
                                     saved=time.strftime('%Y-%m-%d %H:%M:%S')))
    print(f'promote: prey-best.json now holds bot {knob_hash(best)}', flush=True)


def prey_rows():
    return rows('prey-results-*.jsonl')


def main():
    global KNOBS, SCENARIOS, JITTER_ON, MEMORY_ON
    world = World()
    KNOBS = {k: v for k, v in KNOBS.items() if knob_known(world, k, v[0])}
    JITTER_ON = jitter_count(world) is not None
    if JITTER_ON:
        print('mod reports jitter counters: scores get a penalty per jitter event', flush=True)
    if 'lostTicks' not in KNOBS:  # the spotted scenario needs the vanish rule's knob, so an older jar skips it
        print('mod has no lostTicks: spotted scenario skipped, knobs without it only', flush=True)
        SCENARIOS = {k: f for k, f in SCENARIOS.items() if k != 'spotted'}
    expect(world, f'echo tune explore {0 if MODE == "compare" else EXPLORE}', 'goaptune=ok')
    expect(world, f'echo tune modelWeight {MODEL_WEIGHT}', 'goaptune=ok')
    MEMORY_ON = memory_setup(world)
    if SCORED and TUNE:
        raise RuntimeError('SCORED=1 freezes the bot knobs: no prey tuning')
    if MODE == 'control':
        return control(world)
    if PREY:
        if not SCORED:
            load_bot()
            prey_memory_reload()
        DIFF.update(difficulty_load())  # hunt_back's saved health (fixed for the whole compare)
        print(f'prey agent on: scenarios {list(SCENARIOS)}, predictor state folder predictor-state-prey', flush=True)
    if MODEL_WEIGHT and MODE != 'compare':
        print('modelWeight set: the mod loads echo-hunt-model.json from its config dir; without that file the weight does nothing', flush=True)
    if RECORD:
        (OUT / 'records').mkdir(parents=True, exist_ok=True)
        expect(world, f'echo record {OUT / "records" / f"hunt-{WORKER}.jsonl"}', 'goaprec=ok')
    if TUNE:
        return tune_prey(world)
    if MODE == 'warmup':
        return warmup(world)
    if MODE == 'compare':
        return compare(world)
    log = OUT / f'results-{WORKER}.jsonl'
    rng = random.Random(f'{WORKER}-{time.time()}')
    end = time.time() + HOURS * 3600
    default = {k: v[0] for k, v in KNOBS.items()}
    starts = hunter_starts(row_set())  # a new set starts from the best hunters of earlier sets, re-scored in this set
    while time.time() < end:
        done = [r for r in rows() if r.get('set') == row_set()]
        mine_count = sum(1 for r in done if r.get('worker') == WORKER)
        seed = mine_count % 5  # layouts are shared by seed, so candidates are compared on the same jitter
        if mine_count < len(starts):
            params = starts[mine_count]
        elif mine_count == 0:
            params = default if WORKER == '0' else {k: round(rng.uniform(v[1], v[2]), 3) for k, v in KNOBS.items()}
        elif len(done) < 8:
            params = {k: round(rng.uniform(v[1], v[2]), 3) for k, v in KNOBS.items()}
        else:
            params, seed = breed(rng, done, seed)
        started = time.time()
        scores = evaluate(world, params, seed)
        row = dict(score=round(sum(scores.values()) / len(scores) - LAST_PENALTY, 4), scores=scores, params=params,
                   seed=seed, seconds=round(time.time() - started), worker=WORKER, default=params == default,
                   set=row_set(), prey_version=PREY_VERSION if PREY else None, prey=dict(LAST_PREY), jitter=LAST_JITTER,
                   posture=dict(POSTURE), penalty=round(LAST_PENALTY, 4), difficulty=dict(DIFF), hunt=dict(LAST_HUNT),
                   scored=SCORED, gear=GEAR if SCORED else None, pair=dict(LAST_PAIR))
        append(log, row)
        if MEMORY_ON:
            memory_save(world)
        if PREY and not SCORED:
            prey_memory_save()
        print(json.dumps({k: row[k] for k in ('score', 'scores', 'seconds')}), flush=True)
    keep_predictor(world)


def control(world):
    """Positive control (D8): a scripted left click must lower the creature's health and then kill it. After that one short
    scored hunt_back shows the creature acting. Prints CONTROL {json}; fails when the hit or the kill does not register."""
    global HUNT_TICKS
    ep = Episode(world, random.Random('control'))
    ep.scored, ep.heal = True, False
    ep.build((0.5, 0.5), (0.5, 3.0))
    sel = '@e[type=last_native:organism,limit=1]'

    def health():
        """The creature's health as the client sees it (its NBT has none to query); None when it is gone."""
        for _ in range(3):
            obs = world.run()
        near = obs.surrounding_entities[64].entities if 64 in obs.surrounding_entities else []
        return next((round(e.health, 2) for e in near if 'organism' in e.translation_key), None)

    def strike():
        """Puts the player 2 blocks from the creature (test harness, not the player's senses) and clicks until its health drops."""
        before = health()
        for i in range(300):
            p = ep.truth
            if p is not None:
                ep.pos, ep.look = (p[0], Y, p[2] - 2.0), (p[0], p[1] + 1.0, p[2])
            obs = world.run(ep.tp(), 'echo probe', attack=i % 14 == 7, move={'hotbar.2': True} if i < 5 else None)  # draws the sword
            for m in obs.chat_messages:
                if m.message.startswith('goapprobe=') and m.message != 'goapprobe=none':
                    f = m.message.removeprefix('goapprobe=').split()
                    ep.truth = (float(f[0]), float(f[1]), float(f[2]))
            if i % 14 == 12:
                now = health()
                if before is not None and (now is None or now < before):
                    return before, now
        return before, health()

    ep.step()
    before, after = strike()
    hit = before is not None and (after is None or after < before)
    world.run(f'data merge entity {sel} {{Health:1f}}')
    low, left = strike()
    killed = low is not None and (left is None or left <= 0)
    print('CONTROL ' + json.dumps(dict(health_before=before, health_after_hit=after, hit=hit, health_before_kill=low,
                                       health_after_kill=left, kill=killed)), flush=True)
    world.run('kill @e[type=last_native:organism]', *PLAYER_RESET, 'clear @s')
    if not (hit and killed) or 'hunt_back' not in SCENARIOS:
        if not (hit and killed):
            raise RuntimeError('positive control failed: scripted hit or kill did not register')
        return
    HUNT_TICKS = int(os.environ.get('CONTROL_TICKS', '300'))
    ep = Episode(world, random.Random('control-hunt'))
    track, step = [], ep.step

    def traced(attack=False):
        step(attack)
        if ep.truth:
            track.append(ep.truth)

    ep.step = traced
    score = run_scenario('hunt_back', hunt_back, ep)
    moved = sum(math.dist(a, b) for a, b in zip(track, track[1:]))
    print('CONTROL_HUNT ' + json.dumps(dict(score=score, pair=LAST_PAIR.get('hunt_back'), ticks=ep.ticks, hits=ep.hits,
                                            creature_path_blocks=round(moved, 1), apples_eaten=APPLES - ep.apples, player_hits_taken=ep.hits, modes=dict(ep.modes), goals=dict(ep.goals))), flush=True)


def keep_predictor(world):
    """After training, keep what the predictor learned. Worker 0 of a prey run updates predictor-state-prey (old copy
    backed up); every other case writes beside it, so the user's trained predictor-state is never overwritten."""
    if PREY and WORKER == '0':
        out = OUT / 'predictor-state-prey'
        if out.is_dir():
            shutil.copytree(out, OUT / 'predictor-state-prey-backups' / f'before-train-{int(time.time())}')
    else:
        name = 'predictor-state-prey' if PREY else 'predictor-state'
        out = OUT / f'{name}-after-train' / f'worker-{WORKER}'
    save_state(world, out, time.time(), world.seed)


try:
    main()
except Exception:
    traceback.print_exc()
    raise SystemExit(1)
