"""GOAP player bot for a normal CraftGround 1.21 world (seed 731, WorldType.DEFAULT).

The bot gets a goal (wood | wander | goto | mixed) and does as much of it as it can in a fixed game time, with the
monster hunting it; runs are ranked by that score. A death costs time, not the score. Its planner is the mod's `goap npc` command
(lastnative.goap.NpcGoap). It only knows what `goap see` reported. No teleporting during an episode (only to the start
spot), no break/place commands for the bot.

  python bot.py run --goal wood|wander|goto|mixed --site NAME [--split train|heldout] [--move path|table|catboost]
                    [--limit seconds] [--no-monster] [--seed N]
  python bot.py rank
  python bot.py sites [--biomes plains,forest,dark_forest,windswept_hills]

Container: /echo is read-only, so write sites.json to $BOT_OUT (default /out) and copy it back.
"""
import argparse, json, math, os, random, re, sys, time, types
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('BOT_OUT', '/out'))
ROOT, PORT, SEED = '/opt/craftground', 8123, '731'
GOTO_REACH = 2.0
STALL_TICKS, STALL_BLOCKS = 600, 4.0  # no log, no point and no real movement for this long = stuck
TURN_MAX, REPLAN_TICKS, LOOK_AHEAD, MOVER_WINDOW, MOVER_AHEAD = 40.0, 60, 2, 10, 8
COST_ORDER = ('look', 'explore', 'approach', 'chop', 'pickup', 'pick_place', 'travel')
DEFAULT_COSTS = dict(look=1.0, explore=2.0, approach=1.0, chop=1.0, pickup=1.0, pick_place=1.0, travel=1.0)
LIMIT_S = 600  # game seconds (20 ticks each) per run
MIXED_S = 120  # mixed: game seconds per goal before the next one
BIOMES = {'plains': 'minecraft:plains', 'forest': 'minecraft:forest', 'dark_forest': 'minecraft:dark_forest',
          'windswept_hills': 'minecraft:windswept_hills'}
ORIGINS = [(0, 0), (1000, 0), (0, 1000), (-1000, 0), (0, -1000), (1000, 1000)]
SPOT_OFFSETS = [(0, 0), (16, 0), (-16, 0), (0, 16), (0, -16), (16, 16), (-16, -16), (16, -16), (-16, 16)]
STEP = ((1, 0), (-1, 0), (0, 1), (0, -1))  # same as train.STEP


class Any:  # stands in for the walk set: train.search checks `n in walk`, Map.neighbours already filters
    def __contains__(self, x):
        return True


ANY = Any()


def wrap(a):
    return (a + 180) % 360 - 180


def clamp(v, m):
    return max(-m, min(m, v))


def cell(x, z):
    return (math.floor(x), math.floor(z))


def hit3(lg):
    return (lg[0] + .5, lg[1] + .5, lg[2] + .5)


def aim_angles(eye, p):
    dx, dy, dz = p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]
    return wrap(math.degrees(math.atan2(-dx, dz))), -math.degrees(math.atan2(dy, math.hypot(dx, dz)))


def in_view(eye, yaw, pitch, p, reach=22.0):
    """Rough version of the mod's cone: +-50 yaw, +-40 pitch, 22 blocks. Used to drop remembered logs that are gone."""
    dx, dy, dz = p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]
    if math.sqrt(dx * dx + dy * dy + dz * dz) > reach:
        return False
    ay, ap = aim_angles(eye, p)
    return abs(wrap(ay - yaw)) <= 50 and abs(ap - pitch) <= 40


def is_log(key):
    return key.endswith('_log') or key.endswith('_wood')


def join_see(msgs):
    """Chat cuts the goap see reply into ~64-char chunks in one burst: header last, body chunks in reverse arrival
    order, each with a leading space. Returns the joined reply, or None when no start makes a valid reply."""
    hs = [i for i, m in enumerate(msgs) if 'goapsee=' in m]
    if not hs:
        return None
    h = hs[-1]
    body = msgs[:h]
    for k in range(len(body) + 1):  # skip older chat before the burst
        s = msgs[h] + ''.join(m.lstrip(' ') for m in reversed(body[k:]))
        if SEE_RE.fullmatch(s):
            return s
    return None


SEE_RE = re.compile(r'goapsee=-?\d+,-?\d+;(?:-?\d+[wl]?,){1088}-?\d+[wl]?;'
                    r'(?:-?\d+,-?\d+,-?\d+,[A-Z](?:\|-?\d+,-?\d+,-?\d+,[A-Z])*)?')


def parse_see(line):
    """'goapsee=X0,Z0;H;B' -> (x0, z0, heights, logs). heights: 1089 (feet y, 'w'|'l'|'') in rows of 33 (z outer, x inner).
    Raises when the reply is cut, so a truncated chat line is reported, not used."""
    body = line.split('goapsee=', 1)[1]
    origin, hs, bs = body.split(';', 2)
    x0, z0 = (int(v) for v in origin.split(','))
    cells = hs.split(',')
    if len(cells) != 1089:
        raise ValueError(f'echo see: {len(cells)} heights, want 1089 (reply cut?)')
    heights = []
    for c in cells:
        liq = c[-1] if c[-1] in 'wl' else ''
        heights.append((int(c[:-1] if liq else c), liq))
    logs = []
    for e in bs.split('|'):
        if e:
            x, y, z, k = e.split(',')
            if k == 'L':
                logs.append((int(x), int(y), int(z)))
    return x0, z0, heights, logs


def parse_plan(line):
    body = line.split('goapnpc=', 1)[1]
    if body == 'error':
        raise RuntimeError(f'echo npc refused: {line}')
    return [a for a in body.split(',') if a]


DEATH_RE = re.compile(r'death\.|slain|was (killed|shot|blown|pricked|squashed|burnt|burned|struck|doomed|impaled|poked)|'
                      r'drowned|suffocated|fell |hit the ground|lava|flames|starved|withered|died|blew up')


class Died(Exception):
    pass


class Map:
    """Ground heights from goap see, plus remembered logs. Step rule: up at most 1, down at most 3, no water, lava or trunk."""

    def __init__(self):
        self.h, self.logs = {}, set()
        self.here = None  # (cell, feet y) of the player

    def stand(self, c, y):
        """The heights are the highest block per column, so under a branch or a half chopped trunk the player's own
        square reads as high above them and no step from it is allowed. Their feet are the real floor there."""
        self.here = (c, math.floor(y + .01))
        self._floor()

    def _floor(self):
        if self.here:
            c, y = self.here
            v = self.h.get(c)
            if v is not None and y < v[0] and not v[1]:
                self.h[c] = (y, '')

    def merge(self, x0, z0, heights, logs, eye, yaw, pitch):
        for i, v in enumerate(heights):
            self.h[(x0 + i % 33, z0 + i // 33)] = v
        seen = set(logs)
        for lg in [l for l in self.logs if l not in seen and in_view(eye, yaw, pitch, hit3(l))]:
            self.logs.discard(lg)  # in the view cone and not listed any more: gone
        self.logs |= seen
        self._floor()

    def drop_between(self, a, b, y):
        """Does the straight line a -> b (x, z) cross lava or a drop of more than 3 below feet height y?"""
        n = int(math.dist(a, b) / .2) + 1
        for k in range(n + 1):
            v = self.h.get(cell(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
            if v is not None and (v[1] == 'l' or (not v[1] and v[0] < y - 3.5)):
                return True
        return False

    def walkable(self, c):
        v = self.h.get(c)
        return v is not None and not v[1] and (c[0], v[0] - 1, c[1]) not in self.logs

    def neighbours(self, c):  # replaces train.neighbours inside the loaded train module, so train.search uses this rule
        v = self.h.get(c)
        if v is None:
            return []
        out = []
        for dx, dz in STEP:
            n = (c[0] + dx, c[1] + dz)
            if self.walkable(n) and self.h[n][0] - v[0] <= 1 and v[0] - self.h[n][0] <= 3:
                out.append(n)
        return out


def load_train():
    """train.py has no __main__ guard: exec everything above its entry point, as test_memory.py does. Gives search/path_to."""
    path = HERE / 'train.py'
    src = path.read_text(encoding='utf8')
    src = src[:src.rindex('try:\n    main()')]
    mod = types.ModuleType('train_under_test')
    mod.__file__ = str(path)
    exec(compile(src, str(path), 'exec'), mod.__dict__)
    return mod


def load_costs(path):
    costs = dict(DEFAULT_COSTS)
    if path:
        costs.update(json.loads(Path(path).read_text()))
    return costs


class Bot:
    def __init__(self, costs, seed=0, move='path', mover_dir=None, log=None, brain='goap'):
        self.t = load_train()
        self.costs, self.rng = costs, random.Random(seed)
        self.map = Map()
        self.t.neighbours = lambda c: self.map.neighbours(c)  # train.search now walks the bot's known map
        self.mover = None
        if move in ('table', 'catboost'):
            sys.path.insert(0, str(mover_dir))
            import move_model  # lazy: path mode needs no catboost
            cls = move_model.TableMover if move == 'table' else move_model.Mover
            self.mover = cls(Path(mover_dir) / 'move_model', random.Random(seed))
        self.move_name = move
        self.inbox, self.ticks, self.obs = [], 0, None
        self.visits, self.last_cell = Counter(), None
        self.logs_ok = []  # chopped logs (for the record)
        self.bad, self.bad_targets = set(), set()
        self.drop, self.target, self.tries = None, None, 0
        self.places, self.done_pts, self.points = [], 0, []
        self.force, self.last_see = None, -999
        self.mover_ticks = self.override_ticks = 0
        self.log = log or (lambda s: print(s, flush=True))
        self.brain, self.failed_actions = brain, 0
        self.focus, self.tree_fails, self.trees_dropped = None, 0, 0
        self.watch_death, self.banked, self.caught, self.unstuck, self.first_catch = False, 0, 0, 0, None
        self.areas, self.points_done = set(), 0
        self.gaps, self.probed = [], 0  # monster distance samples
        self.deaths = []  # what the game said and where the creature was, per death
        self.anchor = None  # (logs, points, x, z, tick) of the last progress

    # ---- env -------------------------------------------------------------------------------
    def connect(self):
        import craftground
        from craftground.initial_environment_config import InitialEnvironmentConfig, WorldType
        from craftground.environment.action_space import ActionSpaceVersion, no_op_v2
        cfg = InitialEnvironmentConfig(image_width=64, image_height=64, seed=SEED, world_type=WorldType.DEFAULT,
                                       generate_structures=False, surrounding_entity_distances=[64],
                                       initial_extra_commands=['gamerule doMobSpawning false'])
        self.t.seed_predictor()  # removes any old world
        self.env = craftground.make(cfg, env_path=ROOT, mc_version='1.21', port=PORT,
                                    action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN)
        self.no_op = no_op_v2
        self.env.reset()
        self.tick()

    def tick(self, move=None, attack=False, cmds=()):
        a = self.no_op()
        if move:
            a.update(move)
        if attack:
            a['attack'] = 1
        if cmds:
            self.env.add_commands(list(cmds))
        self.obs = self.env.step(a)[0]['full']
        self.ticks += 1
        self.inbox += [m.message for m in self.obs.chat_messages]
        c = cell(self.obs.x, self.obs.z)
        self.map.stand(c, self.obs.y)
        if c != self.last_cell:
            self.visits[(c[0] // 8, c[1] // 8)] += 1
            self.last_cell = c
        if self.watch_death:
            self.areas.add((c[0] // 8, c[1] // 8))
            for m in self.inbox[self.probed:]:
                hit = re.search(r'goapprobe=(-?[\d.]+) (-?[\d.]+) (-?[\d.]+)', m)
                if hit:
                    self.gaps.append(math.dist((float(hit[1]), float(hit[3])), (self.obs.x, self.obs.z)))
            self.probed = len(self.inbox)
            if self.ticks % 100 == 0:  # every 5 s: where is the creature? (reply arrives a few ticks later)
                self.env.add_commands(['echo probe'])
            if self.obs.health <= 0:
                self.watch_death = False
                self.note_death()
                raise Died()
        return self.obs

    def note_death(self):
        """"caught" counts any death, so record the game's own death message and how far away the creature was."""
        pos, start = self.pos(), max(0, len(self.inbox) - 10)  # the message may have arrived just before this tick
        self.env.add_commands(['echo probe'])
        creature = None
        for _ in range(20):
            self.tick()
        for m in self.inbox[start:]:
            hit = re.search(r'goapprobe=(-?[\d.]+) (-?[\d.]+) (-?[\d.]+)', m)
            if hit:  # the last reply is the one we just asked for
                creature = round(math.dist((float(hit[1]), float(hit[2]), float(hit[3])), pos), 1)
        said = [m for m in self.inbox[start:] if DEATH_RE.search(m)]
        self.deaths.append(dict(message=said[-1] if said else None, creature_blocks=creature,
                                pos=[round(v, 1) for v in pos]))
        self.log(f'death: {self.deaths[-1]}')

    def ask(self, command, pred, ticks=150, **kw):
        """Sends one command, steps until a chat line satisfies pred, returns that line (raises after ticks)."""
        start = len(self.inbox)
        self.tick(cmds=[command], **kw)
        for _ in range(ticks + 1):
            for m in self.inbox[start:]:
                if pred(m):
                    return m
            if _ < ticks:
                self.tick(**kw)
        raise RuntimeError(f'{command!r}: no reply in {ticks} ticks; chat={self.inbox[start:][-4:]}')

    def pos(self):
        return (self.obs.x, self.obs.y, self.obs.z)

    def eye(self):
        return (self.obs.x, self.obs.y + 1.62, self.obs.z)

    def see(self, move=None):
        start = len(self.inbox)
        self.ask('echo see', lambda m: 'goapsee=' in m, move=move)
        msgs = self.inbox[start:]
        if not getattr(self, 'see_dumped', False):  # first reply: keep the raw chat for checking truncation
            self.see_dumped = True
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / 'see-raw.txt').write_text('\n'.join(f'{len(m)} {m!r}' for m in msgs), encoding='utf8')
        line = join_see(msgs)
        if line is None:
            raise RuntimeError(f'echo see: {len(msgs)} chat lines did not join to a full reply')
        x0, z0, heights, logs = parse_see(line)
        self.map.merge(x0, z0, heights, logs, self.eye(), self.obs.yaw, self.obs.pitch)
        self.last_see = self.ticks
        return logs

    def aim(self, yaw, pitch=None, max_ticks=80):
        """Turns the view to (yaw, pitch) with the observed view as feedback (it lags ~3 ticks, so the gain is low)."""
        settled = 0
        for _ in range(max_ticks):
            o = self.obs
            ey = wrap(yaw - o.yaw)
            ep = 0.0 if pitch is None else pitch - o.pitch
            if abs(ey) < 1.0 and abs(ep) < 1.0:
                settled += 1
                if settled >= 3:
                    return True
            else:
                settled = 0
            self.tick(move=dict(camera_yaw=clamp(ey * .5, TURN_MAX), camera_pitch=clamp(ep * .5, TURN_MAX)))
        return False

    # ---- memory helpers ---------------------------------------------------------------------
    def inv_logs(self):
        return sum(it.count for it in self.obs.inventory if is_log(it.translation_key))

    def hits(self, eye, lg):
        return math.dist(eye, hit3(lg)) <= 4.0

    def nearest_hit(self, eye):
        ok = [l for l in self.map.logs if l not in self.bad and self.in_focus(l) and self.hits(eye, l)]
        near = min(ok, key=lambda l: math.dist(eye, hit3(l)), default=None)
        if near is None:
            return None
        return min((l for l in ok if l[0] == near[0] and l[2] == near[2]), key=lambda l: l[1])  # lowest of its trunk

    def live_logs(self):
        eye = self.eye()
        return [l for l in self.map.logs if l not in self.bad and self.in_focus(l) and math.dist(eye, hit3(l)) <= 40]

    def in_focus(self, lg):
        """HTN commits to one tree (trunk column + 2 for branches); plain GOAP has no focus."""
        return self.focus is None or (abs(lg[0] - self.focus[0]) <= 2 and abs(lg[2] - self.focus[1]) <= 2)

    def at_target(self):
        return self.target is not None and math.dist((self.obs.x, self.obs.z), center(self.target)) <= GOTO_REACH

    # ---- planner facts and goal ---------------------------------------------------------------
    def facts(self):
        return (bool(self.live_logs()), self.nearest_hit(self.eye()) is not None, self.drop is not None,
                False, self.target is not None, self.at_target())  # never "enough": a run collects until its time ends

    def plan(self, goal, facts):
        f = ''.join('1' if b else '0' for b in facts)
        costs = ','.join(str(self.costs[k]) for k in COST_ORDER)
        line = self.ask(f'echo npc {goal} {f} {costs};{self.situation()}', lambda m: 'goapnpc=' in m, ticks=40)
        return parse_plan(line)

    def situation(self, fails=0):
        """Six numbers MOA learns from: known logs, nearest log distance and height, fails in a row, health, mapped size."""
        eye, logs = self.eye(), self.live_logs()
        near = min(logs, key=lambda l: math.dist(eye, hit3(l)), default=None)
        x = (min(len(logs), 50), math.dist(eye, hit3(near)) if near else 99, hit3(near)[1] - eye[1] if near else 0,
             min(fails, 25), self.obs.health, len(self.map.h) / 1000)
        return ','.join(f'{v:.2f}' for v in x)

    def learn(self, act, worked, situation):
        """Tells the mod's MOA learner whether this action worked."""
        self.ask(f'echo npclearn {act} {int(worked)} {situation}', lambda m: 'goapmoa=' in m, ticks=40)

    def ticks_game(self):
        return (self.ticks - self.start_ticks) / 20.0

    def arrive(self, goal):
        if goal == 'wander':
            self.places = (self.places + [cell(self.obs.x, self.obs.z)])[-12:]  # recent only: long runs may revisit
        else:
            self.done_pts += 1
            self.points_done += 1
        self.target, self.tries = None, 0

    # ---- actions ----------------------------------------------------------------------------
    def look(self):
        base = self.obs.yaw
        for k in range(4):  # 4 headings x ~60 degree cone covers the circle
            self.aim(base + 90 * k, 0.0)
            self.see()

    def follow(self, goal_fn, limit=900):
        """Walks the known map to the first cell where goal_fn holds (train.search over Map). Returns ok|none|stuck|timeout.
        path mode steers straight at the path cell LOOK_AHEAD ahead. table/catboost take the mover's command every
        MOVER_WINDOW ticks, and path steering takes over (override) when off the path, stuck, or next to water or a drop."""
        path, idx_of, replan, last_wp, best, since = None, {}, -1, None, 1e9, 0
        window, t0 = [], self.ticks
        for _ in range(limit):
            o = self.obs
            c = cell(o.x, o.z)
            if goal_fn(c):
                return 'ok'
            if path is None or self.ticks >= replan or c not in idx_of:
                prev, found = self.t.search(c, ANY, goal=goal_fn)
                if found is None:
                    return 'none'
                path = self.t.path_to(prev, found)
                idx_of, replan = {p: i for i, p in enumerate(path)}, self.ticks + REPLAN_TICKS
            i = idx_of[c]
            wp = path[min(i + LOOK_AHEAD, len(path) - 1)]
            if self.map.drop_between((o.x, o.z), center(wp), o.y):
                wp = path[min(i + 1, len(path) - 1)]  # aiming further would cut the corner over the edge
            tx, tz = self.t.center(wp)
            ty = self.map.h.get(wp, (o.y, ''))[0]
            dx, dz = tx - o.x, tz - o.z
            if wp != last_wp:
                last_wp, best, since = wp, 1e9, 0
            d = math.hypot(dx, dz)
            since = 0 if d < best - .05 else since + 1
            best = min(best, d)
            if since > 40:
                return 'stuck'
            if self.ticks % 40 == 39:  # keep the map current while walking
                self.see(); replan = 0; continue
            cy = wrap(math.degrees(math.atan2(-dx, dz)) - o.yaw)
            path_move = dict(forward=abs(cy) < 70, camera_yaw=clamp(cy * .6, TURN_MAX),
                             jump=bool(ty > o.y + .5 and o.is_on_ground) or self.swimming(o))
            if self.mover is None:
                self.tick(move=path_move)
                continue
            if not window:
                # aim the mover well ahead: in the recordings a point 2 blocks away means the player was dawdling
                far = path[min(i + MOVER_AHEAD, len(path) - 1)]
                fx, fz = center(far)[0] - o.x, center(far)[1] - o.z
                bearing = wrap(math.degrees(math.atan2(-fx, fz)) - o.yaw)
                out = self.mover.step(bearing, math.hypot(fx, fz), self.map.h.get(far, (o.y, ''))[0] - o.y, o.pitch)
                one = dict(forward=out['forward'] > 0, back=out['forward'] < 0, left=out['strafe'] < 0,
                           right=out['strafe'] > 0, jump=out['jump'], sprint=out['sprint'], sneak=out['sneak'],
                           camera_yaw=out['dyaw'] / MOVER_WINDOW, camera_pitch=out['dpitch'] / MOVER_WINDOW)
                window = [one] * MOVER_WINDOW
            off = self.seg_dist((o.x, o.z), path[i], path[min(i + 1, len(path) - 1)]) > 2.0
            drop = ty < o.y - 3 or self.map.h.get(wp, (0, ''))[1] != ''
            if window and not (off or since > 20 or drop or self.unsafe(o, window[0])):
                self.mover_ticks += 1  # only ticks the mover really drove
                self.tick(move=window.pop(0))
            else:
                window = []
                self.override_ticks += 1
                self.tick(move=path_move)
        return 'timeout'

    def swimming(self, o):
        v = self.map.h.get(cell(o.x, o.z))
        return v is not None and v[1] == 'w' and o.y < v[0] - .2

    def unsafe(self, o, keys):
        """Would these keys carry the player into water, lava, unknown ground or a drop within ~2 blocks?"""
        f, s = int(keys['forward']) - int(keys['back']), int(keys['right']) - int(keys['left'])
        if not (f or s):
            return False
        a = math.radians(o.yaw + math.degrees(math.atan2(s, f)))
        for d in (.8, 1.6):
            v = self.map.h.get(cell(o.x - math.sin(a) * d, o.z + math.cos(a) * d))
            if v is None or v[1] or v[0] < o.y - 2:
                return True
        return False

    @staticmethod
    def seg_dist(p, a, b):
        ax, az = center(a)
        bx, bz = center(b)
        dx, dz = bx - ax, bz - az
        L = dx * dx + dz * dz
        u = 0.0 if L < 1e-9 else clamp(((p[0] - ax) * dx + (p[1] - az) * dz) / L, 1.0)
        u = max(0.0, u)
        return math.hypot(ax + u * dx - p[0], az + u * dz - p[1])

    def explore(self):
        start = cell(self.obs.x, self.obs.z)
        prev, _ = self.t.search(start, ANY)
        cands = [c for c in prev if 10 <= math.dist(c, start) <= 28]
        if not cands:
            return False
        target = min(cands, key=lambda c: (self.visits[(c[0] // 8, c[1] // 8)], -math.dist(c, start), c))
        return self.follow_clearing(lambda c: c == target, limit=900) == 'ok'

    def follow_clearing(self, goal_fn, limit):
        res = self.follow(goal_fn, limit=limit)
        if res in ('stuck', 'timeout') and self.clear_step(goal_fn):
            res = self.follow(goal_fn, limit=limit)
        return res

    def clear_step(self, goal_fn):
        """Heights ignore leaves, so they can block a step the path thinks is free. Hits, standing still (walking blind
        is how we fall): straight over our head (or we cannot jump), then the two blocks over the next path cell."""
        c = cell(self.obs.x, self.obs.z)
        prev, found = self.t.search(c, ANY, goal=goal_fn)
        path = self.t.path_to(prev, found) if found else []
        if len(path) < 2:
            return False
        x, z = center(path[1])
        y = self.map.h[path[1]][0]
        for point in (None, (x, y + 1.5, z), (x, y + .5, z)):
            yaw, pitch = aim_angles(self.eye(), point) if point else (self.obs.yaw, -90)
            self.aim(yaw, pitch)
            for _ in range(25):  # two leaf blocks in a row take about 17 ticks bare handed
                self.tick(attack=True)
        self.aim(self.obs.yaw, 0)
        return True

    def approach(self):
        eye = self.eye()
        logs = sorted(self.live_logs(), key=lambda l: math.dist(eye, hit3(l)))[:40]
        if not logs:
            return False

        def reach(c):
            v = self.map.h.get(c)
            return v is not None and any(math.dist((c[0] + .5, v[0] + 1.62, c[1] + .5), hit3(l)) <= 3.8 for l in logs)
        res = self.follow_clearing(reach, limit=600)
        self.log(f'  approach follow={res} nearest_log={[round(v, 1) for v in (math.dist(eye, hit3(logs[0])),)]} '
                 f'n_logs={len(logs)} map_cells={len(self.map.h)}')
        ok = res == 'ok' and self.nearest_hit(self.eye()) is not None  # arriving is not enough: must be in reach
        if not ok:
            self.bad.add(logs[0])
        return ok

    def chop(self):
        lg = self.nearest_hit(self.eye())
        if lg is None:
            return False
        yaw, pitch = aim_angles(self.eye(), hit3(lg))
        self.aim(yaw, pitch)
        for i in range(160):  # bare-hand oak log breaks in ~8 s; longer means leaves or air are in the crosshair
            self.tick(attack=True)
            if i % 12 == 11:
                self.see(move=dict(attack=1))  # attack stays held during the look, so breaking progress is kept
                if lg not in self.map.logs and i + 1 >= 50:  # gone after a real attack window, not just occluded
                    self.map.logs.discard(lg)
                    self.drop = lg
                    self.logs_ok.append(lg)
                    return True
                if not self.hits(self.eye(), lg):
                    self.log(f'  chop out of reach: log={lg} eye={tuple(round(v, 2) for v in self.eye())}')
                    return False
        self.log(f'  chop timeout: log={lg} still_listed={lg in self.map.logs} yaw={self.obs.yaw:.1f} '
                 f'want={yaw:.1f} pitch={self.obs.pitch:.1f} want={pitch:.1f}')
        self.bad.add(lg)
        return False

    def pickup(self):
        if self.drop is None:
            return True
        lx, lz = self.drop[0] + .5, self.drop[2] + .5
        before = self.inv_logs()
        self.follow(lambda c: math.hypot(c[0] + .5 - lx, c[1] + .5 - lz) <= 1.1, limit=200)
        for _ in range(30):
            self.tick()
            if self.inv_logs() > before:
                break
        for _ in range(40):  # not picked up on the path: walk straight at the drop
            if self.inv_logs() > before:
                break
            o = self.obs
            if self.map.drop_between((o.x, o.z), (lx, lz), o.y):
                break  # the drop lies past an edge: leave it
            cy = wrap(math.degrees(math.atan2(-(lx - o.x), lz - o.z)) - o.yaw)
            self.tick(move=dict(forward=abs(cy) < 70, camera_yaw=clamp(cy * .6, TURN_MAX)))
        ok = self.inv_logs() > before
        self.drop = None
        return ok

    def pick_place(self, goal):
        start = cell(self.obs.x, self.obs.z)
        if goal == 'goto':
            if not self.points:
                return False
            self.target = self.points[self.done_pts % len(self.points)]  # A, B, A, B ...
            return True
        prev, _ = self.t.search(start, ANY)
        cands = [c for c in prev if 12 <= math.dist(c, start) <= 30 and c not in self.bad_targets
                 and all(math.dist(c, p) >= 8 for p in self.places)]
        if not cands:
            self.bad_targets.clear()
            self.places = self.places[-1:]
            return False
        fresh = [c for c in cands if (c[0] // 8, c[1] // 8) not in self.areas]
        self.target = self.rng.choice(sorted(fresh or cands))
        return True

    def travel(self, goal):
        tg = self.target
        if tg is None:
            return False  # pick_place found no place, the old plan still said travel
        res = self.follow_clearing(lambda c: math.dist(center(c), center(tg)) <= 1.4, limit=1200)
        if res == 'ok' and self.at_target():
            self.arrive(goal)
            return True
        self.tries += 1
        if res == 'none':
            self.look()  # no path on what it knows: look around again before retrying (chunks may have just loaded)
        if goal == 'goto' and self.tries >= 3:
            self.done_pts, self.tries = self.done_pts + 1, 0  # unreachable point: head for the other one, no score
        self.bad_targets.add(tg)
        self.target = None
        return False

    def do(self, act, goal):
        self.last_act = act
        if act == 'look':
            self.look()
            if not self.live_logs():
                self.force = 'explore'  # planner assumes look finds trees; when it does not, walk instead
            return True
        if act == 'explore':
            return self.explore()
        if act == 'approach':
            return self.approach()
        if act == 'chop':
            return self.chop()
        if act == 'pickup':
            return self.pickup()
        if act == 'pick_place':
            return self.pick_place(goal)
        if act == 'travel':
            return self.travel(goal)
        raise RuntimeError(f'unknown action {act}')

    # ---- episode ----------------------------------------------------------------------------
    def setup(self, spot):
        x, y, z = spot['x'], spot['y'], spot['z']
        # a first long teleport can leave client chunks unloaded for good (invisible wall): go far away and come back
        for cmds in (['gamemode creative', f'tp @s {x} 200 {z}'], [f'tp @s {x + 640} 200 {z}'], [f'tp @s {x} {y} {z}']):
            self.tick(cmds=cmds)
            for _ in range(100):
                self.tick()
        self.tick(cmds=['gamemode survival','difficulty normal', 'time set noon', 'gamerule doDaylightCycle false',
                        'gamerule doWeatherCycle false', 'gamerule sendCommandFeedback true',
                        'gamerule doImmediateRespawn true', 'gamerule keepInventory true', 'clear @s', 'kill @e[type=item]',
                        f'tp @s {x} {y} {z} 0 0'])
        for _ in range(60):
            self.tick()
        self.start_ticks = self.ticks
        self.see()
        if spot.get('goto'):
            cx, cz = cell(x, z)
            self.points = [(cx + d[0], cz + d[1]) for d in (spot['goto']['A'], spot['goto']['B'])]
        self.places = [cell(x, z)]

    def htn_subtask(self):
        """Wood as ordered subtasks on one chosen tree: find -> navigate -> break -> collect (no verify step;
        no equip step: the bot never has an axe). State from earlier subtasks is kept."""
        if self.drop is not None:
            return 'collect'   # done when the drop is picked up
        if self.focus is not None and not self.live_logs():
            self.focus = None  # tree used up
        if self.focus is None:
            eye, logs = self.eye(), self.live_logs()
            if not logs:
                return 'find'  # done when a log is seen
            near = min(logs, key=lambda l: math.dist(eye, hit3(l)))
            self.focus, self.tree_fails = (near[0], near[2]), 0
            self.log(f'tree {self.focus}')
        return 'break' if self.nearest_hit(self.eye()) is not None else 'navigate'

    def htn_after(self, sub, act, ok, drop):
        """Failure stays inside the subtask: one more try at the drop; two failures on a tree switch to another tree."""
        if ok:
            return
        if act == 'pickup' and self.tree_fails < 1 and drop is not None:
            self.drop, self.tree_fails = drop, self.tree_fails + 1
        elif sub in ('navigate', 'break') and self.focus is not None:
            self.tree_fails += 1
            if self.tree_fails >= 2:
                self.bad |= {l for l in self.map.logs if self.in_focus(l)}
                self.log(f'give up tree {self.focus}')
                self.focus, self.trees_dropped = None, self.trees_dropped + 1

    def stalled(self):
        """True when nothing was gained and the bot stayed within STALL_BLOCKS for STALL_TICKS. Successful but empty
        actions (look, a pickup with nothing to pick up) do not count as progress."""
        o, a = self.obs, self.anchor
        logs = self.inv_logs()
        if a is None or logs != a[0] or self.points_done != a[1] or math.dist((o.x, o.z), a[2:4]) > STALL_BLOCKS:
            self.anchor = (logs, self.points_done, o.x, o.z, self.ticks)
            return False
        return self.ticks - a[4] > STALL_TICKS

    def play(self, goal, limit_s):
        if self.brain == 'htn' and goal == 'wood':
            return self.play_htn(limit_s)
        plan, plan_facts, plan_tick, fails = [], None, -10 ** 9, 0
        self.anchor = None
        limit = limit_s * 20
        while True:
            if self.at_target():
                self.arrive(goal)
            if self.ticks - self.start_ticks > limit:
                return 'time'
            if self.stalled():
                return 'stuck, no progress'
            facts = self.facts()
            if not plan or facts != plan_facts or self.ticks - plan_tick > REPLAN_TICKS:
                plan = self.plan(goal, facts)
                plan_facts, plan_tick = facts, self.ticks
                self.log(f'plan {goal} facts={"".join("1" if b else "0" for b in facts)} -> {plan}')
                if not plan:
                    return 'no_plan'
            act = plan.pop(0)
            if self.force:
                act, self.force = self.force, None
            before = self.situation(fails)
            ok = self.do(act, goal)
            # look only worked when it found something; do() then leaves no forced explore
            self.learn(act, ok and not (act == 'look' and self.force), before)
            self.log(f'  {act} ok={ok} t={self.ticks_game():.1f}s logs={self.inv_logs()} pos=({self.obs.x:.1f},{self.obs.y:.1f},{self.obs.z:.1f})')
            if not ok:
                plan = []  # the later steps assumed this one worked
            fails = 0 if ok else fails + 1
            self.failed_actions += 0 if ok else 1
            if fails >= 25:
                return f'stuck, last {act}'

    def play_htn(self, limit_s):
        """Same loop as play, but the planner gets the current subtask as its goal. A failed action only changes the
        plan (its target is blacklisted by do()); the subtask is re-derived from state, so a lost precondition steps back."""
        plan, plan_facts, plan_tick, fails, cur = [], None, -10 ** 9, 0, None
        self.anchor = None
        limit = limit_s * 20
        while True:
            if self.ticks - self.start_ticks > limit:
                return 'time'
            if self.stalled():
                return 'stuck, no progress'
            sub = self.htn_subtask()
            facts = self.facts()
            if sub != cur or not plan or facts != plan_facts or self.ticks - plan_tick > REPLAN_TICKS:
                if sub != cur:
                    self.log(f'subtask {sub}')
                cur = sub
                plan = self.plan(sub, facts)
                plan_facts, plan_tick = facts, self.ticks
                self.log(f'plan {sub} facts={"".join("1" if b else "0" for b in facts)} -> {plan}')
                if not plan:
                    return f'no_plan for subtask {sub}'
            act = plan.pop(0)
            if self.force:
                act, self.force = self.force, None
            drop = self.drop
            ok = self.do(act, 'wood')
            self.htn_after(cur, act, ok, drop)
            self.log(f'  {act} ok={ok} t={self.ticks_game():.1f}s logs={self.inv_logs()} pos=({self.obs.x:.1f},{self.obs.y:.1f},{self.obs.z:.1f})')
            if not ok:
                plan = []  # the later steps assumed this one worked
            fails = 0 if ok else fails + 1
            self.failed_actions += 0 if ok else 1
            if fails >= 25:
                return f'stuck, last {act}'

    # ---- long run: monster, deaths, recovery, learning carried over ---------------------------
    def world(self):
        """The parts of train.World that its predictor and memory helpers use, on this bot's env."""
        w = types.SimpleNamespace(run=lambda *cmds, **kw: self.tick(move=kw.get('move'), cmds=cmds))
        w.predictor_rules = lambda: self.t.World.predictor_rules(w)
        return w

    def spawn_monster(self):
        """A fresh creature 20-30 blocks away on ground the bot has seen. Its memory carries over."""
        start = cell(self.obs.x, self.obs.z)
        prev, _ = self.t.search(start, ANY)
        ring = [c for c in prev if 20 <= math.dist(c, start) <= 30] or sorted(prev, key=lambda c: math.dist(c, start))[-5:]
        x, z = self.rng.choice(sorted(ring))
        y = self.map.h.get((x, z), (self.obs.y, ''))[0]
        for _ in range(5):
            if 'goapat=ok' in self.ask(f'echo at {x + .5} {y} {z + .5}', lambda m: 'goapat=' in m):
                return
            for _ in range(20):
                self.tick()
        raise RuntimeError('echo at: the creature did not spawn')

    def begin(self, spot, monster):
        """Start or restart at the spot: calm setup first, then the creature."""
        self.watch_death = False
        self.tick(cmds=['echo stop'])
        self.banked += self.inv_logs()  # setup clears the inventory
        began = self.start_ticks
        self.setup(spot)
        self.start_ticks = began
        self.target, self.drop, self.focus, self.tries = None, None, None, 0
        self.bad_targets.clear()
        if monster:
            self.look()
            self.spawn_monster()
        self.watch_death = True

    def long_run(self, goal, spot, limit_s, monster=True):
        self.start_ticks = self.ticks
        self.begin(spot, monster)
        self.areas.clear()  # only areas walked from here on count
        self.start_ticks = self.ticks
        end, turn, why = self.ticks + limit_s * 20, 0, 'time'
        while self.ticks < end:
            now = ('wood', 'wander')[turn % 2] if goal == 'mixed' else goal
            left = (end - self.ticks) / 20
            began = self.start_ticks
            self.start_ticks = self.ticks  # play() times its own turn from here
            try:
                why = self.play(now, min(left, MIXED_S) if goal == 'mixed' else left)
            except Died:
                why = 'dead'
            finally:
                self.start_ticks = began
            if why == 'time':
                turn += 1
            elif why == 'dead':
                self.caught += 1
                self.first_catch = self.first_catch or round(self.ticks_game(), 1)
                self.log(f'caught #{self.caught} at {self.ticks_game():.1f}s')
                for _ in range(300):
                    if self.tick().health > 0:
                        break
                if self.ticks < end:
                    self.begin(spot, monster)
            else:  # stuck or no plan: forget blacklists and walk on; every third time go back to the start
                self.unstuck += 1
                self.log(f'unstuck #{self.unstuck}: {why}')
                self.bad.clear()
                self.bad_targets.clear()
                self.focus, self.drop, self.target = None, None, None
                try:
                    if self.unstuck % 3 == 0:
                        self.begin(spot, monster)
                    else:
                        self.explore()
                except Died:
                    self.caught += 1
                    self.begin(spot, monster)
        self.watch_death = False
        return why

    def scores(self):
        return dict(wood=self.banked + self.inv_logs(), wander=len(self.areas), goto=self.points_done)


def center(c):
    return (c[0] + .5, c[1] + .5)


# ---- ranking (pure, unit tested) --------------------------------------------------------
def score_of(goal, scores):
    """The ranked number: logs, 8x8 areas walked, or points reached. mixed switches wood and wander: their sum."""
    return scores['wood'] + scores['wander'] if goal == 'mixed' else scores[goal]


def gap_summary(gaps):
    """How close the creature got: samples, closest and median distance, share within 10 blocks."""
    if not gaps:
        return None
    g = sorted(gaps)
    return dict(samples=len(g), closest=round(g[0], 1), median=round(g[len(g) // 2], 1), within10=round(sum(d <= 10 for d in g) / len(g), 2))


def rank(rows):
    """{goal: runs best first} by score per 10 game minutes, so runs of different length compare; fewer catches break ties."""
    out = {}
    for r in rows:
        if 'score' in r:
            r = dict(r, per10=round(r['score'] * 600 / max(1, r['game_s']), 1))
            out.setdefault(r['goal'], []).append(r)
    for runs in out.values():
        runs.sort(key=lambda r: (-r['per10'], r['caught']))
    return out


def cmd_rank(args):
    path = OUT / 'bot-results.jsonl'
    for goal, runs in rank([json.loads(x) for x in path.read_text().splitlines() if x.strip()]).items():
        print(f'== {goal}')
        for i, r in enumerate(runs, 1):
            print(f"{i:3}. per10={r['per10']:<7} score={r['score']:<4} caught={r['caught']:<3} min={r['game_s'] / 60:<5.1f} "
                  f"{r['site']}/{r['split']} move={r['move']} brain={r['brain']} predictor={r['predictor']} monster={r['monster']}")


# ---- sites ------------------------------------------------------------------------------
def survey(bot, x, z, log):
    """Teleports to x, z (start-spot setup only), reads ground with goap see. Returns the spot dict or None."""
    bot.tick(cmds=[f'tp @s {x} 320 {z} 0 0'])
    for _ in range(80):
        bot.tick()
    if bot.obs.health <= 0:
        log(f'  skip {x},{z}: player dead')
        return None
    cx, cz = cell(x, z)
    for attempt in range(2):
        bot.map = Map()
        bot.look()
        v = bot.map.h.get((cx, cz))
        if v is None:
            return None
        gy = v[0]
        bot.tick(cmds=[f'tp @s {cx + .5} {gy} {cz + .5} 0 0'])
        for _ in range(40):
            bot.tick()
    bot.map = Map()
    bot.look()
    v = bot.map.h.get((cx, cz))
    if v is None or v[1]:
        log(f'  skip {x},{z}: centre {"missing" if v is None else "liquid " + v[1]}')
        return None
    gy = v[0]
    if gy <= -32:  # unloaded chunk reads as world minimum
        log(f'  skip {x},{z}: heightmap {gy} (chunk not loaded)')
        return None
    near_liquid = any(bot.map.h.get((cx + dx, cz + dz), (0, ''))[1] for dx in range(-3, 4) for dz in range(-3, 4))
    cells = [c for c in bot.map.h if abs(c[0] - cx) <= 16 and abs(c[1] - cz) <= 16]
    walk = [c for c in cells if bot.map.walkable(c)]
    frac = len(walk) / max(1, len(cells))
    if near_liquid or frac < .6:
        log(f'  reject {x},{z}: near_liquid={near_liquid} walk_frac={frac:.2f}')
        return None
    s = bot.t.search
    prevA, _ = s((cx, cz), ANY)
    ring = [c for c in prevA if 9 <= math.dist(c, (cx, cz)) <= 13]
    if not ring:
        log(f'  skip {x},{z}: no goto A ring (9-13 blocks) reachable')
        return None
    A = bot.rng.choice(sorted(ring))
    prevB, _ = s(A, ANY)
    ringB = [c for c in prevB if 9 <= math.dist(c, A) <= 13]
    if not ringB:
        log(f'  skip {x},{z}: no goto B ring from A')
        return None
    B = bot.rng.choice(sorted(ringB))
    spot = dict(x=cx + .5, y=gy, z=cz + .5, logs=len(bot.map.logs), walk_frac=round(frac, 2),
                goto=dict(A=[A[0] - cx, A[1] - cz], B=[B[0] - cx, B[1] - cz]))
    log(f'  ok {x},{z} ground y={gy} logs_in_view={spot["logs"]} walk_frac={frac:.2f} goto={spot["goto"]}')
    return spot


def cmd_sites(args):
    bot = Bot(load_costs(None), seed=args.seed, log=print)
    bot.connect()
    bot.tick(cmds=['gamemode creative', 'gamerule doImmediateRespawn true'])  # sites only: survive falls and water
    for _ in range(20):
        bot.tick()
    path = OUT / 'sites.json'
    sites = json.loads(path.read_text()) if path.exists() else {}
    for name in [b for b in args.biomes.split(',') if b]:
        cands = []
        for ox, oz in ORIGINS:
            bot.tick(cmds=[f'tp @s {ox} 320 {oz} 0 0'])
            for _ in range(20):
                bot.tick()
            line = bot.ask(f'locate biome {BIOMES[name]}', lambda m: 'is at [' in m or 'ould not find' in m, ticks=1500)
            mm = re.search(r'\[(-?\d+), (?:~|-?\d+), (-?\d+)\]', line)
            print(f'locate {name} from {ox},{oz}: {line}', flush=True)
            if mm:
                c = (int(mm[1]), int(mm[2]))
                if c not in cands:
                    cands.append(c)
        train = held = None
        for x, z in cands[:8]:
            if train and held:
                break
            for dx, dz in SPOT_OFFSETS:  # locate point may sit on water: try dry spots nearby
                spot = survey(bot, x + dx, z + dz, print)
                if spot is None:
                    continue
                if train is None:
                    train = spot
                    break
                if math.dist((spot['x'], spot['z']), (train['x'], train['z'])) >= 64:
                    held = spot
                    break
        sites[name] = dict(train=train, heldout=held)
        print(f'SITE {name} train={train} heldout={held}', flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sites, indent=1))  # save after every biome so a timeout keeps results
    print(f'wrote {path}', flush=True)


def cmd_run(args):
    sites_path = Path(args.sites) if args.sites else HERE / 'sites.json'
    spot = json.loads(sites_path.read_text())[args.site][args.split]
    if spot is None:
        raise SystemExit(f'no {args.split} spot for {args.site}')
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f'{args.goal}-{args.brain}-{args.site}-{args.split}-{args.move}-s{args.seed}'
    logf = open(OUT / f'bot-{tag}.log', 'w', encoding='utf8')

    def log(s):
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    mover_dir = next((p for p in (Path('/sim2real'), HERE.parent / 'sim2real') if (p / 'move_model').is_dir()), None)
    bot = Bot(load_costs(args.costs), seed=args.seed, move=args.move, mover_dir=mover_dir, log=log, brain=args.brain)
    monster = not args.no_monster
    bot.connect()
    wall = time.time()
    world, t = bot.world(), bot.t
    (OUT / 'predictor2-score.json').unlink(missing_ok=True)
    bot.tick(cmds=['gamerule sendCommandFeedback true'])
    if args.no_moa:
        bot.ask('echo tune moaWeight 0', lambda m: 'goaptune=ok' in m, ticks=40)
    world.seed = t.predictor_counts(t.STATE) if t.STATE.is_dir() else (0, 0, 0)
    if world.seed[0]:  # what the original predictor learned in earlier runs
        t.World.load_seed(world)
    memory = monster and t.memory_setup(world)  # the creature's memory from earlier runs
    why = bot.long_run(args.goal, spot, args.limit or LIMIT_S, monster)
    moa = bot.ask('echo moa', lambda m: 'goapmoa=' in m, ticks=40).split('goapmoa=')[1].strip()
    bot.tick(cmds=['echo stop', 'gamemode creative'])
    game_s, scores = bot.ticks_game(), bot.scores()
    p2 = OUT / 'predictor2-score.json'
    res = dict(goal=args.goal, brain=args.brain, site=args.site, split=args.split, move=args.move, seed=args.seed,
               score=score_of(args.goal, scores), scores=scores, caught=bot.caught, first_catch_s=bot.first_catch, deaths=bot.deaths,
               monster=monster, monster_gap=gap_summary(bot.gaps), predictor=os.environ.get('ECHO_PREDICTOR', '1'),
               guesses=json.loads(p2.read_text()) if p2.exists() else None, end=why, game_s=round(game_s, 1),
               wall_s=round(time.time() - wall, 1), failed_actions=bot.failed_actions, unstuck=bot.unstuck,
               mover_ticks=bot.mover_ticks, override_ticks=bot.override_ticks, moa=moa, moa_on=not args.no_moa)
    log('BOT_RESULT ' + json.dumps(res))
    with open(OUT / 'bot-results.jsonl', 'a', encoding='utf8') as f:
        f.write(json.dumps(res) + '\n')
    if memory:
        t.memory_save(world)
    try:  # keep what the original predictor learned; a very short run may not have written any yet
        t.save_state(world, OUT / 'predictor-state', time.time(), world.seed)
    except Exception as e:
        log(f'predictor state not saved: {e}')
    logf.close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--goal', choices=['wood', 'wander', 'goto', 'mixed'], required=True)
    r.add_argument('--no-monster', action='store_true')
    r.add_argument('--no-moa', action='store_true', help='MOA keeps learning but changes nothing')
    r.add_argument('--site', required=True)
    r.add_argument('--split', choices=['train', 'heldout'], default='train')
    r.add_argument('--move', choices=['path', 'table', 'catboost'], default='path')
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--brain', choices=['goap', 'htn'], default='goap')
    r.add_argument('--limit', type=int, default=0, help=f'game seconds; default {LIMIT_S}')
    r.add_argument('--costs', default=None, help='JSON file with the 7 planner costs')
    r.add_argument('--sites', default=None)
    sub.add_parser('rank')
    s = sub.add_parser('sites')
    s.add_argument('--biomes', default=','.join(BIOMES))
    s.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    dict(run=cmd_run, rank=cmd_rank, sites=cmd_sites)[args.cmd](args)


if __name__ == '__main__':
    main()
