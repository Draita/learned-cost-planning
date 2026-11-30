"""Writes the coop sweep JSONs. Usage: python tools/eval/coop_gen.py [seeds] [ticks]  ->  tools/arena/coop-screen-<player>.json, coop-combo.json"""
import json, sys
seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 16
ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 2400
V = {  # name -> overrides (idea number in the name)
    'baseline': {},
    'i01_board': {'coop': 'board'},
    'i02_board_commsoff': {'coop': 'board', 'comms': 'off'},
    'i03_cries_board': {'coop': 'board', 'comms': 'silent'},
    'i05_flank': {'coop': 'flank'}, 'i06_cutter': {'coop': 'cutter'}, 'i07_ambush': {'coop': 'ambush'}, 'i08_watch': {'coop': 'watch'},
    'i09_block': {'coop': 'block'}, 'i10_guard': {'coop': 'guard'}, 'i11_reserve': {'coop': 'reserve'}, 'i12_finisher': {'coop': 'finisher'}, 'i13_decoy': {'coop': 'decoy'},
    'i14_byDist': {'coop': 'byDist'}, 'i15_byHealth': {'coop': 'byHealth'}, 'i16_fixed': {'coop': 'flank,cutter,fixed'},
    'i17_learned': {'coop': 'flank,cutter,ambush,learned'}, 'i18_leader': {'coop': 'leader,byDist'}, 'i19_swap': {'coop': 'swap,byDist'},
    'i20_together': {'coop': 'together'}, 'i21_turns': {'coop': 'turns'}, 'i22_ring': {'coop': 'ring'}, 'i23_herd': {'coop': 'herd'},
    'i24_unseen': {'coop': 'unseen'}, 'i25_search': {'coop': 'search'}, 'i26_rescue': {'coop': 'rescue'},
    'i28_alarm': {'coop': 'alarm'}, 'i28_alarmLive': {'coop': 'alarmLive,alarm'},
    'i29_three': {'coop': 'three'}, 'i30_angle': {'coop': 'angle'}, 'i31_target': {'coop': 'target'}, 'i32_ttl60': {'coop': 'ttl60'},
    'e_hcredit': {'coop': 'hcredit'}, 'e_urgency': {'coop': 'urgency'}, 'e_ucb': {'coop': 'flank,cutter,ambush,ucb'}, 'e_fallback': {'coop': 'fallback,learned,flank,cutter,ambush'},
    'e_persM': {'coop': 'persM'}, 'e_persA': {'coop': 'persA'}, 'e_persC': {'coop': 'persC'}, 'e_persS': {'coop': 'persS'}, 'e_persF': {'coop': 'persF'}, 'e_retreat': {'coop': 'retreat'},
    'x_terr600': {'territoryEvery': 600}, 'x_call64': {'coop': 'board', 'coopRange': 64}, 'x_cap4': {'coopCap': 4, 'coop': 'target'}, 'x_help': {'coop': 'help'},
}
COMBO = 'alarm,angle,byDist,together'
C = {'baseline': {}, 'combo_28_30_14_20': {'coop': COMBO}}
for drop in COMBO.split(','):
    C['loo_minus_' + drop] = {'coop': ','.join(t for t in COMBO.split(',') if t != drop)}
def w(name, variants, player, extra=None):
    base = {'player': player, 'echoes': 4, 'aggression': 1.0, 'ticks': ticks, 'tune': {'beam': 0}}
    base.update(extra or {})
    json.dump({'seeds': seeds, 'seed0': 1, 'threads': 4, 'base': base, 'variants': variants}, open(f'configs/arena/{name}.json', 'w'), indent=1)
for p in ('fighter', 'flee', 'wander'):
    w(f'coop-screen-{p}', V, p)
    w(f'coop-combo-{p}', C, p)
w('coop-combo-fighter-a04', C, 'fighter', {'aggression': .4})

# ---- campaign screens (rounds, scripted brain, several player types): python tools/eval/coop_gen.py ... ; campaign task reads coop-camp-*.json ----
CB = {'brain': 'scripted', 'echoes': 4, 'popMax': 4, 'rounds': 8, 'width': 80, 'depth': 80, 'pillars': 12, 'walls': 6, 'dark': .25, 'territory': 40, 'spawnDist': 30,
      'roundTicks': 1500, 'lootTicks': 300, 'playerDamage': 6, 'playerArmor': 8, 'personality': 'mixed', 'gear': 'sample', 'aggression': 1.0, 'tune': {'beam': 0}}
def wc(name, variants, player, seeds_=4, **extra):
    base = dict(CB, player=player, **extra)
    json.dump({'seeds': seeds_, 'seed0': 1, 'threads': 4, 'base': base, 'variants': variants}, open(f'configs/arena/{name}.json', 'w'), indent=1)
for p in ('fighter', 'flee', 'wander', 'goap'):
    wc(f'coop-camp-screen-{p}', V, p)
    wc(f'coop-camp-combo-{p}', C, p)

# ---- stage 2: successive halving on the stage-1 survivors (12 seeds), combos, echo ideas on top; confirm with the real brain ----
S2 = {'baseline': {},
      'retreat': {'coop': 'retreat'},
      'alarm': {'coop': 'alarm'},
      'combo': {'coop': COMBO},
      'combo_retreat': {'coop': COMBO + ',retreat'},
      'retreat_urgency': {'coop': 'retreat,urgency'},
      'retreat_hcredit': {'coop': 'retreat,hcredit,flank,cutter,ambush'},
      'retreat_alarm': {'coop': 'retreat,alarm'},
      'retreat_persM': {'coop': 'retreat,persM'},
      'retreat_ucb': {'coop': 'retreat,flank,cutter,ambush,ucb'},
      'retreat_fallback': {'coop': 'retreat,fallback,learned,flank,cutter,ambush'}}
for p in ('goap', 'smart', 'fighter'):
    wc(f'coop-camp-s2-{p}', S2, p, 12)
wc('coop-camp-s2-a04-goap', {k: S2[k] for k in ('baseline', 'retreat', 'combo_retreat', 'retreat_alarm')}, 'goap', 12, aggression=.4)
