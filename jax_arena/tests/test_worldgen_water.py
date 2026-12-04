"""Water yardstick: Java Room (biomes, 160x160, seeds 900000..900049) averages 7162 water cells (surface-column share gh<FLOOR 5747 = 22%).
JAX default worldgen measured 7892 / 6010 on the same 50 seeds (+10% / +5%): the old '3x too low' note is stale. Guard against regression."""
import numpy as np
from jax_arena import consts as C, worldgen as G
from jax_arena.state import Cfg

def test_water_matches_java():
    cfg = Cfg.load(terrain="biomes"); ws = [G.make_world(s, cfg) for s in range(900000, 900016)]
    water = np.mean([(w["blocks"] == C.WATER).sum() for w in ws]); surf = np.mean([(w["gh"] < C.FLOOR).sum() for w in ws])
    assert 7162 * .65 < water < 7162 * 1.35, water
    assert 5747 * .65 < surf < 5747 * 1.35, surf

def test_flat_has_no_water():
    w = G.make_world(1, Cfg.load(flat=True)); assert not (w["blocks"] == C.WATER).any()
