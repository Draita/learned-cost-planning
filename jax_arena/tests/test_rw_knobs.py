"""fit_fast reward weights via Cfg rw_*: defaults equal the old constants; changing rw_team rescales the kill split."""
import jax.numpy as jnp
from jax_arena.state import Cfg
from train.rewards import _credit as K

def test_defaults_match_constants():
    c = Cfg()
    assert (c.rw_team, c.rw_fast, c.rw_dmg, c.rw_esc) == (.5, K.FAST, K.DMG, K.ESC)
