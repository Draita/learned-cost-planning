"""Curriculum stage 1: fast simplified training mode (Cfg.flat / Cfg.omniscient / smaller map). Same observation shapes and action space as the
full arena (S 37, C 48, kind 21, MC 32 slots), so a policy trained here loads and runs in the full 3D arena unchanged.
  flat        level ground at FLOOR, 4-high pillars / walls / huts / lava, no water / hills / trees / caves; break + climb (dig / build / pillar) kinds masked.
              The grid is only H_FLAT cells tall when the process starts with JAX_ARENA_H=<H_FLAT> (consts.H / Y0 are import-time constants): call enable()
              BEFORE importing any jax_arena module (train.ppo does for --flat). Without it flat still works on the full-height grid, just not faster.
  omniscient  every line of sight is clear (world.clear / los.clear), no light / occlusion samples, Echoes always perceive the player.
  size        W = D = size (spawn_dist shrinks with it)."""
import os

H_FLAT = 12   # y in [60, 72): 4 below the floor, 8 above (pillars / walls 4 high)

def enable(h=H_FLAT):
    """Shrink the grid height for this process (must run before jax_arena.consts is imported)."""
    os.environ.setdefault("JAX_ARENA_H", str(h))

def cfg(flat=True, omniscient=True, size=None, **over):
    """Cfg.load with the curriculum flags; size N -> W = D = N and spawn_dist = min(spawn_dist, .31 N)."""
    from .state import Cfg
    if size:
        over.setdefault("W", size); over.setdefault("D", size); over.setdefault("spawn_dist", min(Cfg._field_defaults['spawn_dist'], .31 * size))
    return Cfg.load(flat=flat, omniscient=omniscient, **over)
