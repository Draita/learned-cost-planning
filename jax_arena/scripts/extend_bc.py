"""Structural extension of a v2 actor json for Cfg.obs_ext / Cfg.mate_actions: python scripts/extend_bc.py in.json out.json [bias=-9]."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jax_arena import obs
p = obs.load_net_json(sys.argv[1]); obs.save_net_json(obs.extend_net(p, float(sys.argv[3]) if len(sys.argv) > 3 else -9.0), sys.argv[2]); print("wrote", sys.argv[2])
