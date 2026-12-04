"""behaviour.py with Cfg.exits forced on/off: python scripts/behaviour_exits.py {on|off} <behaviour.py args>  (patches Cfg.load, edits nothing else)."""
import os, runpy, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jax_arena.state import Cfg
mode = sys.argv.pop(1) == "on"
_load = Cfg.load
Cfg.load = staticmethod(lambda path=None, **o: _load(path, exits=mode, **o))
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "behaviour.py")
runpy.run_path(sys.argv[0], run_name="__main__")
