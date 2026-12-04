import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("JAX_ENABLE_X64", "1")   # parity tests compare against Java doubles

import functools
import pytest

DUMP = os.environ.get("JAXDUMP") or os.path.join(os.path.dirname(__file__), "..", "..", "build-jaxdump", "dumps", "dump-Thread-0.jsonl")
WEIGHTS = [os.path.join(os.path.dirname(__file__), "..", "..", "build", "mappo", n) for n in ("install-weights.json", "bc-weights.json")]

@pytest.fixture(scope="session")
def dumps():
    from jax_arena import dump
    if not os.path.exists(DUMP): pytest.skip("no Java dump at " + DUMP)
    return dump.lines(DUMP)

@pytest.fixture(scope="session")
def worlds(dumps):
    """(Cfg, World) per dump line, building each distinct room once."""
    from jax_arena import dump
    cache, out = {}, []
    for d in dumps:
        k = (d["room"]["blocks"], d["room"]["dark"], len(d["room"]["roof"]), hash(tuple(d["room"]["roof"])), hash(tuple(d["room"]["torches"])))
        if k not in cache: cache[k] = (dump.room_cfg(d), dump.world(d))
        out.append(cache[k])
    return out
