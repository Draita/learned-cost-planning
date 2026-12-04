"""Compile the bench rollout at B worlds (no run) and list the biggest HLO buffers with their source lines.
Usage: python scripts/mem_top.py B [T]"""
import sys, re, jax, jax.numpy as jnp
from jax_arena import env, worldgen
from jax_arena.state import Cfg
B = int(sys.argv[1]); T = int(sys.argv[2]) if len(sys.argv) > 2 else 2
cfg = Cfg.load(terrain="biomes"); bank = worldgen.make_bank(7, 4, cfg)
bankB = worldgen.take(bank, jnp.arange(B) % 4)
st = jax.eval_shape(lambda k, b: jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA)(jax.random.split(k, B), cfg, b), jax.random.PRNGKey(0), bankB)
def rollout(s, key):
    def body(c, t):
        s, k = c; k, k1, k2 = jax.random.split(k, 3)
        dec, need = jax.vmap(env.observe, (env.SA, None))(s, cfg)
        ch = jax.random.categorical(k1, jnp.where(dec.mask, 0., -1e9))
        s = jax.lax.cond(t % env.FLOW_STEPS == 0, lambda s: env.refresh_flow_batch(s, cfg, 128), lambda s: s, s)
        s, r, info = jax.vmap(lambda *x: env.step(*x, flow_inside=False), (env.SA, None, 0, None, 0, 0, 0, None), out_axes=(env.SA, 0, 0))(s, cfg, ch, None, jax.random.split(k2, B), dec, need, t)
        return (s, k), r.sum()
    return jax.lax.scan(body, (s, key), jnp.arange(T))
c = jax.jit(rollout).lower(st, jax.random.PRNGKey(1)).compile()
m = c.memory_analysis(); print("temp/B MB", m.temp_size_in_bytes / B / 1e6, "arg/B MB", m.argument_size_in_bytes / B / 1e6)
SZ = dict(pred=1, s8=1, u8=1, s16=2, u16=2, f16=2, bf16=2, s32=4, u32=4, f32=4, s64=8, u64=8, f64=8)
rows = []
for line in c.as_text().splitlines():
    mm = re.search(r"=\s*(\w+)\[([\d,]*)\]", line)
    if not mm or mm.group(1) not in SZ: continue
    n = SZ[mm.group(1)]
    for d in filter(None, mm.group(2).split(",")): n *= int(d)
    src = re.search(r'source_file="([^"]+)" source_line=(\d+)', line); op = re.search(r'op_name="([^"]+)"', line)
    rows.append((n, mm.group(1) + "[" + mm.group(2) + "]", (src.group(1).split("/")[-1] + ":" + src.group(2)) if src else "", (op.group(1)[-80:] if op else "")))
seen = set()
for n, sh, src, op in sorted(rows, reverse=True):
    if (sh, src) in seen: continue
    seen.add((sh, src)); print(f"{n / 1e6:10.1f} MB  {sh:40s} {src:22s} {op}")
    if len(seen) >= 25: break
