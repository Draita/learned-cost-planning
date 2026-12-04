"""jax_kernel for the Warp modules: warp.jax_experimental.jax_kernel (CUDA custom call) on GPU; on the CPU backend the SAME kernel runs on wp device "cpu"
through jax.pure_callback (one launch per folded batch, since the custom_vmap rules fold vmaps before the call). Same signature: f(*arrays) -> list of outputs."""
import functools
import numpy as np
import jax, jax.numpy as jnp
import warp as wp

CALLS = {}   # kernel name -> CPU launches (tests assert the Warp path really ran)

def _lead(shape, ndim):
    """Collapse leading dims so the array has the kernel arg's ndim (same rule as warp's custom call)."""
    shape = list(shape); r = len(shape) - ndim + 1
    return [int(np.prod(shape[:r], dtype=np.int64))] + shape[r:]

@functools.lru_cache(maxsize=None)
def _fix_impl():
    """warp 1.6.2's primitive impl() rejects its own params, so eager binds (outside jit, incl. custom_vmap_p's eager eval) raise TypeError: dispatch them like any jitted primitive."""
    import warp.jax_experimental as wj
    from jax._src import dispatch
    wj._jax_warp_p.def_impl(functools.partial(dispatch.apply_primitive, wj._jax_warp_p))

def jax_kernel(kernel, launch_dims=None):
    from warp.jax_experimental import jax_kernel as _cuda
    def call(*args):
        if jax.default_backend() != "cpu": f = _cuda(kernel, launch_dims); _fix_impl(); return f(*args)
        a = kernel.adj.args; ni = len(args); dims = tuple(launch_dims) if launch_dims is not None else tuple(args[0].shape)
        outs = [jax.ShapeDtypeStruct(dims, wp.dtype_to_jax(o.type.dtype)) for o in a[ni:]]
        def host(*x):
            CALLS[kernel.key] = CALLS.get(kernel.key, 0) + 1
            ins = [wp.array(np.ascontiguousarray(v).reshape(_lead(v.shape, a[i].type.ndim)), dtype=a[i].type.dtype, device="cpu") for i, v in enumerate(x)]
            os_ = [wp.zeros(_lead(s.shape, o.type.ndim), dtype=o.type.dtype, device="cpu") for s, o in zip(outs, a[ni:])]
            wp.launch(kernel, dim=dims, inputs=ins + os_, device="cpu"); wp.synchronize_device("cpu")
            return tuple(o.numpy().reshape(s.shape) for o, s in zip(os_, outs))
        return list(jax.pure_callback(host, tuple(outs), *args, vectorized=False))
    return call
