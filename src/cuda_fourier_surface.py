"""Experimental FP64 evaluation of the affine CF and vega for direct Fourier groups."""

from contextlib import contextmanager
from weakref import WeakKeyDictionary

from .cuda_estimate import _activate, _CudaProjection
from .estimate import _FourierGroup


class _DeviceSurface:
    def __init__(self, cupy, projection):
        self.cupy = cupy
        self.projection = projection
        self.coefficients = WeakKeyDictionary()
        inputs = "complex128 c, complex128 d, float64 v, float64 reference, float64 weight"
        operation = "const complex<double> cf = exp(c + v * d); price = (reference - cf) * weight;"
        self.price = cupy.ElementwiseKernel(inputs, "complex128 price", operation,
                                           "paper8_affine_cf_price", options=("--fmad=false",))
        self.surface = cupy.ElementwiseKernel(inputs, "complex128 price, complex128 vega",
                                             operation + "vega = -cf * d * weight;",
                                             "paper8_affine_cf_vega", options=("--fmad=false",))

    def evaluate(self, fallback, group, variance, setup, derivative):
        u, weights, phase, strike_rule, c, d, reference = setup
        # Preserve the CPU strike-interpolation certificate and the original
        # device work and memory limits. Only direct quadrature is fused.
        count = 2 if derivative else 1
        if strike_rule is not None or not self.projection._eligible(group, u, None, count):
            self.projection.stats["affine_cpu"] += 1
            return fallback(group, variance, setup, derivative)

        cp = self.cupy
        cached = self.coefficients.get(group)
        if cached is None or cached[0] is not c:
            cached = c, tuple(cp.asarray(array) for array in (c, d, reference, weights))
            self.coefficients[group] = cached
        device_c, device_d, device_reference, device_weights = cached[1]
        v = cp.asarray(variance[group.state, None, None])
        shape = count, len(group.state), *c.shape
        kernels = cp.empty(shape, dtype=cp.complex128)
        args = device_c, device_d, v, device_reference, device_weights, kernels[0]
        if derivative:
            self.surface(*args, kernels[1])
        else:
            self.price(*args)
        self.projection.stats["affine_cuda"] += 1
        projected = group._project(kernels, u, phase, None)
        value = group.baseline + projected[0]
        return (value, projected[1]) if derivative else value


@contextmanager
def cuda_surface(*, device=0, min_work=1_000_000, cache_mib=256):
    """Use device CF exponentiation and vega before the existing CUDA projection."""
    import cupy

    projection = _CudaProjection(cupy, min_work, cache_mib * 2**20)
    original = _FourierGroup.evaluate
    with cupy.cuda.Device(device), _activate(projection) as dispatch:
        surface = _DeviceSurface(cupy, projection)

        def evaluate(group, variance, setup, derivative):
            return surface.evaluate(original, group, variance, setup, derivative)

        _FourierGroup.evaluate = evaluate
        try:
            yield dispatch
        finally:
            _FourierGroup.evaluate = original
