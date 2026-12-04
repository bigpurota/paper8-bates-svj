"""Experimental FP64 CUDA Fourier density for the Table 6 conditional likelihood."""

from collections import Counter
from contextlib import contextmanager

import numpy as np

from . import returns_test
from .pricing import log_characteristic


_PREAMBLE = r"""
using C = complex<double>;

__device__ C stable_expm1(C a) {
    double sn, cs;
    sincos(a.imag(), &sn, &cs);
    const double half = sin(0.5 * a.imag());
    return C(expm1(a.real()) * cs - 2. * half * half, exp(a.real()) * sn);
}

__device__ C stable_log1p(C a) {
    const double re = a.real(), im = a.imag();
    const double real_log = abs(a) < .5 ? 0.5 * log1p(2. * re + re*re + im*im)
                                      : log(hypot(1. + re, im));
    return C(real_log, atan2(im, 1. + re));
}

__device__ C one_minus_decay(C a, C decay) {
    if (abs(a) >= 1e-3) return 1. - decay;
    return a * (0.5 + a * (-1./6. + a * (1./24. + a * (-1./120. + a / 720.))));
}

__device__ C log1p_remainder(C a) {
    if (abs(a) >= 1e-3) return a - stable_log1p(a);
    return a*a * (0.5 + a * (-1./3. + a * (0.25 + a * (-0.2 + a / 6.))));
}
"""

_TERM = r"""
const double u = limit * node;
const C z(0., u), source = z * (0.5 * z + variance_drift);
const C b = beta - rho_sigma * z, d = sqrt(b*b - 2. * sigma_sq * source);
C difference = b - d;
const C total = b + d;
if (abs(total) > abs(difference)) difference = 2. * sigma_sq * source / total;
const C argument = d * t;
const C decay = -stable_expm1(-argument) / argument;
const C integrated = t * decay;
const C x = 0.5 * difference * integrated;
const C slope = source * integrated / (1. + x);
C cf = z * (t * drift) + (alpha / sigma_sq) *
       (difference * t * one_minus_decay(argument, decay) + 2. * log1p_remainder(x)) + v * slope;
if (lam != 0.) cf += lam * t * (stable_expm1(z * (log_mark + 0.5 * mark_variance * (z - 1.))) - z * kbar);
term = weight * exp(cf.real()) * cos(cf.imag() - u * r);
"""


class _DeviceDensity:
    def __init__(self, cupy, fallback, min_work):
        self.cupy = cupy
        self.fallback = fallback
        self.min_work = min_work
        self.quadratures = {}
        self.stats = Counter()
        inputs = ("float64 r, float64 t, float64 v, float64 limit, float64 node, float64 weight, "
                  "float64 alpha, float64 beta, float64 sigma_sq, float64 rho_sigma, float64 drift, "
                  "float64 variance_drift, float64 lam, float64 kbar, float64 log_mark, float64 mark_variance")
        self.term = cupy.ElementwiseKernel(inputs, "float64 term", _TERM, "paper8_return_density",
                                          preamble=_PREAMBLE, options=("--fmad=false",))

    def __call__(self, returns, dt, variance, model, *, nodes=192):
        r, t, v = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (returns, dt, variance)))
        if (r.ndim != 1 or r.size * nodes < self.min_work or model.sigma_v == 0
                or not (np.all(np.isfinite(r)) and np.all(np.isfinite(t) & (t > 0))
                        and np.all(np.isfinite(v) & (v >= 0)))):
            self.stats["cpu_calls"] += 1
            return self.fallback(returns, dt, variance, model, nodes=nodes)
        # Preserve the stock adaptive cutoff and its diffusion-only tail criterion.
        level = model.alpha / model.beta
        integrated = level * t + (v - level) * -np.expm1(-model.beta * t) / model.beta
        if np.any(integrated <= 0):
            raise ValueError("Fourier inversion requires positive integrated variance")
        cutoff = 12 / np.sqrt(integrated)
        diffusion = model.pricing_params(jumps=False)
        for _ in range(12):
            tail = log_characteristic(cutoff, t, v, diffusion, drift=model.c0, variance_drift=model.cv - 0.5)
            expand = np.real(tail) > -32
            if not np.any(expand):
                break
            cutoff = np.where(expand, cutoff * 1.6, cutoff)
        else:
            raise ArithmeticError("Physical characteristic function did not decay")

        cp = self.cupy
        if nodes not in self.quadratures:
            self.quadratures[nodes] = tuple(cp.asarray(x) for x in returns_test._quadrature(nodes))
        points, weights = self.quadratures[nodes]
        columns = cp.asarray(np.ascontiguousarray(np.column_stack((r, t, v, cutoff)).T))
        scalars = (model.alpha, model.beta, model.sigma_v**2, model.rho * model.sigma_v, model.c0,
                   model.cv - 0.5, model.lam, model.kbar, np.log1p(model.kbar), model.delta**2)
        terms = self.term(*(columns[i, :, None] for i in range(4)), points, weights, *map(np.float64, scalars))
        self.stats["cuda_calls"] += 1
        return cutoff * cp.asnumpy(cp.sum(terms, axis=-1))


@contextmanager
def cuda_return_density(*, device=0, min_work=8_000):
    """Enable experimental device inversion within one isolated fitting process."""
    import cupy

    if device < 0 or min_work < 0:
        raise ValueError("CUDA device and minimum work must be nonnegative")
    original = returns_test.fourier_density
    with cupy.cuda.Device(device):
        backend = _DeviceDensity(cupy, original, min_work)
        returns_test.fourier_density = backend
        try:
            yield backend.stats
        finally:
            returns_test.fourier_density = original
