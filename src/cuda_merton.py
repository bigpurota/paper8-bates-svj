"""Optional FP64 GPU implementation of the deterministic Merton mixture."""

from collections import Counter
from contextlib import contextmanager
import csv
from hashlib import sha256
from pathlib import Path
from subprocess import check_output, SubprocessError

import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson

from . import estimate
from .cuda_estimate import device_metadata


def merton_source_hashes():
    names = ("cuda_merton_benchmark.py", "cuda_merton.py", "cuda_estimate.py", "estimate.py", "pricing.py")
    return {name: sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in names}


def merton_device_metadata(device):
    import cupy

    result = device_metadata(device)
    bus = cupy.cuda.Device(device).pci_bus_id
    result["pci_bus_id"] = bus
    try:
        reports = check_output(["nvidia-smi", "--query-gpu=pci.bus_id,name,uuid",
                                "--format=csv,noheader"], text=True, timeout=8)
    except (OSError, SubprocessError):
        return result

    def normalized(bus_id):
        domain, location = bus_id.strip().lower().split(":", 1)
        return int(domain, 16), location

    for nvml_bus, name, uuid in csv.reader(reports.splitlines(), skipinitialspace=True):
        if normalized(nvml_bus) == normalized(bus):
            result.update(nvml_name=name, gpu_uuid=uuid)
            break
    return result


_KERNEL = r"""
extern "C" __global__ void merton(
    const double* strike, const double* log_strike, const double* maturity,
    const double* variance, const double* log_factorial, int rows, int terms,
    double lam, double kbar, double log_jump, double var_jump, double* output)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;

    const double mean = lam * maturity[row];
    const double share_mean = mean * (1.0 + kbar);
    const double log_mean = log(mean);
    const double log_share_mean = log(share_mean);
    const double log_k = log_strike[row];
    const double k = strike[row];
    const double sign = k >= 1.0 ? 1.0 : -1.0;
    const double diffusion_variance = variance[row];
    const double inv_sqrt_two = 0.70710678118654752440;
    double value = 0.0;
    double vega = 0.0;
    for (int count = lane; count < terms; count += 32) {
        const double money_prob = exp(count * log_mean - mean - log_factorial[count]);
        const double share_prob = exp(count * log_share_mean - share_mean - log_factorial[count]);
        const double sd = sqrt(diffusion_variance + count * var_jump);
        const double d1 = (count * log_jump - mean * kbar - log_k) / sd + 0.5 * sd;
        const double d2 = d1 - sd;
        const double share_cdf = 0.5 * erfc(-sign * d1 * inv_sqrt_two);
        const double money_cdf = 0.5 * erfc(-sign * d2 * inv_sqrt_two);
        value += sign * (share_prob * share_cdf - k * money_prob * money_cdf);
        vega += share_prob * exp(-0.5 * d1 * d1) / (2.0 * sd);
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
        vega += __shfl_down_sync(0xffffffff, vega, offset);
    }
    if (lane == 0) {
        output[row] = value;
        output[rows + row] = 0.3989422804014327 * vega;
    }
}
"""


class _MertonMixture:
    def __init__(self, cupy, fallback, min_work):
        self.cupy = cupy
        self.fallback = fallback
        self.min_work = min_work
        self.kernel = cupy.RawKernel(_KERNEL, "merton", options=("--fmad=false",))
        self.geometry = ()
        self.device_geometry = ()
        self.factorials = {}
        self.stats = Counter()

    def __call__(self, strike, log_strike, maturity, variance, params):
        money_peak = params.lam * maturity.max()
        largest_mean = max(money_peak, money_peak * (1 + params.kbar))
        terms = int(poisson.isf(1e-14, largest_mean)) + 1
        if len(strike) * terms < self.min_work:
            self.stats["cpu_calls"] += 1
            return self.fallback(strike, log_strike, maturity, variance, params)
        self.stats["cuda_calls"] += 1
        self.stats["conditional_terms"] += len(strike) * terms
        cp = self.cupy
        arrays = strike, log_strike, maturity
        # PreparedPanel owns these read-only design arrays across all trial fits.
        if not self.geometry or any(before is not after for before, after in zip(self.geometry, arrays)):
            self.geometry = arrays
            self.device_geometry = tuple(cp.asarray(np.ascontiguousarray(a, dtype=np.float64)) for a in arrays)
        if terms not in self.factorials:
            self.factorials[terms] = cp.asarray(gammaln(np.arange(1, terms + 1)))
        output = cp.empty((2, len(strike)), dtype=cp.float64)
        blocks = (len(strike) + 7) // 8
        self.kernel(
            (blocks,), (256,),
            (*self.device_geometry, cp.asarray(np.ascontiguousarray(variance, dtype=np.float64)),
             self.factorials[terms], np.int32(len(strike)), np.int32(terms),
             np.float64(params.lam), np.float64(params.kbar), np.float64(np.log1p(params.kbar)),
             np.float64(params.delta**2), output),
        )
        return tuple(cp.asnumpy(output))


@contextmanager
def merton_cuda(*, device=0, min_work=100_000):
    """Offload deterministic variance jump pricing in this fitting process."""
    if device < 0 or min_work < 0:
        raise ValueError("CUDA device and minimum work must be nonnegative")
    try:
        import cupy
    except ImportError as error:
        raise RuntimeError("The Merton backend requires optional CuPy") from error
    if device >= cupy.cuda.runtime.getDeviceCount():
        raise RuntimeError(f"No CUDA device with index {device}")
    original = estimate._merton_time_value
    with cupy.cuda.Device(device):
        mixture = _MertonMixture(cupy, original, min_work)
        estimate._merton_time_value = mixture
        try:
            yield mixture.stats
        finally:
            estimate._merton_time_value = original
