"""Optional FP64 CUDA projection for the existing Fourier quadrature."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np

from .estimate import _FourierGroup


def source_hashes():
    source = Path(__file__).parent
    names = ("cuda_estimate.py", "cuda_benchmark.py", "estimate.py", "pricing.py", "joint_fit.py")
    return {f"src/{name}": sha256((source / name).read_bytes()).hexdigest() for name in names}


def device_metadata(device):
    import cupy

    hardware = cupy.cuda.runtime.getDeviceProperties(device)
    name = hardware["name"]
    return dict(device=name.decode() if isinstance(name, bytes) else name,
                compute_capability=f"{hardware['major']}.{hardware['minor']}", cupy=cupy.__version__,
                cuda_driver=cupy.cuda.runtime.driverGetVersion(), cuda_runtime=cupy.cuda.runtime.runtimeGetVersion())


@dataclass(frozen=True)
class _Layout:
    rows: object
    inverse: object
    strike_cols: object
    time_weights: object
    strike_weights: object
    sqrt_strike: object
    log_strike: object


class _CudaProjection:
    """Keep the original CPU quadrature and interpolation decisions."""

    def __init__(self, xp, min_work, cache_bytes):
        self.xp = xp
        self.min_work = min_work
        self.cache_bytes = cache_bytes
        self.stats = Counter()
        self.layouts = WeakKeyDictionary()
        self.phases = OrderedDict()
        self.phase_bytes = 0

    def _layout(self, group):
        layout = self.layouts.get(group)
        if layout is None:
            lengths = np.array([len(rows) for rows in group.rows_by_state])
            valid = np.arange(lengths.max()) < lengths[:, None]
            rows = np.zeros(valid.shape, dtype=np.intp)
            rows[valid] = np.concatenate(group.rows_by_state)
            inverse = np.empty(len(group.strike_col), dtype=np.intp)
            inverse[rows[valid]] = np.flatnonzero(valid)
            cols = group.strike_col[rows]
            time_weights = valid[..., None].astype(float)
            if group.time_weights is not None:
                time_weights = valid[..., None] * group.time_weights[rows]
            strike_weights = (self.xp.asarray(group.strike_projection.weights[cols])
                              if group.strike_projection is not None else None)
            layout = _Layout(self.xp.asarray(rows), self.xp.asarray(inverse), self.xp.asarray(cols),
                             self.xp.asarray(time_weights), strike_weights,
                             self.xp.asarray(group.sqrt_strike[cols]),
                             self.xp.asarray(group.log_strike[cols]))
            self.layouts[group] = layout
        return layout

    def _matrix(self, group, u, phase, node_phase, layout, dense=False):
        key = id(u), dense, node_phase is not None
        cached = self.phases.get(key)
        if cached is not None:
            self.phases.move_to_end(key)
            return cached[1]

        xp = self.xp
        if node_phase is not None:
            matrix = xp.asarray(node_phase)
        elif dense:
            matrix = xp.asarray(phase)
        elif phase is None:
            matrix = xp.exp(-1j * layout.log_strike[..., None] * xp.asarray(u))
        else:
            matrix = xp.asarray(phase)[layout.strike_cols]
        while self.phase_bytes + matrix.nbytes > self.cache_bytes and self.phases:
            _, (_, removed) = self.phases.popitem(last=False)
            self.phase_bytes -= removed.nbytes
        # Retain the host rule to prevent reuse of its object id after eviction.
        self.phases[key] = u, matrix
        self.phase_bytes += matrix.nbytes
        return matrix

    def _eligible(self, group, u, node_phase, outputs):
        work = len(group.state_row) * len(group.maturity) * len(u) * outputs
        # Irregular panels use padded state batches. Leave exceptionally large
        # batches to the CPU's bounded direct blocks.
        padded = len(group.state) * max(map(len, group.rows_by_state))
        nodes = len(u) if node_phase is None else node_phase.shape[-1]
        return work >= self.min_work and padded * nodes * 16 <= self.cache_bytes

    def project(self, fallback, group, kernels, u, phase, node_phase):
        outputs, states, maturities, frequencies = kernels.shape
        if not self._eligible(group, u, node_phase, outputs):
            self.stats["project_cpu"] += 1
            return fallback(group, kernels, u, phase, node_phase)
        self.stats["project_cuda"] += 1
        xp = self.xp
        layout = self._layout(group)
        dense = group.dense and phase is not None and group.time_weights is None
        matrix = self._matrix(group, u, phase, node_phase, layout, dense)
        kernels = xp.asarray(kernels)
        if dense:
            full = (kernels[:, :, 0] @ matrix.T).real
            rows = layout.inverse
            state = rows // layout.rows.shape[1]
            col = layout.strike_cols.reshape(-1)[rows]
            return xp.asnumpy(full[:, state, col] * layout.sqrt_strike.reshape(-1)[rows])
        if node_phase is None:
            basis = kernels.transpose(1, 3, 0, 2).reshape(states, frequencies, outputs * maturities)
            at_trades = (matrix @ basis).real.reshape(states, -1, outputs, maturities)
            projected = xp.einsum("sbot,sbt->sbo", at_trades, layout.time_weights)
        else:
            rank = matrix.shape[-1]
            at_nodes = (kernels @ matrix).real
            basis = at_nodes.transpose(1, 2, 0, 3).reshape(states, maturities, outputs * rank)
            at_trades = (layout.time_weights @ basis).reshape(states, -1, outputs, rank)
            projected = xp.einsum("sbor,sbr->sbo", at_trades, layout.strike_weights)
        result = (projected * layout.sqrt_strike[..., None]).reshape(-1, outputs)
        return xp.asnumpy(result[layout.inverse].T)

    def adjoint(self, fallback, group, u, phase, node_phase, weighted):
        if not self._eligible(group, u, node_phase, 1):
            self.stats["adjoint_cpu"] += 1
            return fallback(group, u, phase, node_phase, weighted)
        self.stats["adjoint_cuda"] += 1
        xp = self.xp
        layout = self._layout(group)
        matrix = self._matrix(group, u, phase, node_phase, layout)
        weights = (xp.asarray(weighted)[layout.rows, None] * layout.time_weights).transpose(0, 2, 1)
        if node_phase is not None:
            return xp.asnumpy((weights @ layout.strike_weights) @ matrix.T)
        return xp.asnumpy(weights @ matrix)


@contextmanager
def _activate(backend):
    project, adjoint = _FourierGroup._project, _FourierGroup._adjoint

    def project_cuda(group, kernels, u, phase, node_phase):
        return backend.project(project, group, kernels, u, phase, node_phase)

    def adjoint_cuda(group, u, phase, node_phase, weighted):
        return backend.adjoint(adjoint, group, u, phase, node_phase, weighted)

    _FourierGroup._project, _FourierGroup._adjoint = project_cuda, adjoint_cuda
    try:
        yield backend.stats
    finally:
        _FourierGroup._project, _FourierGroup._adjoint = project, adjoint


@contextmanager
def cuda_projection(*, device=0, min_work=1_000_000, cache_mib=256):
    """Enable CUDA within one process. Install optional CuPy for NVIDIA CUDA.

    Use a single fitting process on one device. Enter independently inside
    spawned workers if using several GPUs. CUDA contexts do not survive fork.
    """
    if device < 0 or min_work < 0 or cache_mib < 1:
        raise ValueError("CUDA device and minimum work must be nonnegative and cache size positive")
    try:
        import cupy
    except ImportError as error:
        raise RuntimeError("CUDA projection requires an optional CuPy installation") from error
    if device >= cupy.cuda.runtime.getDeviceCount():
        raise RuntimeError(f"No CUDA device with index {device}")
    with cupy.cuda.Device(device), _activate(_CudaProjection(cupy, min_work, cache_mib * 2**20)) as stats:
        yield stats
