# Historical analysis runtime

Use the project’s Python 3.12 environment from the repository root. The dependency pins are in `requirements.txt`. Keep the market archive in `data/` and run each design in its own directory under `results/`. See the [historical launcher](../README.md#historical-sample) for the time limit and stage selection.

A server installation can use an archive of a committed revision. Include the tracked paths below with the original layouts. Record the revision and the SHA-256 of the archive on the sender. Verify the SHA-256 on the server before extracting the archive.

```sh
git archive --format=tar.gz -o paper8-runtime.tar.gz HEAD -- \
  README.md DEVIATIONS.md Makefile requirements.txt config.yaml docs slides src tests \
  data/paper_digitized results/btc_20261204/simulations results/constrained_recovery
sha256sum paper8-runtime.tar.gz
```

Verify the frozen calendar, original simulation evidence, and constrained size recovery before spending the server time on market fits. This check also works in a verified archive without a Git directory. The scientific checks use the recorded configuration, source, and result hashes. A `False` recovery result is a scientific outcome which keeps constrained jump size unavailable.

```sh
python - <<'PY'
import yaml
from src.forward_sensitivity import _verified_recovery
from src.historical_design import COMPARISON_CONFIG, HISTORICAL_CONFIG, ROOT
from src.run_analysis import verify_preregistration, verify_simulations

frozen = ROOT / HISTORICAL_CONFIG
config = yaml.safe_load(frozen.read_text())
verify_preregistration(frozen, ROOT)
verify_simulations(ROOT / 'results/btc_20261204/simulations', config, frozen, ROOT)
print('Constrained size recovery:', _verified_recovery(ROOT / 'results/constrained_recovery', ROOT / COMPARISON_CONFIG)[0])
PY
python -m pytest -q tests/test_pricing.py
```

The market archive, public trade inputs, and compute checkpoints are handled on the server. An uploaded source archive contains the scientific runtime and the small tracked simulation artifacts.

For GPU runs, pass a same-device FP64 benchmark JSON as `--cuda-validation` and use a `cuda-` run ID. The launcher checks SV and SVJD speedups. `--cuda-jobs` bounds the worker count and `--cuda-memory-mib` caps each CuPy memory pool. The CUDA CLI checks available VRAM before fitting. The run writes its validation digest and hardware in `cuda_provenance.json` and writes live CPU/GPU dispatch counts by process under `cuda_dispatch/`. These counts measure the actual market fits. Benchmark speedups are measured on synthetic input.
