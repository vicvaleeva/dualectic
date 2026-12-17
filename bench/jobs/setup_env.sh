#!/bin/bash
# Python environment of the Slurm jobs, made once on a login node (needs the network):
#     bash bench/jobs/setup_env.sh
# Makes the virtual environment ~/venv-dualectic (DUALECTIC_VENV elsewhere) that the jobs activate;
# the package is imported from the clone. torch (a CUDA build), numpy, scipy, ase >= 3.30 and
# mpmath from the cluster's wheels; warp-lang >= 1.14 (optional, Apache-2.0) from any index.
set -euo pipefail
VENV=${DUALECTIC_VENV:-$HOME/venv-dualectic}

set +u  # some module systems and activate scripts read unset variables
module load StdEnv/2023 python/3.11
virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
set -u

pip install --no-index --upgrade pip
pip install --no-index torch numpy 'scipy>=1.15' mpmath
pip install --no-index 'ase>=3.30' || pip install 'ase>=3.30'
pip index versions warp-lang || echo "pip cannot list the versions of warp-lang it can reach"
pip install 'warp-lang>=1.14' || echo "warp-lang could not be installed: the PyTorch kernels are used"
python - <<'PY'
import importlib.metadata
import importlib.util

import ase
import mpmath
import numpy
import scipy
import torch

print("torch", torch.__version__, "CUDA build", torch.version.cuda)
print("numpy", numpy.__version__, "scipy", scipy.__version__, "ase", ase.__version__)
found = importlib.util.find_spec("warp") is not None
print("mpmath", mpmath.__version__, "warp-lang", found and importlib.metadata.version("warp-lang"))
major, minor = (int(v) for v in ase.__version__.split(".")[:2])
if (major, minor) < (3, 30):
    raise SystemExit(f"ase {ase.__version__} is older than 3.30, which simulations/ needs")
PY
