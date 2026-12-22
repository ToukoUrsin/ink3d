#!/bin/sh
# CPU tests in a fresh virtualenv (no GPU, no weights; the gpu-marked test skips). Tiny tensors only.
# Installs the pinned versions of requirements.txt (the versions in the docker image; torch from the CPU wheel index).
# The abandoned student path's tests (dev/student/test_student.py, slow on CPU) are not run here; add them with:
#   sh run_tests.sh dev/student
# The same tests in the image itself (no install): docker run --rm --entrypoint python ink3d -m pytest -q tests
set -e
cd "$(dirname "$0")"
python3 -m venv /tmp/v >/dev/null 2>&1 || python3 -m venv --without-pip /tmp/v
/tmp/v/bin/python -m pip -q install --upgrade pip >/dev/null 2>&1 || true
TORCH=$(sed -n 's/^torch==//p' requirements.txt)
/tmp/v/bin/pip -q install --index-url https://download.pytorch.org/whl/cpu "torch==$TORCH" >/dev/null
/tmp/v/bin/pip -q install -r requirements.txt >/dev/null
/tmp/v/bin/python -c "import torch,zarr,scipy;print('torch',torch.__version__,'zarr',zarr.__version__,'scipy',scipy.__version__)"
/tmp/v/bin/python -m pytest -q -x tests "$@" 2>&1 | tail -40
