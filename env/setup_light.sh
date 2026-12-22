#!/bin/bash
# Light env for Track-B training/data building only (no villa C++): ~3 min. Plain torchrun; works on AWS DLAMI and GCP DL images.
set -ex
unset LD_LIBRARY_PATH
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
uv venv -q -p 3.12 ~/venv
uv pip install -q --python ~/venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -q --python ~/venv/bin/python numpy scipy "zarr>=3" fsspec aiohttp requests tifffile imagecodecs pytest
~/venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.device_count())"
