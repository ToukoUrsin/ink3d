#!/bin/bash
# One-shot GPU node setup (AWS Deep Learning Base AMI, Ubuntu 22.04, NVIDIA driver + CUDA). ~20 min, mostly the
# vc_reader/vc_object_store C++ build. Villa needs Python 3.14 and newer libtiff/blosc2/concurrentqueue than jammy has.
set -ex
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential cmake ninja-build pkg-config git zstd \
  libboost-dev libconcurrentqueue-dev nlohmann-json3-dev libsqlite3-dev libssl-dev libcurl4-openssl-dev zlib1g-dev \
  libblosc-dev liblz4-dev libzstd-dev libopencv-dev libopencv-contrib-dev libpng-dev libjpeg-dev libopenjp2-7-dev python3-dev
cd /tmp
# concurrentqueue pinned to a commit (HEAD of master on 18.12.2026)
[ -d concurrentqueue ] || (mkdir concurrentqueue && cd concurrentqueue && git init -q && git remote add origin https://github.com/cameron314/concurrentqueue \
  && git fetch -q --depth 1 origin f8ea55c7e889fe9ba009eee166283ea24a531001 && git checkout -q FETCH_HEAD)
(cd concurrentqueue && cmake -S . -B b -DCMAKE_INSTALL_PREFIX=/usr/local >/dev/null && sudo cmake --install b >/dev/null)
[ -d c-blosc2 ] || git clone -q --depth 1 -b v2.15.2 https://github.com/Blosc/c-blosc2
(cd c-blosc2 && cmake -S . -B b -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_FUZZERS=OFF -DCMAKE_INSTALL_PREFIX=/usr/local >/dev/null && cmake --build b -j"$(nproc)" >/dev/null && sudo cmake --install b >/dev/null)
[ -d tiff-4.7.0 ] || curl -sL https://download.osgeo.org/libtiff/tiff-4.7.0.tar.gz | tar xz
(cd tiff-4.7.0 && cmake -S . -B b -DCMAKE_INSTALL_PREFIX=/usr/local -Dtiff-docs=OFF -Dtiff-tests=OFF >/dev/null && cmake --build b -j"$(nproc)" >/dev/null && sudo cmake --install b >/dev/null)
sudo ldconfig
command -v uv || curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc CMAKE_PREFIX_PATH=/usr/local
[ -d ~/villa ] || (cd ~ && git clone -q --filter=blob:none https://github.com/ScrollPrize/villa.git && cd villa && git checkout -q f182f60)
cd ~/villa/vesuvius && uv sync --frozen --extra models --no-install-package volume-cartographer
# packages outside villa's uv lock, pinned (versions as resolved by the r12 image build; zarr/aiohttp/pytest: latest releases on 18.12.2026)
uv pip install -q --python .venv/bin/python nnunetv2==2.8.1 huggingface_hub==1.22.0 pytest==9.2.0 tifffile==2026.6.1 zarr==3.4.2 \
  fsspec==2026.6.0 aiohttp==3.14.5
.venv/bin/python -c "import torch, vc_reader, nnunetv2; print(torch.__version__, torch.cuda.is_available())"
