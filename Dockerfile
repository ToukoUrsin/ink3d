# ink3d: one-command reproduction of the 3D Ink Prize entry on an NVIDIA GPU host (driver >= 550, nvidia-container-toolkit;
# tested on L40S 46 GB only).
#   docker build -t ink3d .
#   docker run --rm --gpus all -v $PWD/out:/out ink3d            # tests + #2877 bench + infer.py on the #2877 tiles + table (env/repro.sh)
#   docker run --rm --gpus all -v $PWD/out:/out ink3d clean      # second benchmark (PHerc1447 / PHerc0846A), bench/clean/run_clean.sh
#   docker run --rm --gpus all -v $PWD/out:/out ink3d infer --volume URL --umbilicus umb.json --zroi Z0 Z1 --out /out/ink.zarr
#      (the entry: --mode entry (reader-v3) and --seamless are the defaults (--no-seamless turns it off, not the entry), --block 1024
#       the default; the voxel spacing is read from the volume; output = OME-Zarr group with arrays ink and coverage, see
#       ink3d/infer.py)
#   docker run --rm --gpus all -v $PWD/out:/out ink3d reserved PHerc0211 --workers 4 --out /out   # or: reserved all --dry-run
#      (the entry on a reserved region: volume, umbilicus file and 128-aligned z range from data/reserved_manifest.json;
#       env/run_reserved.sh, which also runs on the host with plain bash and prints / runs the docker commands)
#   docker build --build-arg WITH_ARGUS=1 -t ink3d .
#      (optional, NOT needed by the entry: also fetch argus-v3 (ruiconte/argus-v3, MIT; not named on the prize page, its
#       label teachers' training data undocumented) for the alternative modes alt_argus* and the report-only argus-v3 rows
#       of the repro / clean benchmarks. Default 0: the image holds only the entry's weights, and every default command
#       (repro, clean, infer, reserved) runs without argus-v3.)
#   docker build --build-arg WEIGHTS_MIRROR=URL -t ink3d .
#      (optional: base URL of a mirror of the MIT weight files reader-v3.pth, atlas-mini-h.safetensors (and argus-v3.pth for
#       WITH_ARGUS=1); they are attached to this repository's GitHub release as that mirror, so URL is the
#       release's download URL, .../releases/download/TAG. A file is fetched from URL/<file name> only when its upstream
#       Hugging Face download fails; the sha256 checks are the same. The DINOvol backbone always comes from scrollprize.)
# Pinned: base image digest (as resolved by the r12 build), villa commit, pip packages outside villa's uv lock, weight
# files (sha256 checked below; argus-v3, when fetched, against ARGUS_SHA256, measured 18.12.2026). incrop-3d-ink @ bbb3794 is vendored
# in third_party/. After the weights are fetched the image runs with HF_HUB_OFFLINE=1: every weight is read from the
# local cache at its pinned revision (ink3d/teachers.py REVISIONS), nothing is resolved over the network at inference.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97
ENV DEBIAN_FRONTEND=noninteractive HOME=/root
# no GPU at build time: name the CUDA architectures (A100, A10/RTX30, L40S/RTX40, H100) instead of CMake's sm_52 default
ENV CUDAARCHS="80;86;89;90" CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=80;86;89;90" TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
RUN apt-get update -qq && apt-get install -y -qq sudo curl git ca-certificates python3 && rm -rf /var/lib/apt/lists/*
# villa (ScrollPrize, MIT) @ f182f60 with its C++ readers; ~20 min
COPY env/setup_gpu_jammy.sh /tmp/setup_gpu_jammy.sh
RUN bash /tmp/setup_gpu_jammy.sh && rm -rf /tmp/concurrentqueue /tmp/c-blosc2 /tmp/tiff-4.7.0 /root/.cache/uv
RUN /root/.local/bin/uv pip install -q --python /root/villa/vesuvius/.venv/bin/python numba==0.66.0 safetensors==0.8.0
# Grudgeboy/incrop-3d-ink (MIT) @ bbb3794: surface + sheet splitting, vendored in third_party/incrop-3d-ink
COPY third_party/incrop-3d-ink /opt/ink3d/third_party/incrop-3d-ink
ENV PATH=/root/villa/vesuvius/.venv/bin:/root/.local/bin:$PATH INK3D_CACHE=/root/weights INCROP_DIR=/opt/ink3d/third_party/incrop-3d-ink \
    PYTHONPATH=/root/villa/dinovol:/opt/ink3d OMP_NUM_THREADS=4
# public allowed weights: atlas-mini-h-allowed, reader-v3, DINOvol backbone (incrop-3d-ink fetch_weights.py), and only with
# WITH_ARGUS=1 argus-v3 @ dc8eaad, by env/fetch_weights.sh (upstream first; WEIGHTS_MIRROR, when set, for a failed upstream
# download of the MIT files). Every file is checked there against docs/weights_sha256.txt; argus-v3 against ARGUS_SHA256.
ARG WITH_ARGUS=0
ARG ARGUS_SHA256="2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"
ARG WEIGHTS_MIRROR=""
COPY docs/weights_sha256.txt /tmp/weights_sha256.txt
COPY env/fetch_weights.sh /tmp/fetch_weights.sh
RUN WEIGHTS=/root/weights SUMS=/tmp/weights_sha256.txt ARGUS_REV=dc8eaad65adda3722a8c57d93fb5cb98811e845b \
    ARGUS_SHA256="$ARGUS_SHA256" WEIGHTS_MIRROR="$WEIGHTS_MIRROR" WITH_ARGUS="$WITH_ARGUS" bash /tmp/fetch_weights.sh
RUN /root/.local/bin/uv pip install -q --python /root/villa/vesuvius/.venv/bin/python pytest==9.2.0 pillow==11.3.0
# weights are in /root/weights now: from here on the Hugging Face hub is never contacted (pinned revisions from the cache)
ENV HF_HUB_OFFLINE=1
COPY . /opt/ink3d
WORKDIR /opt/ink3d
ENTRYPOINT ["bash", "env/repro.sh"]
