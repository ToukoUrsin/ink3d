#!/bin/bash
# Fetch the entry's weights into ${WEIGHTS:-/root/weights} and check them (run by the Dockerfile at build time).
#   upstream: reader-v3.pth, atlas-mini-h.safetensors and the DINOvol backbone by incrop-3d-ink's fetch_weights.py
#             (Hugging Face: domenicor046/reader-v3, AlexSychovUN/atlas-mini-h-allowed, scrollprize; pinned commits),
#             argus-v3.pth from ruiconte/argus-v3 @ ARGUS_REV into the Hugging Face cache layout the image reads offline,
#             ONLY when WITH_ARGUS=1 (default 0: the entry does not use argus-v3; only the alternative modes alt_argus* and
#             the report-only argus-v3 benchmark rows do).
#   WEIGHTS_MIRROR (optional base URL, empty = upstream only): when an upstream download fails, the same file name is
#             fetched from ${WEIGHTS_MIRROR}/<file name> instead. The mirror holds the MIT files (reader-v3.pth,
#             atlas-mini-h.safetensors, argus-v3.pth), attached to the GitHub release of this repository. The DINOvol
#             backbone is not mirrored: it always comes from scrollprize (only the 256 MB backbone is read from its
#             checkpoint, by HTTP range requests).
# The checks are the same whichever source a file came from: fetch_weights.py checks each file it keeps, then every
# file against docs/weights_sha256.txt (SUMS) and argus-v3.pth (when fetched) against ARGUS_SHA256; any mismatch fails the build.
set -euo pipefail
W=${WEIGHTS:-/root/weights}
M=${WEIGHTS_MIRROR:-}
SUMS=${SUMS:-/tmp/weights_sha256.txt}
ARGUS_REV=${ARGUS_REV:-dc8eaad65adda3722a8c57d93fb5cb98811e845b}
ARGUS_SHA256=${ARGUS_SHA256:-}
WITH_ARGUS=${WITH_ARGUS:-0}
mkdir -p "$W"

mirror() {  # $1 = file name, $2 = destination path
  [ -n "$M" ] || { echo "upstream download of $1 failed and WEIGHTS_MIRROR is not set" >&2; return 1; }
  echo "upstream download of $1 failed: fetching ${M%/}/$1"
  mkdir -p "$(dirname "$2")"
  curl -fsSL --retry 4 -o "$2.part" "${M%/}/$1" && mv "$2.part" "$2"
}

# reader-v3, atlas-mini-h, DINOvol backbone. fetch_weights.py keeps only files that match its checksums and skips files
# that are already there and match, so after the mirror has supplied the MIT files the second call only checks them and
# fetches the backbone from scrollprize.
if ! python "$INCROP_DIR/fetch_weights.py" --out "$W"; then
  for f in reader-v3.pth atlas-mini-h.safetensors; do
    if ! (cd "$W" && grep -F "./$f" "$SUMS" | sha256sum -c --status 2>/dev/null); then mirror "$f" "$W/$f"; fi
  done
  python "$INCROP_DIR/fetch_weights.py" --out "$W"
fi

cd "$W" && sha256sum -c "$SUMS"

# argus-v3 at its pinned revision, in the Hugging Face cache layout (ink3d/teachers.py hf_file reads it offline); only
# with WITH_ARGUS=1
if [ "$WITH_ARGUS" != 1 ]; then
  echo "WITH_ARGUS=$WITH_ARGUS: argus-v3 not fetched (the entry does not use it; build with --build-arg WITH_ARGUS=1 for the alt_argus modes)"
  exit 0
fi
A="$W/models--ruiconte--argus-v3/snapshots/$ARGUS_REV/argus-v3.pth"
if ! python -c "from huggingface_hub import hf_hub_download as d; print(d('ruiconte/argus-v3', 'argus-v3.pth', revision='$ARGUS_REV', cache_dir='$W'))"; then
  mirror argus-v3.pth "$A"
fi
A=$(readlink -f "$A")
if [ -n "$ARGUS_SHA256" ]; then echo "$ARGUS_SHA256  $A" | sha256sum -c; else echo "WARNING: ARGUS_SHA256 not set, argus-v3.pth not verified"; fi
