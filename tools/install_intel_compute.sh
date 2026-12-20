#!/bin/sh
# Installs Intel's newest compute-runtime release from GitHub (the Dockerfile's stages run it): the .deb packages its
# release notes list - compute-runtime, gmmlib and the IGC it was built with - checked against the release's sha256
# file where it covers them. The engine needs 26.44.40734 or newer (ocloc 26.40 miscompiles the int8 KV cache's sign
# flips). For a GitHub release newer than the graphics PPA's: the Dockerfile pins the PPA's packages by version
# (INTEL_COMPUTE_VERSION and the rest), and the host takes those same versions. Without a tag the newest release.
#   install_intel_compute.sh all [tag]       ocloc, OpenCL and Level Zero drivers, IGC (the build)
#   install_intel_compute.sh runtime [tag]   the Level Zero driver and what it needs (running the engine)
set -eu
set_name=${1:?all or runtime}
tag=${2:-}
api=https://api.github.com/repos/intel/compute-runtime/releases
if [ -n "$tag" ]; then url="$api/tags/$tag"; else url="$api/latest"; fi
dir=$(mktemp -d)
cd "$dir"
curl -fsSL "$url" -o release.json
# The release notes' install steps name every package URL, IGC's included; the dbgsym packages are skipped.
grep -o 'https://github.com/intel/[a-z-]*/releases/download/[^ "\\]*\.deb' release.json | sort -u > urls
sum=$(grep -o 'https://github.com/intel/compute-runtime/releases/download/[^ "\\]*\.sum' release.json | head -n 1)
[ -s urls ] && [ -n "$sum" ] || { echo "install_intel_compute.sh: no package list in $url" >&2; exit 1; }
if [ "$set_name" = runtime ]; then
  grep -E '/(libze-intel-gpu1|libigdgmm12|intel-igc-core-2)_' urls > keep || true
  mv keep urls
fi
while read -r u; do curl -fsSLO "$u"; done < urls
curl -fsSLO "$sum"
sha256sum -c --ignore-missing "$(basename "$sum")"
echo "install_intel_compute.sh: $(grep -o '"tag_name": *"[^"]*"' release.json)"
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ./*.deb
cd / && rm -rf "$dir"
