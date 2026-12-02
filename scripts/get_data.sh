#!/usr/bin/env bash
# Download the TEXMEX SIFT benchmark datasets into data/.
#   ./scripts/get_data.sh          -> siftsmall (10K vectors, ~5 MB)
#   ./scripts/get_data.sh sift     -> sift1M   (1M vectors, ~160 MB)
set -euo pipefail
name="${1:-siftsmall}"
mkdir -p data
cd data
if [ -d "$name" ]; then
  echo "data/$name already exists"
  exit 0
fi
curl -fL -O "ftp://ftp.irisa.fr/local/texmex/corpus/${name}.tar.gz"
tar -xzf "${name}.tar.gz"
rm "${name}.tar.gz"
ls "$name"
