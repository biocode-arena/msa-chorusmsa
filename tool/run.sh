#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.fasta> <out.afa> [threads]" >&2
    exit 1
fi
IN_FASTA="$1"
OUT_AFA="$2"
THREADS="${3:-8}"
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$DIR/chorus_msa" ]; then
    "$DIR/build.sh" >&2
fi
mkdir -p "$(dirname "$OUT_AFA")"
export OMP_NUM_THREADS="$THREADS"
exec "$DIR/chorus_msa" "$IN_FASTA" "$OUT_AFA" "$THREADS"
