#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
g++ -O3 -march=native -fno-math-errno -fno-trapping-math -funroll-loops -fopenmp -std=c++17 "$DIR/src/main.cpp" -o "$DIR/chorus_msa" || \
g++ -O3 -fno-math-errno -fno-trapping-math -fopenmp -std=c++17 "$DIR/src/main.cpp" -o "$DIR/chorus_msa"
