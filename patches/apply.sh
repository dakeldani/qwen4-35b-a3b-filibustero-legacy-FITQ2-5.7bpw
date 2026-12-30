#!/usr/bin/env bash
# Applies the recipe engine patches to the pinned TensorFold checkout.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
git -C "$ROOT/TensorFold" checkout -- .
git -C "$ROOT/TensorFold" apply "$ROOT/patches/0001-qwen4-allow-root-use-cache.patch"
git -C "$ROOT/TensorFold" apply "$ROOT/patches/0002-qwen4-cuda-fq4p5.patch"
