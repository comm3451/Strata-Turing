#!/usr/bin/env bash
# Build the Turing (sm_75) optimized Strata v0.2.49 NemoChonk engine (`ncx`).
# Uses the project-local .turing/toolchain if present, or falls back to system nvcc/g++/cmake/ninja.
#
# Usage:
#   bash tools/build_nemochonk_turing.sh
#   BUILD_DIR=build/custom JOBS=8 bash tools/build_nemochonk_turing.sh
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
build_dir="${BUILD_DIR:-$repo_root/build/ncx-turing}"
jobs="${JOBS:-$(nproc)}"
cuda_arch="${CUDA_ARCH:-75-real}"

cmake_args=(
    -S "$repo_root/engine/src/nemochonk"
    -B "$build_dir"
    -DCMAKE_BUILD_TYPE=Release
    "-DCMAKE_CUDA_ARCHITECTURES=$cuda_arch"
)

if command -v ninja >/dev/null 2>&1 || [[ -x "$repo_root/.turing/toolchain/bin/ninja" ]]; then
    cmake_args+=(-G Ninja)
fi

if [[ -x "$repo_root/.turing/toolchain/bin/nvcc" ]]; then
    export PATH="$repo_root/.turing/toolchain/bin:$PATH"
    cmake_args+=(
        -DCMAKE_C_COMPILER=x86_64-conda-linux-gnu-gcc
        -DCMAKE_CXX_COMPILER=x86_64-conda-linux-gnu-g++
        -DCMAKE_CUDA_COMPILER=nvcc
        -DCMAKE_CUDA_HOST_COMPILER=x86_64-conda-linux-gnu-g++
        "-DCUDAToolkit_ROOT=$repo_root/.turing/toolchain"
    )
    echo "[build_nemochonk_turing] Using project-local toolchain: $repo_root/.turing/toolchain"
else
    echo "[build_nemochonk_turing] Using system CUDA/C++ toolchain ($(command -v nvcc || echo 'nvcc not found'))"
fi

cmake "${cmake_args[@]}"
cmake --build "$build_dir" --target ncx -j "$jobs"
ln -sf ncx "$build_dir/strata-nemochonk"

echo "[build_nemochonk_turing] Built: $build_dir/ncx (symlink: $build_dir/strata-nemochonk)"
