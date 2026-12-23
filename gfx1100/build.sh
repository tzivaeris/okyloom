#!/bin/bash
# Builds the server, bench and cli for RDNA3 (gfx1100 by default) with a ROCm 7 SDK from Python wheels.
# ROCM_WHEELS: the site-packages holding _rocm_sdk_devel, _rocm_sdk_core and _rocm_sdk_libraries_gfx110X_dgpu.
# usage: gfx1100/build.sh [gfx1100|gfx1101|gfx1102] (JOBS=12 by default)
set -e
cd "$(dirname "$0")/.."
arch=${1:-gfx1100}
R=${ROCM_WHEELS:?set ROCM_WHEELS to the site-packages folder holding the ROCm SDK wheels (_rocm_sdk_devel)}
[ -d "$R/_rocm_sdk_devel" ] || { echo "no ROCm SDK wheels in $R (set ROCM_WHEELS)"; exit 1; }
export PATH="$R/cmake/data/bin:$R/../../../bin:$R/_rocm_sdk_devel/bin:$R/_rocm_sdk_devel/llvm/bin:$PATH"
export ROCM_PATH=$R/_rocm_sdk_devel HIP_PATH=$R/_rocm_sdk_devel HIP_PLATFORM=amd
export HIP_DEVICE_LIB_PATH=$R/_rocm_sdk_devel/lib/llvm/amdgcn/bitcode
export LD_LIBRARY_PATH="$R/_rocm_sdk_core/lib:$R/_rocm_sdk_libraries_gfx110X_dgpu/lib:${LD_LIBRARY_PATH:-}"
cmake -S . -B build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=$arch -DCMAKE_HIP_ARCHITECTURES=$arch -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=$R/_rocm_sdk_devel/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R/_rocm_sdk_devel \
  -DCMAKE_HIP_FLAGS="-I$R/_rocm_sdk_devel/include --rocm-device-lib-path=$HIP_DEVICE_LIB_PATH" \
  -DGGML_HIP_NO_VMM=ON -DLLAMA_CURL=OFF > build-config.log 2>&1 || { echo "configure failed: build-config.log"; exit 1; }
nice -n 10 cmake --build build -j "${JOBS:-12}" --target ${TARGETS:-llama-server llama-bench llama-cli} > build.log 2>&1 \
  && echo "$R" > build/rocm-wheels && echo "built: build/bin" || { echo "build failed: build.log"; exit 1; }
