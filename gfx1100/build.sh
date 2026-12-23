#!/bin/bash
# Builds the server, bench and cli for RDNA3 (gfx1100 by default) with a ROCm 7 SDK from Python wheels.
# ROCM_WHEELS: the site-packages holding _rocm_sdk_devel, _rocm_sdk_core and _rocm_sdk_libraries_gfx110X_dgpu.
# usage: gfx1100/build.sh [gfx1100|gfx1101|gfx1102] (JOBS=12 by default; several targets: "gfx1100;gfx1101")
# BUILD: the build folder (build). PORTABLE=1: for other machines too (any CPU with AVX2, glibc 2.35, libraries found in ../lib,
# no paths of this machine inside); gfx1100/pack.sh uses it.
set -e
cd "$(dirname "$0")/.."
arch=${1:-gfx1100}
B=${BUILD:-build}
R=${ROCM_WHEELS:?set ROCM_WHEELS to the site-packages folder holding the ROCm SDK wheels (_rocm_sdk_devel)}
[ -d "$R/_rocm_sdk_devel" ] || { echo "no ROCm SDK wheels in $R (set ROCM_WHEELS)"; exit 1; }
export PATH="$R/cmake/data/bin:$R/../../../bin:$R/_rocm_sdk_devel/bin:$R/_rocm_sdk_devel/llvm/bin:$PATH"
export ROCM_PATH=$R/_rocm_sdk_devel HIP_PATH=$R/_rocm_sdk_devel HIP_PLATFORM=amd
export HIP_DEVICE_LIB_PATH=$R/_rocm_sdk_devel/lib/llvm/amdgcn/bitcode
export LD_LIBRARY_PATH="$R/_rocm_sdk_core/lib:$R/_rocm_sdk_libraries_gfx110X_dgpu/lib:${LD_LIBRARY_PATH:-}"
flags="-I$R/_rocm_sdk_devel/include --rocm-device-lib-path=$HIP_DEVICE_LIB_PATH"; more=()
if [ -n "$PORTABLE" ]; then
  mkdir -p "$B"
  g++ -O2 -fPIC -c gfx1100/compat.cpp -o "$B/compat.o" && rm -f "$B/libcompat.a" && ar rcs "$B/libcompat.a" "$B/compat.o"
  map="-ffile-prefix-map=$PWD/= -ffile-prefix-map=$R/="
  flags="$flags $map"
  more=(-DGGML_NATIVE=OFF -DGGML_OPENMP=OFF "-DCMAKE_C_FLAGS=$map" "-DCMAKE_CXX_FLAGS=$map" -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--wrap=fmod -DCMAKE_EXE_LINKER_FLAGS=-Wl,--wrap=fmod
        "-DCMAKE_CXX_STANDARD_LIBRARIES=$PWD/$B/libcompat.a" "-DCMAKE_HIP_STANDARD_LIBRARIES=$PWD/$B/libcompat.a"
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib;$ORIGIN')
fi
cmake -S . -B "$B" -G Ninja -DGGML_HIP=ON "-DAMDGPU_TARGETS=$arch" "-DCMAKE_HIP_ARCHITECTURES=$arch" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=$R/_rocm_sdk_devel/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R/_rocm_sdk_devel \
  -DCMAKE_HIP_FLAGS="$flags" "${more[@]}" \
  -DGGML_HIP_NO_VMM=ON -DLLAMA_CURL=OFF > "$B-config.log" 2>&1 || { echo "configure failed: $B-config.log"; exit 1; }
nice -n 10 cmake --build "$B" -j "${JOBS:-12}" --target ${TARGETS:-llama-server llama-bench llama-cli} > "$B.log" 2>&1 \
  && echo "$R" > "$B/rocm-wheels" && echo "${arch//;/ }" > "$B/targets" && echo "built: $B/bin" || { echo "build failed: $B.log"; exit 1; }
