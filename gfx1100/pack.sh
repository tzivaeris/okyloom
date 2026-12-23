#!/bin/bash
# Makes the ready archive: the server, the launcher and the ROCm 7 libraries they need, for a machine with no ROCm installed.
# usage: ROCM_WHEELS=... gfx1100/pack.sh ["gfx1100;gfx1101;gfx1102"]      the archive and its sha256 go to dist/
set -e
cd "$(dirname "$0")/.."
arch=${1:-gfx1100;gfx1101;gfx1102}
R=${ROCM_WHEELS:?set ROCM_WHEELS as for gfx1100/build.sh}
version=$(cat VERSION); name=okyloom-$version-linux-x86_64-rdna3; out=dist/$name
BUILD=build-pack PORTABLE=1 gfx1100/build.sh "$arch"
mkdir -p dist; rm -rf "dist/$name"
mkdir -p "$out"/{bin,lib/rocm_sysdeps/lib,lib/llvm/lib,licenses,models/templates}

for b in llama-server llama-bench llama-cli; do cp build-pack/bin/$b "$out/bin/"; done
for l in build-pack/bin/lib*.so*; do # each library once, under the name the others ask for
  so=$(readelf -d "$l" | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p'); [ -e "$out/lib/$so" ] || cp -L "$l" "$out/lib/$so"
done

# the ROCm libraries, starting from what ours name and from the one HIP opens by itself
C=$R/_rocm_sdk_core/lib; L=$R/_rocm_sdk_libraries_gfx110X_dgpu/lib
cp -L "$C/libamd_comgr.so.3" "$out/lib/"
while :; do
  added=; missing=
  for n in $(find "$out" -type f ! -path '*/library/*' \( -name '*.so*' -o -path '*/bin/*' \) -exec readelf -d {} + | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p' | sort -u); do
    [ -e "$out/lib/$n" ] || [ -e "$out/lib/rocm_sysdeps/lib/$n" ] || [ -e "$out/lib/llvm/lib/$n" ] && continue
    if   [ -e "$L/$n" ]; then cp -L "$L/$n" "$out/lib/"; added=1
    elif [ -e "$C/$n" ]; then cp -L "$C/$n" "$out/lib/"; added=1
    elif [ -e "$C/rocm_sysdeps/lib/$n" ]; then cp -L "$C/rocm_sysdeps/lib/$n" "$out/lib/rocm_sysdeps/lib/"; added=1
    elif [ -e "$C/llvm/lib/$n" ]; then cp -L "$C/llvm/lib/$n" "$out/lib/llvm/lib/"; added=1
    elif [ "$n" = libatomic.so.1 ]; then cp -L "$(gcc -print-file-name=$n)" "$out/lib/"; added=1
    else case $n in # what every system has
      libc.so.6|libm.so.6|libdl.so.2|librt.so.1|libpthread.so.0|ld-linux-x86-64.so.2|libstdc++.so.6|libgcc_s.so.1|libssl.so.3|libcrypto.so.3) ;;
      *) missing="$missing $n";;
    esac; fi
  done
  [ -n "$added" ] || break
done
[ -z "$missing" ] || { echo "no library found for:$missing"; exit 1; }
cp -r "$L/rocblas" "$L/hipblaslt" "$out/lib/"
find "$out" -type f ! -path '*/library/*' \( -name '*.so*' -o -path '*/bin/*' \) -exec strip --strip-unneeded {} +
chmod -R u+w,go-w "$out"

cp okyloom VERSION LICENSE "$out/"; cp gfx1100/README-archive.md "$out/README.md"; echo "${arch//;/ }" > "$out/targets"
cp models/templates/google-gemma-4-31B-it.jinja "$out/models/templates/"
cp licenses/* "$out/licenses/"
D=$R/_rocm_sdk_devel/share/doc
for d in hip hsa-rocr amd_comgr rocprofiler-register roctracer hipblas hipblaslt rocblas rocsolver rocroller; do
  f=$(ls "$D/$d"/LICENSE* | head -1); cp "$f" "$out/licenses/ROCm-$d.txt"
done
for d in numa1 elf1t64 drm2 zstd1 lzma5 atomic1; do cp "/usr/share/doc/lib$d/copyright" "$out/licenses/lib$d.txt"; done
cp /usr/share/doc/zlib1g/copyright "$out/licenses/zlib.txt"; cp /usr/share/doc/libbz2-1.0/copyright "$out/licenses/bzip2.txt"
cp /usr/share/common-licenses/{GPL-2,GPL-3,LGPL-2.1,LGPL-3} "$out/licenses/"
cat > "$out/licenses/README.txt" <<T
Okyloom and llama.cpp: MIT (LICENSE).
The ROCm libraries are AMD's own builds, unchanged but for their debug symbols, from the Python wheels of
$(ls -d "$R"/rocm_sdk_*.dist-info | sed 's|.*/||; s|\.dist-info||; s|^|  |')
Their source, and that of the system libraries built with them (lib/rocm_sysdeps): https://github.com/ROCm/TheRock
numactl (LGPL-2.1) and elfutils (LGPL-3 or GPL-2) are separate shared libraries there and can be replaced by your own.
T

# nothing of the machine that built it may be inside
if grep -rlaE "$HOME|$(whoami)" "$out"; then echo "the files above name this machine"; exit 1; fi
need=$(find "$out" -type f ! -path '*/library/*' \( -name '*.so*' -o -path '*/bin/*' \) -exec objdump -T {} + | grep -oE 'GLIBC(XX)?_[0-9.]+' | sort -Vu)
echo "needs $(echo "$need" | grep 'GLIBC_' | tail -1) and $(echo "$need" | grep GLIBCXX | tail -1)"
tar --sort=name --owner=0 --group=0 --numeric-owner -C dist -c "$name" | nice -n 10 xz -T0 -6 > "$out.tar.xz"
(cd dist && sha256sum "$name.tar.xz" | tee "$name.tar.xz.sha256"); du -sh "$out" "$out.tar.xz"
