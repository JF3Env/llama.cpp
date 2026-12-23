#!/bin/bash
# Build a libggml-sycl.so with a few sources compiled in a different way, to compare kernel variants.
# Usage: run.sh env DEFINE='NAME value' profiling/intel/variant.sh <name> <source below ggml/src/ggml-sycl>...
#   The other objects come from build-sycl (build.sh jit). Output: profiling/intel/results/variants/<name>/, for LD_LIBRARY_PATH.
set -e

name=$1
shift
out=$PWD/profiling/intel/results/variants/$name
lib=bin/libggml-sycl.so.1.3.0
objs=ggml/src/ggml-sycl/CMakeFiles/ggml-sycl.dir
mkdir -p "$out"
echo "#define $DEFINE" > "$out/variant.h"

compile() {
    local cmd
    cmd=$(ninja -C build-sycl -t commands -s "$objs/$1.o")
    cmd=${cmd//$objs\/$1.o/$out/$(basename "$1").o}
    (cd build-sycl && eval "$cmd -include $out/variant.h")
}
export -f compile
export out objs
printf '%s\n' "$@" | xargs -P "${JOBS:-4}" -I{} bash -ec 'compile {}'

link=$(ninja -C build-sycl -t commands -s "$lib")
for src in "$@"; do
    link=${link//$objs\/$src.o/$out/$(basename "$src").o}
done
(cd build-sycl && eval "${link//-o $lib/-o $out/libggml-sycl.so.1}")
rm "$out"/*.o "$out"/*.d
