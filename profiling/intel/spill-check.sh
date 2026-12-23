#!/bin/bash
# Compile one ggml-sycl source ahead of time for one GPU and list the kernels that keep registers or arrays in memory.
# Usage: run.sh env DEVICE=adl-s profiling/intel/spill-check.sh <source below ggml/src/ggml-sycl>
#   DEFINE  'NAME value', a macro for a kernel variant
#   DEVICE  ocloc device name: bmg_g31 (Arc Pro B70, default), adl-s (UHD 770), dg2-g10 (Arc A770)
# Needs build-sycl-bmg configured (build.sh bmg). A kernel in the list can still be one that the backend never picks on
# that GPU: read the dispatch code before fixing it.
set -e

device=${DEVICE:-bmg_g31}
src=$1
out=$(mktemp -d)
trap 'rm -r "$out"' EXIT
obj=ggml/src/ggml-sycl/CMakeFiles/ggml-sycl.dir/$src.o

compile=$(ninja -C build-sycl-bmg -t commands -s "$obj")
echo "${DEFINE:+#define $DEFINE}" > "$out/variant.h"
(cd build-sycl-bmg && eval "${compile//-o $obj/-o $out/tu.o} -include $out/variant.h")

icpx -fsycl -shared -fPIC -fsycl-targets=spir64_gen \
    -Xsycl-target-backend=spir64_gen "-device $device -options '-ze-intel-greater-than-4GB-buffer-required -ze-opt-enable-auto-large-GRF-mode'" \
    "$out/tu.o" -o "$out/tu.so" > "$out/link.log" 2>&1 || { tail -20 "$out/link.log"; exit 1; }

python3 profiling/intel/spills.py "$out/tu.so"
