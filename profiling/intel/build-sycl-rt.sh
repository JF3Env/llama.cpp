#!/bin/bash
# Build the SYCL runtime and the Unified Runtime Level Zero adapters from $INTEL_SRC/intel-llvm.
# Run it in the image: profiling/intel/run.sh profiling/intel/build-sycl-rt.sh [reconfigure]
# Use the result with: SYCL_RT=local profiling/intel/run.sh <command>
set -e

INTEL_SRC=${INTEL_SRC:-/projects/intel-src}
SRC=$INTEL_SRC/intel-llvm
OUT=$INTEL_SRC/build-sycl-rt
JOBS=${JOBS:-8}
TARGETS=${TARGETS:-"sycl ur_loader ur_adapter_level_zero ur_adapter_level_zero_v2 xptifw sycl-ls"}

# a clean environment: the oneAPI variables (CPATH, CMAKE_PREFIX_PATH, ...) would mix its headers and libraries into the build
clean=(env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp CC=gcc CXX=g++)

if [[ ! -f $OUT/build.ninja || $1 == reconfigure ]]; then
    "${clean[@]}" python3 "$SRC/buildbot/configure.py" -o "$OUT" -t Release --no-assertions --disable-jit \
        --level_zero_adapter_version ALL \
        --l0-headers /usr/include/level_zero --l0-loader /usr/lib/x86_64-linux-gnu/libze_loader.so
fi

# shellcheck disable=SC2086
"${clean[@]}" nice -n 19 ninja -C "$OUT" -j "$JOBS" $TARGETS
