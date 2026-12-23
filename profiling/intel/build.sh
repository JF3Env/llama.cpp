#!/bin/bash
# Build the SYCL backend inside the image (run through profiling/intel/run.sh).
# Usage: build.sh jit   -> build-sycl, SPIR-V compiled by the driver for the GPU present (iGPU or Arc)
#        build.sh bmg   -> build-sycl-bmg, ahead-of-time for Arc B-series (BMG-G31), no device needed
set -e

profile=${1:-jit}
jobs=${JOBS:-8}

common=(
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER=icx
    -DCMAKE_CXX_COMPILER=icpx
    -DGGML_SYCL=ON
    -DGGML_SYCL_F16=ON
    -DGGML_NATIVE=ON
    -DLLAMA_BUILD_TESTS=ON
    -DLLAMA_OPENSSL=OFF
)

case $profile in
    jit) dir=build-sycl;     extra=() ;;
    bmg) dir=build-sycl-bmg; extra=(-DGGML_SYCL_DEVICE_ARCH=bmg_g31) ;;
    *)   echo "unknown profile: $profile" >&2; exit 1 ;;
esac

cmake -S . -B "$dir" "${common[@]}" "${extra[@]}"
nice -n 19 cmake --build "$dir" -j "$jobs" ${TARGETS:+--target $TARGETS}
