#!/bin/bash
# Run a command in the SYCL image with an Intel GPU of the host.
# Usage: profiling/intel/run.sh [command...]   (default: interactive bash)
# GPU=xe|i915|all picks the GPUs of the container (default: the Arc card, or the integrated GPU without one)
# The command waits until no other process has the GPU open (up to WAIT seconds, default 600; WAIT=0 does not check)
# SYCL_RT=local puts the local SYCL runtime build (build-sycl-rt) ahead of the oneAPI one
# MKL_CBWR defaults to AUTO: the reproducible mode of oneMKL, whose GPU gemm is not deterministic run to run otherwise
set -e

IMAGE=${IMAGE:-localhost/llama-sycl-dev:latest}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
# sources and local builds of the Intel runtime stack
INTEL_SRC=${INTEL_SRC:-/projects/intel-src}
MODELS=${MODELS:-/ai/models/llm}

# render nodes by driver: xe = Arc card, i915 = integrated GPU
declare -A nodes=()
for link in /dev/dri/by-path/*-render; do
    node=$(readlink -f "$link")
    driver=$(basename "$(readlink -f /sys/class/drm/$(basename "$node")/device/driver)")
    nodes[$driver]+="$node "
done

case ${GPU:-auto} in
    auto) passed=${nodes[xe]:-${nodes[i915]}} ;;
    all)  passed="${nodes[xe]} ${nodes[i915]}" ;;
    *)    passed=${nodes[$GPU]} ;;
esac
devices=()
for node in $passed; do
    devices+=(--device "$node")
done

# a display server keeps the integrated GPU open all the time: only the Arc card can be free
if [[ -n ${nodes[xe]} && " $passed " == *" ${nodes[xe]% } "* ]]; then
    for ((waited = 0; waited < ${WAIT:-600}; waited += 5)); do
        users=$(fuser ${nodes[xe]} 2> /dev/null) || break
        ((waited == 0)) && echo "waiting for the Arc card, in use by:$(ps -o comm= -p "${users// /,}" 2> /dev/null | sort -u | tr '\n' ' ')" >&2
        sleep 5
    done
fi

mkdir -p "$HOME/.cache/ccache-sycl" "$INTEL_SRC"

tty=()
[[ -t 0 && -t 1 ]] && tty=(-it)

cmd=("$@")
[[ ${#cmd[@]} -eq 0 ]] && cmd=(bash)
if [[ ${SYCL_RT:-oneapi} == local ]]; then
    cmd=(bash -c 'export LD_LIBRARY_PATH='"$INTEL_SRC"'/build-sycl-rt/lib:$LD_LIBRARY_PATH; exec "$@"' bash "${cmd[@]}")
fi

exec podman run --rm "${tty[@]}" \
    --userns=keep-id \
    "${devices[@]}" \
    -e HOME=/tmp \
    -e CCACHE_DIR=/ccache \
    -e MKL_CBWR="${MKL_CBWR-AUTO}" \
    -v "$HOME/.cache/ccache-sycl:/ccache" \
    -v "$REPO:$REPO" \
    -v "$INTEL_SRC:$INTEL_SRC" \
    -e INTEL_SRC="$INTEL_SRC" \
    -v "$MODELS:$MODELS:ro" \
    -w "$REPO" \
    "$IMAGE" "${cmd[@]}"
