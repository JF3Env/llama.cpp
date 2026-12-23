#!/bin/bash
# Validate a SYCL build on the Intel GPU present (run through profiling/intel/run.sh).
# Usage: validate.sh <stage> [build dir]
#   ops    test-backend-ops on SYCL0 against the CPU
#   archs  test-llama-archs on SYCL0 against the CPU (random weights, every architecture)
#   ppl    perplexity of a small hybrid (gated delta net) model, CPU vs SYCL0
#   tools  unitrace timeline and IGC assembly dump of a short run
set -e

stage=$1
build=${2:-build-sycl}
bin=$build/bin
out=profiling/intel/results/$(basename "$build")
mkdir -p "$out"

model=/ai/models/llm/Qwen3.8-27B/drafts/Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q4_K_M.gguf
text=profiling/ppl_sample.txt

case $stage in
    ops)
        # one process per group, each serial: worker threads in one process have hung the iGPU
        ops=$("$bin/test-backend-ops" --list-ops 2>/dev/null | sed -n 's/^  \([A-Z0-9_]*\)$/\1/p' | grep -vxE 'MUL_MAT|MUL_MAT_ID')
        n=$(echo "$ops" | wc -l)
        groups=("MUL_MAT" "MUL_MAT_ID")
        for p in 0 1 2 3; do
            groups+=("$(echo "$ops" | sed -n "$((p * n / 4 + 1)),$(((p + 1) * n / 4))p" | paste -sd,)")
        done
        for g in "${!groups[@]}"; do
            "$bin/test-backend-ops" test -b SYCL0 -o "${groups[$g]}" > "$out/ops-$g.log" 2>&1 &
        done
        wait
        for g in "${!groups[@]}"; do
            f=$out/ops-$g.log
            echo "group $g: ok=$(grep -c ': .*OK' "$f") fail=$(grep -c ': .*FAIL' "$f") $(grep -m1 -oE 'GGML_ASSERT.*|SYCL error.*' "$f")"
            grep -E ': .*FAIL' "$f" | cut -c1-200
        done
        ;;
    archs)
        "$bin/test-llama-archs" -b SYCL0 > "$out/archs.log" 2>&1 || true
        grep -iE "fail|error|pass|ok" "$out/archs.log" | tail -n 40
        ;;
    ppl)
        for dev in none SYCL0; do
            "$bin/llama-perplexity" -m "$model" -f "$text" -c 512 -b 512 --device "$dev" -ngl 99 \
                > "$out/ppl-$dev.log" 2>&1 || true
            echo "$dev: $(grep -E 'Final estimate' "$out/ppl-$dev.log")"
        done
        ;;
    tools)
        rm -rf "$out/unitrace"
        unitrace --device-timing --chrome-kernel-logging --output-dir-path "$out/unitrace" \
            "$bin/llama-bench" -m "$model" -p 128 -n 16 -r 1 -ngl 99 > "$out/unitrace.log" 2>&1 || true
        tail -n 4 "$out/unitrace.log"
        ls "$out/unitrace"
        rm -rf "$out/igc-dump"
        IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$out/igc-dump" \
            "$bin/test-backend-ops" test -b SYCL0 -o GATED_DELTA_NET > "$out/igc-dump.log" 2>&1 || true
        echo "IGC dump: $(find "$out/igc-dump" -name '*.asm' 2>/dev/null | wc -l) asm files"
        ;;
    *)
        echo "unknown stage: $stage" >&2
        exit 1
        ;;
esac
