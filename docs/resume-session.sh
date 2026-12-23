#!/usr/bin/env bash
# Resume the Claude Code session that rebooted the machine to test iommu=pt
set -euo pipefail

SESSION=daf7ed9d-3361-4ce0-bcab-9f08577e03d2

cd /projects/llama.cpp/docs

if grep -qw 'iommu=pt' /proc/cmdline; then
    echo "iommu=pt is active"
else
    echo "warning: iommu=pt is NOT in /proc/cmdline" >&2
fi

exec claude --resume "$SESSION" "$@"
