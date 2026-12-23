#!/bin/bash
# load the oneAPI environment (compiler, MKL, oneDNN) before the command
set -e
source /opt/intel/oneapi/setvars.sh --force > /dev/null
exec "$@"
