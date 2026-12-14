#!/bin/bash
# The GPU tests on one A100 of Berzelius (bf16 path; the FP8, FP4 and MX tests are expected to fail there until they
# skip on GPUs below compute capability 12.0). Builds its own tree, build/a100, for the EPYC 7742 (x86-64-v3, no
# AVX-512) with GCC 13.3 as CUDA's host compiler. Submit from the repository's root:
#   sbatch tools/berzelius/a100_gpu_tests.sh            (experiments/logs/ must exist)
#SBATCH -A berzelius-2026-211
#SBATCH --gpus=1
#SBATCH -C thin
#SBATCH -t 01:30:00
#SBATCH -J spc-a100-gpu-tests
#SBATCH -o experiments/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
git log --oneline -1
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
export PATH=$PWD/toolchain/cmake-4.5.1/bin:$PATH
module load buildenv-gcccuda/12.4.1-gcc13.3.0
GXX13=$(which g++)
module unload buildenv-gcccuda/12.4.1-gcc13.3.0
B=build/a100
cmake --preset release -B "$B" -DCMAKE_CUDA_HOST_COMPILER="$GXX13" -DSPC_HOST_MARCH=x86-64-v3 \
    "-DSPC_SIM_ARCH_FLAGS=-march=x86-64-v3;-mtune=znver2" 2>&1 | tail -3
cmake --build "$B" -j "${SLURM_CPUS_ON_NODE:-16}" > "experiments/logs/a100-build-$SLURM_JOB_ID.txt" 2>&1 \
    || { tail -30 "experiments/logs/a100-build-$SLURM_JOB_ID.txt"; exit 1; }
echo "build: $(grep -c 'warning:' "experiments/logs/a100-build-$SLURM_JOB_ID.txt" || true) warnings"
ctest --test-dir "$B" -L gpu --output-on-failure --timeout 900 2>&1 | tee "experiments/logs/a100-gpu-tests-$SLURM_JOB_ID.txt" | tail -40
